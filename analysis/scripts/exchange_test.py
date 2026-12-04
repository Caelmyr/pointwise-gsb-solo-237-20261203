"""Exchange export -> verify -> restore round trip for the folio findings."""
import io
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app

ZIPS = {v: f"/workspace/data/line-card-inputs/visit-{v:02d}.zip" for v in (7, 8)}


def import_visit(client, ws_id, path):
    prev = client.post(f"/api/workspaces/{ws_id}/intake/preview",
                       data={"bundle": (open(path, "rb"), "z.zip")},
                       content_type="multipart/form-data").get_json()
    with open(path, "rb") as fh:
        commit = client.post(f"/api/workspaces/{ws_id}/intake/commit",
                             data={"bundle": (fh, "z.zip"), "checksum": prev["checksum"]},
                             content_type="multipart/form-data").get_json()
    return [c["id"] for c in commit["captures"]]


def main():
    root = tempfile.mkdtemp(prefix="delayatlas-ex-")
    app = create_app(root)
    c = app.test_client()
    ws = c.post("/api/workspaces", json={"title": "exchange folio", "location": "t"}).get_json()
    ws_id = ws["id"]
    ids7 = import_visit(c, ws_id, ZIPS[7])
    ids8 = import_visit(c, ws_id, ZIPS[8])
    folio = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "common-apodization-folio", "captures": ids7, "params": {}, "save": True}).get_json()
    ret = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "folio-return", "captures": ids7 + ids8, "params": {}, "save": True}).get_json()
    result_ids = [folio["id"], ret["id"]]

    # export with originals
    bundle = c.post(f"/api/workspaces/{ws_id}/exchange",
                    json={"results": result_ids, "include_captures": True})
    assert bundle.status_code == 200, bundle.get_json()
    raw = bundle.data
    print("exchange bundle bytes:", len(raw))

    # verify the bundle
    check = c.post("/api/exchange/verify",
                   data={"bundle": (io.BytesIO(raw), "evidence.zip")},
                   content_type="multipart/form-data")
    assert check.status_code == 200, check.get_json()
    verdict = check.get_json()
    print("verify survey:", verdict["survey"], "results:", len(verdict["results"]),
          "originals:", len(verdict["originals"]))
    assert all(o["original_included"] for o in verdict["originals"])

    # restore into a fresh store (new container simulation)
    app2 = create_app(tempfile.mkdtemp(prefix="delayatlas-restore-"))
    c2 = app2.test_client()
    restored = c2.post("/api/exchange/restore",
                       data={"bundle": (io.BytesIO(raw), "evidence.zip"),
                             "survey_title": "Restored folio"},
                       content_type="multipart/form-data")
    assert restored.status_code == 201, restored.get_json()
    new_ws = restored.get_json()["survey"]
    print("restored workspace:", new_ws["title"], "results:", restored.get_json()["results"])
    new_ws_id = new_ws["id"]
    results = c2.get(f"/api/workspaces/{new_ws_id}/results").get_json()["results"]
    assert len(results) == 2
    # reproduce the restored folio from its restored captures -> same report
    by_op = {r["operation"]: r for r in results}
    repro = c2.post(f"/api/results/{by_op['common-apodization-folio']['id']}/reproduce", json={})
    print("restored folio reproduce match:", repro.get_json()["match"])
    assert repro.get_json()["match"] is True
    repro2 = c2.post(f"/api/results/{by_op['folio-return']['id']}/reproduce", json={})
    print("restored return reproduce match:", repro2.get_json()["match"])
    assert repro2.get_json()["match"] is True
    # restored adopted weights identical
    weights = by_op["common-apodization-folio"]["report"]["common_window_weights"]
    from delayatlas.apodization import ADOPTED_WEIGHTS
    assert weights == [round(float(w), 10) for w in ADOPTED_WEIGHTS]
    print("restored adopted window identical:", len(weights), "weights")

    print("\nEXCHANGE ROUND-TRIP PASSED")


if __name__ == "__main__":
    main()
