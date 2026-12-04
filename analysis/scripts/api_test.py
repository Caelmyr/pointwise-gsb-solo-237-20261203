"""Exercise the feature through the real HTTP API with a Flask test client."""
import io
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app

ZIPS = {v: f"/workspace/data/line-card-inputs/visit-{v:02d}.zip" for v in (7, 8, 9, 10)}


def multipart_zip(path):
    return {"bundle": (open(path, "rb"), f"visit-{path[-6:]}")}


def main():
    app = create_app(tempfile.mkdtemp(prefix="delayatlas-api-"))
    client = app.test_client()
    ws = client.post("/api/workspaces", json={"title": "API folio", "location": "test"}).get_json()
    ws_id = ws["id"]

    members = {}
    for vid, path in ZIPS.items():
        preview = client.post(f"/api/workspaces/{ws_id}/intake/preview",
                              data=multipart_zip(path), content_type="multipart/form-data")
        assert preview.status_code == 200, preview.get_json()
        checksum = preview.get_json()["checksum"]
        with open(path, "rb") as fh:
            commit = client.post(f"/api/workspaces/{ws_id}/intake/commit",
                                 data={"bundle": (fh, "z.zip"), "checksum": checksum},
                                 content_type="multipart/form-data")
        assert commit.status_code == 200, commit.get_json()
        members[vid] = [c["id"] for c in commit.get_json()["captures"]]
    print("API intake OK:", {v: len(ids) for v, ids in members.items()})

    # originating folio, default adopted window, saved
    resp = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "common-apodization-folio", "captures": members[7], "params": {}, "save": True})
    assert resp.status_code == 201, resp.get_json()
    body = resp.get_json()
    rid = body["id"]
    report = body["report"]
    print("saved folio result:", rid)
    print("  weak held:", report["card_criteria"]["weak_line"]["weak_line_promise_held"],
          "fine held:", report["card_criteria"]["doublet"]["fine_doublet_promise_held"])

    # read it back
    got = client.get(f"/api/results/{rid}")
    assert got.status_code == 200
    assert "card_criteria" in got.get_json()["report"]
    repro = client.post(f"/api/results/{rid}/reproduce", json={})
    assert repro.get_json()["match"] is True
    print("  API reproduce match OK")

    # tools listing exposes both operations
    tools = client.get("/api/tools").get_json()["tools"]
    assert "common-apodization-folio" in tools and "folio-return" in tools

    # returns via API
    for vid in (8, 9, 10):
        r = client.post(f"/api/workspaces/{ws_id}/measure", json={
            "operation": "folio-return", "captures": members[7] + members[vid],
            "params": {}, "save": True})
        assert r.status_code == 201, r.get_json()
        rep = r.get_json()["report"]
        print(f"  API return {vid}: all_present={rep['statistics']['every_promised_line_present']} "
              f"unproven={rep['statistics']['any_line_unproven']}")
        # reproduce the saved return too
        rr = client.post(f"/api/results/{r.get_json()['id']}/reproduce", json={})
        assert rr.get_json()["match"] is True

    # invalid window must be rejected with a 400, not silently accepted
    bad = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "common-apodization-folio", "captures": members[7],
        "params": {"common_weights": [0.5] * 40 + [0.51]}})
    print("  bad-length window status:", bad.status_code)
    assert bad.status_code == 400
    asym = [1.0 / 41] * 41
    asym[0] += 0.01
    bad2 = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "common-apodization-folio", "captures": members[7],
        "params": {"common_weights": asym}})
    print("  asymmetric window status:", bad2.status_code)
    assert bad2.status_code == 400

    # explicit custom valid symmetric window is accepted (different original codes support)
    import numpy as np
    w = np.hanning(41)
    w = w / w.sum()
    ok = client.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "common-apodization-folio", "captures": members[7],
        "params": {"common_weights": [round(float(x), 12) for x in w]}})
    assert ok.status_code == 200, ok.get_json()
    print("  custom valid window accepted:", ok.get_json()["report"]["statistics"]["window_sum"])

    print("\nALL API CHECKS PASSED")


if __name__ == "__main__":
    main()
