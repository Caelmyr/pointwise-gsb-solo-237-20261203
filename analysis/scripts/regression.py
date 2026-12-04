"""Regression: downloads/plate for new finding and an existing operation still works."""
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app

ZIP = "/workspace/data/line-card-inputs/visit-07.zip"


def main():
    app = create_app(tempfile.mkdtemp(prefix="delayatlas-reg-"))
    c = app.test_client()
    ws = c.post("/api/workspaces", json={"title": "reg", "location": "x"}).get_json()
    ws_id = ws["id"]
    prev = c.post(f"/api/workspaces/{ws_id}/intake/preview",
                  data={"bundle": (open(ZIP, "rb"), "v7.zip")}, content_type="multipart/form-data").get_json()
    with open(ZIP, "rb") as fh:
        commit = c.post(f"/api/workspaces/{ws_id}/intake/commit",
                        data={"bundle": (fh, "v7.zip"), "checksum": prev["checksum"]},
                        content_type="multipart/form-data").get_json()
    ids = [x["id"] for x in commit["captures"]]

    # new folio finding
    r = c.post(f"/api/workspaces/{ws_id}/measure",
               json={"operation": "common-apodization-folio", "captures": ids, "params": {}, "save": True})
    rid = r.get_json()["id"]
    detail = c.get(f"/api/results/{rid}").get_json()
    print("table choices:", detail["tables"])
    for table in detail["tables"]:
        resp = c.get(f"/api/results/{rid}/table.csv?name={table}")
        print(f"  csv {table}: {resp.status_code} {resp.mimetype} bytes={len(resp.data)}")
        assert resp.status_code == 200
    plate = c.get(f"/api/results/{rid}/spectral-plate.png")
    print("  spectral plate:", plate.status_code, plate.mimetype)
    assert plate.status_code == 200
    grid = c.get(f"/api/results/{rid}/grid.csv")
    print("  grid csv:", grid.status_code)
    assert grid.status_code == 200
    view = c.get(f"/api/results/{rid}/view.png")
    assert view.status_code == 200

    # regression: existing positive-spectrum on same captures
    ps = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "positive-spectrum", "captures": ids,
        "params": {"x": 30, "y": 43, "window": "hann", "minimum_line_dn": 8}, "save": True})
    print("\npositive-spectrum status:", ps.status_code)
    assert ps.status_code == 201
    lines = ps.get_json()["report"]["spectral_lines"]
    print("  detected lines:", [(l["sigma_per_um"], l["magnitude_dn"]) for l in lines][:6])

    # regression: scan-audit and stage-card
    audit = c.post(f"/api/workspaces/{ws_id}/measure",
                   json={"operation": "scan-audit", "captures": ids, "params": {}})
    print("scan-audit:", audit.status_code, "uniform:",
          audit.get_json()["report"]["statistics"]["uniform"])
    assert audit.status_code == 200

    # folio on a shorter OPD clip must reject window length mismatch cleanly
    short = ids[5:36]  # 31 captures
    bad = c.post(f"/api/workspaces/{ws_id}/measure",
                 json={"operation": "common-apodization-folio", "captures": short, "params": {}})
    print("window/count mismatch status:", bad.status_code, bad.get_json().get("error"))
    assert bad.status_code == 400

    print("\nREGRESSION CHECKS PASSED")


if __name__ == "__main__":
    main()
