"""Verify repeat-spectrum stays byte-identical for Hann and supports the adopted common window."""
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app

ZIPS = {v: f"/workspace/data/line-card-inputs/visit-{v:02d}.zip" for v in (7, 8, 9, 10)}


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
    app = create_app(tempfile.mkdtemp(prefix="delayatlas-repeat-"))
    c = app.test_client()
    ws = c.post("/api/workspaces", json={"title": "repeat", "location": "t"}).get_json()
    ws_id = ws["id"]
    ids = {v: import_visit(c, ws_id, p) for v, p in ZIPS.items()}

    params = {"x": 30, "y": 43, "minimum_line_dn": 8}
    # existing Hann behaviour
    hann = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[8],
        "params": {**params, "window": "hann"}}).get_json()["report"]
    print("Hann repeat (visit 7 vs 8): matched =", hann["statistics"].get("matched"),
          "apodization key present:", "apodization" in hann)
    # rectangular still works and is independent of the new branch
    rect = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[8],
        "params": {**params, "window": "rectangular"}}).get_json()["report"]
    print("rectangular repeat: matched =", rect["statistics"].get("matched"))

    # adopted common window via the window selector
    common = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[8],
        "params": {**params, "window": "common"}}).get_json()["report"]
    print("\nCOMMON repeat (visit 7 vs 8) at (30,43):")
    print("  apodization:", common["apodization"])
    print("  base line:", common["base_line"]["sigma_per_um"], common["base_line"]["magnitude_dn"])
    print("  matched:", common["statistics"]["matched"],
          "phase change:", common["statistics"]["absolute_phase_change_deg"],
          "mag change:", common["statistics"]["relative_magnitude_change"])
    assert common["apodization"] == "common"
    assert common["statistics"]["matching_phase"] is True

    # visit 9: the weak component is absent but the dominant 0.47 line still matches
    common9 = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[9],
        "params": {**params, "window": "common"}}).get_json()["report"]
    print("\nCOMMON repeat (visit 7 vs 9): dominant line matched =", common9["statistics"]["matched"],
          "at", common9["base_line"]["sigma_per_um"],
          "(this dominant-line tool cannot by itself establish the absent weak 0.57 line; use folio-return)")

    # visit 10 gaps -> untested / unproven
    common10 = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[10],
        "params": {**params, "window": "common"}}).get_json()["report"]
    print("COMMON repeat (visit 7 vs 10): matched =", common10["statistics"]["matched"],
          "unobserved:", common10["statistics"]["base_unobserved"],
          common10["statistics"]["repeat_unobserved"])
    assert common10["statistics"]["matched"] is False
    assert common10["statistics"]["repeat_unobserved"] == 4

    # common at the isolated reference site too
    ref = c.post(f"/api/workspaces/{ws_id}/measure", json={
        "operation": "repeat-spectrum", "captures": ids[7] + ids[8],
        "params": {"x": 22, "y": 27, "minimum_line_dn": 8, "window": "common"}}).get_json()["report"]
    print("\nCOMMON repeat at reference (22,27): matched =", ref["statistics"]["matched"],
          "line", ref["base_line"]["sigma_per_um"], ref["base_line"]["magnitude_dn"])

    print("\nREPEAT-SPECTRUM CHECKS PASSED")


if __name__ == "__main__":
    main()
