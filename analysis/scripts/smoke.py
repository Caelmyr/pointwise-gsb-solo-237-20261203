"""Smoke test every spectral operation on the built-in demo and the line-card visits."""
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app
from delayatlas.demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames
from delayatlas.intake import stage_capture_batch, commit_capture_batch


def main():
    app = create_app(tempfile.mkdtemp(prefix="delayatlas-smoke-"))
    c = app.test_client()
    demo = c.post("/api/workspaces/demo", json={}).get_json()
    d_id = demo["id"]
    d_caps = c.get(f"/api/workspaces/{d_id}").get_json()["captures"]
    scans = c.get(f"/api/workspaces/{d_id}/delay-scans").get_json()["scans"]
    by_visit = {s["id"]: s["members"] for s in scans}
    v1, v2, v6 = by_visit[1], by_visit[2], by_visit[6]

    def call(op, caps, params):
        r = c.post(f"/api/workspaces/{d_id}/measure",
                   json={"operation": op, "captures": caps, "params": params})
        return r.status_code, (r.get_json().get("report") if r.status_code == 200 else r.get_json())

    cases = [
        ("positive-spectrum", v1, {"x": 30, "y": 43, "window": "hann", "minimum_line_dn": 8}),
        ("positive-spectrum", v1, {"x": 30, "y": 43, "window": "rectangular"}),
        ("reference-calibration", v1, {"window": "hann", "fit_x": 22, "fit_y": 27,
                                       "check_x": 68, "check_y": 27}),
        ("range-resolution", v1, {"x": 48, "y": 43, "window": "hann"}),
        ("alias-witness", v1 + v2, {"x": 30, "y": 43, "window": "hann"}),
        ("repeat-spectrum", v1 + v6, {"x": 30, "y": 43, "window": "hann"}),
        ("repeat-spectrum", v1 + v6, {"x": 30, "y": 43, "window": "rectangular"}),
        ("aperture-budget", v1 + v6, {"x": 48, "y": 43, "window": "hann"}),
        ("band-map", v1, {"left_px": 12, "right_px": 84, "top_px": 22, "bottom_px": 52,
                          "window": "hann", "band_lower_per_um": .51, "band_upper_per_um": .61,
                          "minimum_modulation_dn": 16}),
    ]
    print("== built-in demo spectral operations ==")
    for op, caps, params in cases:
        code, rep = call(op, caps, params)
        ok = code == 200
        print(f"  {op:24s} {code} {rep.get('statistics', {}) if isinstance(rep, dict) else rep}")
        assert ok, (op, rep)

    # line-card workspace: new operations + common repeat
    ws = c.post("/api/workspaces", json={"title": "lc", "location": ""}).get_json()
    lc_id = ws["id"]
    lc = {}
    for vid in (7, 8, 9, 10):
        path = f"/workspace/data/line-card-inputs/visit-{vid:02d}.zip"
        prev = c.post(f"/api/workspaces/{lc_id}/intake/preview",
                      data={"bundle": (open(path, "rb"), "z.zip")},
                      content_type="multipart/form-data").get_json()
        with open(path, "rb") as fh:
            commit = c.post(f"/api/workspaces/{lc_id}/intake/commit",
                            data={"bundle": (fh, "z.zip"), "checksum": prev["checksum"]},
                            content_type="multipart/form-data").get_json()
        lc[vid] = [x["id"] for x in commit["captures"]]

    print("\n== line-card new operations ==")
    folio = c.post(f"/api/workspaces/{lc_id}/measure", json={
        "operation": "common-apodization-folio", "captures": lc[7], "params": {}, "save": True})
    assert folio.status_code == 201
    print("  folio 201; weak =", folio.get_json()["report"]["statistics"]["weak_line_promise_held"])
    for vid in (8, 9, 10):
        r = c.post(f"/api/workspaces/{lc_id}/measure", json={
            "operation": "folio-return", "captures": lc[7] + lc[vid], "params": {}})
        assert r.status_code == 200
        print(f"  folio-return {vid}:", r.get_json()["report"]["statistics"])
    # common repeat across all returns on the reference and doublet sites
    for xy in ((22, 27), (48, 43), (30, 43)):
        for vid in (8, 9):
            r = c.post(f"/api/workspaces/{lc_id}/measure", json={
                "operation": "repeat-spectrum", "captures": lc[7] + lc[vid],
                "params": {"x": xy[0], "y": xy[1], "minimum_line_dn": 8, "window": "common"}})
            assert r.status_code == 200, (xy, vid, r.get_json())
    print("  common repeat-spectrum at all three sites: OK")

    print("\nSMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
