#!/usr/bin/env python3
"""End-to-end exercise through the real Flask app and persistent store."""
import io
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/workspace/analysis/pylibs")
sys.path.insert(0, "/workspace")

from delayatlas.web import create_app
from delayatlas.intake import stage_capture_batch
from delayatlas.store import WorkspaceStore

DATA = Path("/workspace/data/regional-origins-inputs")
ZIPS = ["R12", "R13", "R14", "R15", "R17", "R19"]

with tempfile.TemporaryDirectory() as root:
    app = create_app(root)
    client = app.test_client()
    ws = client.post("/api/workspaces", json={"title": "Mixed receiver card", "location": "regional-origins"}).get_json()
    wid = ws["id"]

    def commit(tag):
        raw = (DATA / f"{tag}-native.zip").read_bytes()
        preview = client.post(f"/api/workspaces/{wid}/intake/preview",
                              data={"bundle": (io.BytesIO(raw), f"{tag}.zip")},
                              content_type="multipart/form-data").get_json()
        resp = client.post(f"/api/workspaces/{wid}/intake/commit",
                           data={"bundle": (io.BytesIO(raw), f"{tag}.zip"), "checksum": preview["checksum"]},
                           content_type="multipart/form-data")
        assert resp.status_code in (200, 201), resp.get_json()
        return resp.get_json()

    ids = {}
    for tag in ZIPS:
        info = commit(tag)
        ids[tag] = [c["id"] for c in info["captures"]]
    print("imported:", {k: len(v) for k, v in ids.items()})

    def measure(operation, captures, params=None, save=False):
        resp = client.post(f"/api/workspaces/{wid}/measure",
                           json={"operation": operation, "captures": captures, "params": params or {}, "save": save})
        assert resp.status_code in (200, 201), (operation, resp.status_code, resp.get_json())
        return resp.get_json()

    # --- issue the redo card from the R12 separate arms ---
    card = measure("receiver-card", ids["R12"], save=True)
    print("\n== receiver-card saved ==", card["id"])
    print(json.dumps(card["report"]["statistics"], indent=1, ensure_ascii=False))
    print("envelopes:", json.dumps(card["report"]["label_envelopes_at_adopted_fraction"]))
    print("guide envelopes:", json.dumps(card["report"]["guide_envelopes_at_adopted_fraction"]))
    print("arm evidence:", json.dumps(card["report"]["separate_arm_evidence"], ensure_ascii=False))
    print("mixed reading:", json.dumps(card["report"]["mixed_receiver_reading"]))
    print("tap:", json.dumps(card["report"]["tap_evidence"]))

    # saved finding must reproduce exactly
    repro = client.post(f"/api/results/{card['id']}/reproduce", json={}).get_json()
    print("\nreproduce card match:", repro["match"])

    # --- re-read every independent return through the saved card's wavenumbers ---
    sigmas = card["report"]["card_wavenumbers_per_um"]
    verdicts = {}
    for tag in ("R13", "R14", "R15", "R17", "R19"):
        out = measure("receiver-return", ids[tag], params=dict(sigmas), save=True)
        st = out["report"]["statistics"]
        verdicts[tag] = st
        print(f"\n== {tag} return == id={out['id']}")
        print(json.dumps(st, indent=1, ensure_ascii=False))

    # --- a bad fraction must be rejected as ineligible ---
    bad = measure("receiver-card", ids["R12"], params={"receiver_fraction_left": 0.5})
    print("\n0.5 card eligibility:", bad["report"]["eligibility"], "| decision:", bad["report"].get("decision"))

    # --- unknown operation / bad fraction still validate ---
    bad2 = client.post(f"/api/workspaces/{wid}/measure",
                       json={"operation": "receiver-card", "captures": ids["R12"],
                             "params": {"receiver_fraction_left": 0.9}, "save": False})
    print("r=0.9 rejected:", bad2.status_code, bad2.get_json().get("error"))

    Path("/workspace/analysis/app_run.json").write_text(
        json.dumps({"card_id": card["id"], "card_stats": card["report"]["statistics"],
                    "verdicts": verdicts}, indent=1, ensure_ascii=False))
    print("\nsaved /workspace/analysis/app_run.json")
