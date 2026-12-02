#!/usr/bin/env python3
"""Provision the mixed-receiver monitoring card as real saved findings.

Imports the six teaching originals through the intake path, issues the redo
card from the R12 separate-arm setup, and saves one return finding per
independent scan. Re-running is idempotent per data root. All findings use the
workbench's own signed-OPD transform and are independently reproducible.

Usage:
    python3 -I provision_receiver_card.py [--data-root data]
"""
import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/analysis/pylibs")
sys.path.insert(0, "/workspace")

from delayatlas.operations import compute
from delayatlas.store import WorkspaceStore

DATA = Path("/workspace/data/regional-origins-inputs")
SETUP = "R12"
RETURNS = ["R13", "R14", "R15", "R17", "R19"]
CARD_PARAMS = {"window": "hann", "receiver_fraction_left": 11 / 14}


def import_zip(store, workspace_id, tag):
    from delayatlas.intake import commit_capture_batch, stage_capture_batch
    raw = (DATA / f"{tag}-native.zip").read_bytes()
    group = stage_capture_batch(io.BytesIO(raw))
    committed = commit_capture_batch(store, workspace_id, group)
    return [item["id"] for item in committed["captures"]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/workspace/analysis/receiver-workspace")
    args = parser.parse_args()

    store = WorkspaceStore(args.data_root)
    existing = store.workspaces()
    if existing:
        workspace = existing[0]
    else:
        workspace = store.create_workspace(
            "Mixed receiver monitoring card · half-period opposing tags",
            "regional-origins teaching originals",
        )
    wid = workspace["id"]
    # Intake dedups on the archive checksum, so re-importing returns the same capture ids.
    capture_ids = {tag: import_zip(store, wid, tag) for tag in [SETUP] + RETURNS}

    saved = []
    existing_results = store.list_results(wid)

    def find_existing(operation, captures):
        wanted = set(captures)
        for row in existing_results:
            if row["operation"] == operation and set(row["captures"]) == wanted:
                return row["id"]
        return None

    card_id = find_existing("receiver-card", capture_ids[SETUP])
    if card_id is None:
        handles, params, report, arrays = compute(
            store, wid, "receiver-card", capture_ids[SETUP], CARD_PARAMS
        )
        card_id = store.create_result(wid, "receiver-card", handles, params, report, arrays).id
        sigmas = report["card_wavenumbers_per_um"]
    else:
        sigmas = store.find_result(card_id).report["card_wavenumbers_per_um"]
    saved.append(("receiver-card", card_id))

    for tag in RETURNS:
        return_params = {"window": "hann", **sigmas}
        result_id = find_existing("receiver-return", capture_ids[tag])
        if result_id is None:
            handles, params, report, arrays = compute(
                store, wid, "receiver-return", capture_ids[tag], return_params
            )
            verdict = report["statistics"]["swap_verdict"]
            result_id = store.create_result(wid, "receiver-return", handles, params, report, arrays).id
        else:
            verdict = store.find_result(result_id).report["statistics"]["swap_verdict"]
        saved.append((tag, result_id, verdict))

    print(json.dumps({"workspace_id": wid, "data_root": args.data_root, "saved": saved},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
