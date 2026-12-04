"""End-to-end test: real intake -> store -> folio measure -> Save finding -> reproduce -> return verify."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from delayatlas.intake import stage_capture_batch, commit_capture_batch
from delayatlas.store import WorkspaceStore
from delayatlas.operations import compute
from delayatlas.stage import read_stage
from delayatlas.apodization import ADOPTED_WEIGHTS

VISITS = {
    7: "/workspace/data/line-card-inputs/visit-07.zip",
    8: "/workspace/data/line-card-inputs/visit-08.zip",
    9: "/workspace/data/line-card-inputs/visit-09.zip",
    10: "/workspace/data/line-card-inputs/visit-10.zip",
}


def import_visit(store, ws_id, path):
    group = stage_capture_batch(open(path, "rb"))
    commit = commit_capture_batch(store, ws_id, group)
    assert not commit["previously_imported"]
    return [c["id"] for c in commit["captures"]]


def main():
    tmp = tempfile.mkdtemp(prefix="delayatlas-e2e-")
    store = WorkspaceStore(tmp)
    ws = store.create_workspace("Common-apodization teaching folio", "line-card")
    ws_id = ws["id"]
    members = {}
    for vid, path in VISITS.items():
        members[vid] = import_visit(store, ws_id, path)
    print("imported capture counts:", {v: len(ids) for v, ids in members.items()})

    # group captures by visit id through the store's own stage decoding
    def visit_ids(vid):
        return members[vid]

    # ---------- 1. originating folio on visit 7, default adopted window ----------
    handles, params, report, arrays = compute(
        store, ws_id, "common-apodization-folio", visit_ids(7), {})
    print("\n[folio visit 7] window entries:", report["statistics"]["window_weight_count"],
          "sum:", report["statistics"]["window_sum"],
          "sym:", report["statistics"]["window_symmetric_about_zero"],
          "nonneg:", report["statistics"]["window_nonnegative"])
    cc = report["card_criteria"]
    print("  reference gain:", cc["reference_gain_dn"], "in band:", cc["reference_gain_in_band"])
    print("  leakage:", cc["reference_leakage_max_dn"], "at", cc["reference_leakage_at_per_um"],
          "within 1:", cc["reference_leakage_within_cap"])
    print("  weak promise held:", cc["weak_line"]["weak_line_promise_held"],
        "peak:", cc["weak_line"]["detected_peak"])
    print("  fine promise held:", cc["doublet"]["fine_doublet_promise_held"],
        "side ratios:", cc["doublet"]["side_to_center_ratios"])
    print("  two distinct doublet peaks:", cc["doublet"]["two_distinct_actual_peaks"],
        cc["doublet"]["peak_near_0p265"], cc["doublet"]["peak_near_0p345"])
    assert cc["weak_line"]["weak_line_promise_held"] is True
    assert cc["reference_gain_in_band"] is True
    assert cc["doublet"]["two_distinct_actual_peaks"] is True

    # ---------- 2. Save finding and reproduce ----------
    saved = store.create_result(ws_id, "common-apodization-folio", handles, params, report, arrays)
    print("\n[saved finding]", saved.id, "fingerprint", saved.fingerprint[:16])
    from delayatlas.operations import reproduce
    check = reproduce(store, store.find_result(saved.id))
    print("  reproduce match:", check["match"], "report_match:", check["report_match"])
    assert check["match"] is True

    # verify the saved weights are exactly the adopted constant
    assert report["common_window_weights"] == [round(float(w), 10) for w in ADOPTED_WEIGHTS]

    # weight-by-original binding and background readings present
    assert len(report["weight_by_original"]) == 41
    assert len(report["background_readings"]) == 41
    assert all(abs(v - 125.0) < 1e-9 for v in report["background_readings"])

    # ---------- 3. independent returns ----------
    for vid in (8, 9, 10):
        handles2, params2, rep2, arr2 = compute(
            store, ws_id, "folio-return", visit_ids(7) + visit_ids(vid), {})
        print(f"\n[return visit {vid}] all present:", rep2["statistics"]["every_promised_line_present"],
              "any unproven:", rep2["statistics"]["any_line_unproven"])
        for site, detail in rep2["return_verdicts"].items():
            for line in detail["lines"]:
                extra = line.get("reason", "")
                pk = line.get("detected_peak")
                print(f"  {site:18s} {line['target_per_um']:6.3f} -> {line['status']:14s} "
                      f"peak={pk} {extra}")
        if vid == 8:
            assert rep2["statistics"]["every_promised_line_present"] is True
        if vid == 9:
            # weak line physically absent: must be not_established, never passed by the strong line
            sw = next(l for l in rep2["return_verdicts"]["strong_plus_weak"]["lines"]
                      if l["target_per_um"] == 0.57)
            assert sw["status"] == "not_established"
            strong = next(l for l in rep2["return_verdicts"]["strong_plus_weak"]["lines"]
                          if l["target_per_um"] == 0.47)
            assert strong["status"] == "present"
        if vid == 10:
            sw = rep2["return_verdicts"]["strong_plus_weak"]
            assert sw["missing_exposures"] == 4
            assert all(l["status"] == "unknown" for l in sw["lines"])
        # saving the return finding also reproduces
        saved2 = store.create_result(ws_id, "folio-return", handles2, params2, rep2, arr2)
        assert reproduce(store, store.find_result(saved2.id))["match"] is True

    print("\nALL END-TO-END CHECKS PASSED")


if __name__ == "__main__":
    main()
