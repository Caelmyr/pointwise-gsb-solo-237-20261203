"""Build robust finalist windows with constraint margins, verified on the dense reporting grid."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from lp_feasibility import LP, full_weights
from engine import SITES, evaluate_window, fine_grid, load_visit, modulation


def main():
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    dense = fine_grid()                      # 12001-point reporting grid
    lp = LP(scan)                            # internally 3001-point LP grid

    # ---------- WEAK-PRIORITY window with robust margins ----------
    lp.build_baseline(weak_leak_cap=0.90, weak_floor=3.4, doublet_side_ratio=0.70,
                      doublet_caps=(31.0, 29.0), doublet_ref_cap=18.0, ref_gain=(39.7, 40.3))
    r = lp.solve()
    print("weak-priority robust LP:", r.success, r.message)
    w_weak = full_weights(r.x)
    o = evaluate_window(w_weak, lp.mods, lp.paths, dense, full=False)
    print("  dense-grid weak_promise =", o["weak_line_promise"],
          "| leak", round(o["reference_leakage_max_dn"], 4),
          "| gain", round(o["reference_gain_0p47_dn"], 4),
          "| weak pk", round(o["weak_peak_amplitude_dn"], 4), "@", o["weak_peak_sigma"])
    print("  doublet sideR", round(max(o["doublet_side_to_center_ratios"].values()), 4),
          "centers", round(o["doublet_center_0p265_dn"], 3), round(o["doublet_center_0p345_dn"], 3),
          "ref45/49", round(o["doublet_reference_response_0p45_dn"], 3),
          round(o["doublet_reference_response_0p49_dn"], 3),
          "two peaks", o["doublet_two_distinct_peaks"])

    # ---------- DOUBLET-PRIORITY window with robust margins ----------
    # bisect minimum leakage under full doublet promise WITH margins
    def doubet_feasible(cap):
        lp.build_baseline(weak_leak_cap=cap, weak_floor=-1.0, doublet_side_ratio=0.46,
                          doublet_caps=(31.5, 29.5), doublet_ref_cap=18.0, ref_gain=(39.7, 40.3))
        return lp.solve().success

    lo, hi = 1.0, 6.0
    for _ in range(20):
        mid = (lo + hi) / 2
        if doubet_feasible(mid):
            hi = mid
        else:
            lo = mid
    cap = hi * 1.02
    print("\ndoublet-priority robust leakage cap:", round(cap, 4))
    lp.build_baseline(weak_leak_cap=cap, weak_floor=-1.0, doublet_side_ratio=0.46,
                      doublet_caps=(31.5, 29.5), doublet_ref_cap=18.0, ref_gain=(39.7, 40.3))
    r = lp.solve()
    print("doublet-priority robust LP:", r.success)
    w_doub = full_weights(r.x)
    o2 = evaluate_window(w_doub, lp.mods, lp.paths, dense, full=False)
    print("  dense-grid fine_promise =", o2["fine_doublet_promise"],
          "| gain", round(o2["reference_gain_0p47_dn"], 4),
          "| centers", round(o2["doublet_center_0p265_dn"], 3), round(o2["doublet_center_0p345_dn"], 3),
          "| sideR", round(max(o2["doublet_side_to_center_ratios"].values()), 4),
          "| ref45/49", round(o2["doublet_reference_response_0p45_dn"], 3),
          round(o2["doublet_reference_response_0p49_dn"], 3))
    print("  weak: leak", round(o2["reference_leakage_max_dn"], 4),
          "pk", round(o2["weak_peak_amplitude_dn"], 3), "@", o2["weak_peak_sigma"],
          "weak_promise", o2["weak_line_promise"])

    np.save("/workspace/analysis/scripts/w_weak_robust.npy", w_weak)
    np.save("/workspace/analysis/scripts/w_doub_robust.npy", w_doub)
    print("\nsaved robust windows")
    print("weak robust weights:", np.round(w_weak, 6).tolist())


if __name__ == "__main__":
    main()
