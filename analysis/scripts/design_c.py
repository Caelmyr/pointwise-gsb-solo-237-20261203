"""Correct frontier: minimum doublet side ratio under the full weak promise + center floors."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from lp_feasibility import LP, full_weights
from engine import evaluate_window


def main():
    _, scan = __import__("engine").load_visit("/workspace/analysis/extracted/v07")
    sig = np.linspace(0.1, 2 / 3, 3001)

    print("== side-ratio feasibility with center floors 30/28, ref<=20, weak promise ==")
    for ratio in (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8):
        lp = LP(scan)
        lp.build_baseline(weak_leak_cap=0.95, weak_floor=3.2, doublet_side_ratio=ratio,
                          doublet_caps=(30.0, 28.0), doublet_ref_cap=20.0, ref_gain=(39.6, 40.4))
        print(f"  side ratio <= {ratio}: {lp.solve().success}")

    # adopt the tightest feasible ratio with a little numerical margin, then fully evaluate
    lp = LP(scan)
    chosen = 0.72
    lp.build_baseline(weak_leak_cap=0.95, weak_floor=3.2, doublet_side_ratio=chosen,
                      doublet_caps=(30.0, 28.0), doublet_ref_cap=20.0, ref_gain=(39.6, 40.4))
    res = lp.solve()
    print("\nchosen design ratio", chosen, "feasible:", res.success)
    w = full_weights(res.x)
    out = evaluate_window(w, lp.mods, lp.paths, sig, full=False)
    keys = ("weak_line_promise", "fine_doublet_promise", "reference_leakage_max_dn",
            "reference_gain_0p47_dn", "weak_peak_sigma", "weak_peak_amplitude_dn",
            "doublet_center_0p265_dn", "doublet_center_0p345_dn",
            "doublet_side_to_center_ratios", "doublet_two_distinct_peaks",
            "doublet_distinct_peak_near_0p265", "doublet_distinct_peak_near_0p345",
            "doublet_reference_response_0p45_dn", "doublet_reference_response_0p49_dn")
    for k in keys:
        print("  ", k, "=", out[k])
    print("  sum", w.sum(), "symm", np.allclose(w, w[::-1]), "min", w.min(),
          "zeros", int((w < 1e-12).sum()))
    np.save("/workspace/analysis/scripts/w_adopted_candidate.npy", w)

    # robustness: same design with the exact card thresholds (no margin)
    lp2 = LP(scan)
    lp2.build_baseline(weak_leak_cap=1.0, weak_floor=3.0, doublet_side_ratio=0.5,
                       doublet_caps=(30.0, 28.0), doublet_ref_cap=20.0, ref_gain=(39.5, 40.5))
    print("\nexact card thresholds for BOTH promises simultaneously feasible:", lp2.solve().success)


if __name__ == "__main__":
    main()
