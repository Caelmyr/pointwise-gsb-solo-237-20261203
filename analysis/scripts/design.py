"""Design the adopted common window and quantify what each choice certifies and loses."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from lp_feasibility import LP, M, full_weights
from engine import (SITES, evaluate_window, fine_grid, load_visit, modulation,
                    spectrum, window_hann)


def bisect_min_leakage(lp, extra, lo=0.5, hi=8.0, iters=22):
    for _ in range(iters):
        mid = (lo + hi) / 2
        lp.build_baseline(weak_leak_cap=mid, **extra)
        if lp.solve().success:
            hi = mid
        else:
            lo = mid
    return hi


def main():
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    lp = LP(scan)
    sig = lp.sigmas
    idx = lambda s: int(np.argmin(np.abs(sig - s)))

    # ---------- 1. exact minimum leakage under the FULL fine-doublet promise ----------
    doublet_only = dict(weak_floor=-1.0)  # all doublet constraints at card defaults
    min_leak_doublet = bisect_min_leakage(lp, doublet_only)
    print(f"[A] minimum reference leakage while holding the full doublet promise: {min_leak_doublet:.4f} DN")

    # window at that frontier: full doublet constraints, leakage cap at the limit
    lp.build_baseline(weak_leak_cap=min_leak_doublet * 1.002, weak_floor=-1.0)
    res = lp.solve()
    w_doublet = full_weights(res.x)
    out_a = evaluate_window(w_doublet, lp.mods, lp.paths, sig, full=False)
    print("    doublet-frontier window:")
    for k in ("fine_doublet_promise", "reference_gain_0p47_dn", "reference_leakage_max_dn",
              "doublet_center_0p265_dn", "doublet_center_0p345_dn",
              "weak_peak_sigma", "weak_peak_amplitude_dn", "weak_line_promise"):
        print("      ", k, "=", out_a[k])

    # ---------- 2. weak-promise window with best joint doublet preservation ----------
    # base feasibility: leak <= 1, gain band, weak peak >= 3 at 0.57
    base = dict(weak_leak_cap=1.0, weak_floor=3.0,
                doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0),
                doublet_ref_cap=np.inf, ref_gain=(39.5, 40.5))
    lp.build_baseline(**base)
    r0 = lp.solve()
    print("\n[B] weak promise (leak<=1, gain 39.5-40.5, weak>=3 at 0.57) feasible:", r0.success)

    # secondary objective: minimize the largest of the four doublet side-point amplitudes
    d = "close_doublet"
    side_idx = [idx(c + o) for c in (0.265, 0.345) for o in (-0.02, 0.02)]
    # minimax side amplitude via LP is nonlinear in |.|; instead minimize sum of Re/Im envelope:
    # use the fact phases are near 0 for these cosine signals -> minimize max Re z at side points
    g_side = lp.G[d][side_idx].real
    # add t constraints: Re z_i <= t  and -Re z_i <= t, minimize t
    base_rows = list(lp.ub_rows)
    base_vals = list(lp.ub_vals)
    # augmented variables: v (M) + t (1)
    from scipy.optimize import linprog
    aeq = np.zeros((1, M + 1)); aeq[0, :M] = np.r_[1, np.full(M - 1, 2.0)]
    rows, vals = [], []
    for row, val in zip(base_rows, base_vals):
        rows.append(np.r_[row, 0.0]); vals.append(val)
    for g in g_side:
        rows.append(np.r_[g, -1.0]); vals.append(0.0)
        rows.append(np.r_[-g, -1.0]); vals.append(0.0)
    rr = linprog(np.r_[np.zeros(M), 1.0], A_ub=np.array(rows), b_ub=np.array(vals),
                 A_eq=aeq, b_eq=np.ones(1), bounds=[(0, None)] * (M + 1), method="highs")
    print("    minimax doublet-side design status:", rr.success, "t =", rr.x[-1])
    w_weak = full_weights(rr.x[:M])
    out_b = evaluate_window(w_weak, lp.mods, lp.paths, sig, full=False)
    print("    weak-priority adopted window evaluation:")
    for k in ("fine_doublet_promise", "weak_line_promise", "both_promises",
              "reference_gain_0p47_dn", "reference_leakage_max_dn",
              "doublet_reference_response_0p45_dn", "doublet_reference_response_0p49_dn",
              "doublet_center_0p265_dn", "doublet_center_0p345_dn",
              "doublet_side_to_center_ratios", "doublet_two_distinct_peaks",
              "doublet_distinct_peak_near_0p265", "doublet_distinct_peak_near_0p345",
              "weak_peak_sigma", "weak_peak_amplitude_dn"):
        print("      ", k, "=", out_b[k])

    # ---------- 3. what does plain Hann do, as the current default ----------
    out_h = evaluate_window(window_hann(), lp.mods, lp.paths, sig, full=False)
    print("\n[ref] existing Hann: fine =", out_h["fine_doublet_promise"],
          "weak =", out_h["weak_line_promise"],
          "leak =", round(out_h["reference_leakage_max_dn"], 3),
          "sideR =", round(max(out_h["doublet_side_to_center_ratios"].values()), 3))

    np.save("/workspace/analysis/scripts/w_doublet.npy", w_doublet)
    np.save("/workspace/analysis/scripts/w_weak.npy", w_weak)
    print("\nsaved w_doublet.npy and w_weak.npy")
    print("weak window weights (41):", np.round(w_weak, 6).tolist())


if __name__ == "__main__":
    main()
