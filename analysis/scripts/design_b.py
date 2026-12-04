"""Explore the weak-promise design space to preserve as much of the doublet as possible."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np
from scipy.optimize import linprog

from lp_feasibility import LP, M, full_weights
from engine import evaluate_window


def weak_base(lp, leak_cap=0.95):
    """Weak-promise constraints with numerical margin; no doublet constraints."""
    lp.build_baseline(weak_leak_cap=leak_cap, weak_floor=3.2,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0),
                      doublet_ref_cap=np.inf, ref_gain=(39.6, 40.4))


def main():
    _, scan = __import__("engine").load_visit("/workspace/analysis/extracted/v07")
    lp = LP(scan)
    sig = lp.sigmas
    idx = lambda s: int(np.argmin(np.abs(sig - s)))

    # feasibility of weak promise + each doublet sub-criterion
    print("== sub-criterion feasibility under the weak promise (leak<=0.95, weak>=3.2, gain 39.6-40.4) ==")
    for ratio in (0.5, 0.6, 0.7, 0.8, 1.0, np.inf):
        lp2 = LP(scan)
        lp2.build_baseline(weak_leak_cap=0.95, weak_floor=3.2, doublet_side_ratio=ratio,
                           doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf, ref_gain=(39.6, 40.4))
        print(f"  side ratio <= {ratio}: {lp2.solve().success}")
    for caps in ((30.0, 28.0), (28.0, 26.0), (25.0, 24.0), (-1.0, -1.0)):
        lp2 = LP(scan)
        lp2.build_baseline(weak_leak_cap=0.95, weak_floor=3.2, doublet_side_ratio=np.inf,
                           doublet_caps=caps, doublet_ref_cap=np.inf, ref_gain=(39.6, 40.4))
        print(f"  center floors {caps}: {lp2.solve().success}")
    lp2 = LP(scan)
    lp2.build_baseline(weak_leak_cap=0.95, weak_floor=3.2, doublet_side_ratio=0.7,
                       doublet_caps=(25.0, 24.0), doublet_ref_cap=20.0, ref_gain=(39.6, 40.4))
    print("  combined: ratio<=0.7 + centers 25/24 + ref<=20:", lp2.solve().success)

    # Design: weak constraints + maximize the minimum doublet center amplitude (aligned)
    weak_base(lp)
    base_rows, base_vals = list(lp.ub_rows), list(lp.ub_vals)
    d = "close_doublet"
    from engine import window_hann, spectrum
    g265 = lp.G[d][idx(0.265)]
    g345 = lp.G[d][idx(0.345)]
    u265 = np.conj(spectrum(window_hann(), lp.mods[d], lp.paths, np.array([0.265]))[0])
    u265 /= abs(u265)
    u345 = np.conj(spectrum(window_hann(), lp.mods[d], lp.paths, np.array([0.345]))[0])
    u345 /= abs(u345)
    r265 = (g265 * u265).real
    r345 = (g345 * u345).real
    # max t s.t. r265.v >= t, r345.v >= t  -> -r.v + t <= 0
    rows, vals = [], []
    for row, val in zip(base_rows, base_vals):
        rows.append(np.r_[row, 0.0]); vals.append(val)
    rows.append(np.r_[-r265, 1.0]); vals.append(0.0)
    rows.append(np.r_[-r345, 1.0]); vals.append(0.0)
    aeq = np.zeros((1, M + 1)); aeq[0, :M] = np.r_[1, np.full(M - 1, 2.0)]
    rr = linprog(np.r_[np.zeros(M), -1.0], A_ub=np.array(rows), b_ub=np.array(vals),
                 A_eq=aeq, b_eq=np.ones(1), bounds=[(0, None)] * (M + 1), method="highs")
    print("\nmax-min center design: success", rr.success, "t =", rr.x[-1])
    w = full_weights(rr.x[:M])
    out = evaluate_window(w, lp.mods, lp.paths, sig, full=False)
    for k in ("weak_line_promise", "reference_leakage_max_dn", "reference_gain_0p47_dn",
              "weak_peak_sigma", "weak_peak_amplitude_dn",
              "doublet_center_0p265_dn", "doublet_center_0p345_dn",
              "doublet_side_to_center_ratios", "doublet_two_distinct_peaks",
              "doublet_distinct_peak_near_0p265", "doublet_distinct_peak_near_0p345",
              "doublet_reference_response_0p45_dn", "doublet_reference_response_0p49_dn"):
        print("  ", k, "=", out[k])
    np.save("/workspace/analysis/scripts/w_weak_maxcenter.npy", w)


if __name__ == "__main__":
    main()
