"""Diagnose which constraint makes the weak-line promise infeasible in the LP form."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from lp_feasibility import LP, full_weights
from engine import SITES, evaluate_window, fine_grid, load_visit, modulation


def main():
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    lp = LP(scan)

    # Only leakage constraint, no floors
    lp.build_baseline(weak_leak_cap=1.0, weak_floor=-1.0,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0),
                      doublet_ref_cap=np.inf, ref_gain=(0.0, np.inf))
    r = lp.solve()
    print("leakage<=1 alone (no gain band, no floors):", r.success)
    if r.success:
        w = full_weights(r.x)
        out = evaluate_window(w, lp.mods, lp.paths, lp.sigmas, full=False)
        print("  reference gain 0.47 =", out["reference_gain_0p47_dn"])
        print("  leakage max =", out["reference_leakage_max_dn"])
        print("  weak peak amp =", out["weak_peak_amplitude_dn"], "at", out["weak_peak_sigma"])

    # leakage + gain band only
    lp.build_baseline(weak_leak_cap=1.0, weak_floor=-1.0,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf)
    r = lp.solve()
    print("leakage<=1 + reference gain 39.5-40.5:", r.success)
    if r.success:
        w = full_weights(r.x)
        out = evaluate_window(w, lp.mods, lp.paths, lp.sigmas, full=False)
        print("  reference gain 0.47 =", out["reference_gain_0p47_dn"], "leakage =", out["reference_leakage_max_dn"],
              "weak amp =", out["weak_peak_amplitude_dn"])

    # leakage + gain + weak floor
    lp.build_baseline(weak_leak_cap=1.0, weak_floor=3.0,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf)
    r = lp.solve()
    print("leakage<=1 + gain band + weak floor 3 (aligned):", r.success)

    # What is the best achievable weak-line amplitude under leakage<=1 and gain band?
    # Maximize Re-aligned weak inner product (minimize its negative)
    lp.build_baseline(weak_leak_cap=1.0, weak_floor=-1.0,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf)
    idx57 = int(np.argmin(np.abs(lp.sigmas - 0.57)))
    from engine import window_hann, spectrum
    ref = spectrum(window_hann(), lp.mods["strong_plus_weak"], lp.paths, np.array([0.57]))[0]
    u = np.conj(ref) / abs(ref)
    g = lp.G["strong_plus_weak"][idx57]
    r = lp.solve(objective=-(g * u).real)
    if r.success:
        w = full_weights(r.x)
        out = evaluate_window(w, lp.mods, lp.paths, lp.sigmas, full=False)
        print("max weak-line aligned amp under leak<=1 + gain band:", out["weak_peak_amplitude_dn"],
              "at", out["weak_peak_sigma"], "| leakage", out["reference_leakage_max_dn"],
              "| gain", out["reference_gain_0p47_dn"])
        z = spectrum(w, lp.mods["strong_plus_weak"], lp.paths, np.array([0.57]))[0]
        print("true |A(0.57)| =", abs(z), "phase deg", np.degrees(np.angle(z)))

    # minimum achievable leakage with no other constraints
    lp.build_baseline(weak_leak_cap=1e6, weak_floor=-1.0,
                      doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf,
                      ref_gain=(0.0, np.inf))
    # minimize max leakage via successive tightening
    best = None
    for cap in np.linspace(0.05, 1.0, 20):
        lp2 = LP(scan)
        lp2.build_baseline(weak_leak_cap=cap, weak_floor=-1.0,
                           doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf,
                           ref_gain=(0.0, np.inf))
        if lp2.solve().success:
            best = cap
            break
    print("minimum leakage cap feasible with sum-1 nonnegative symmetric weights alone:", best)


if __name__ == "__main__":
    main()
