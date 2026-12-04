"""Find the physically achievable leakage floor and the weak-line trade-off."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from lp_feasibility import LP, full_weights
from engine import evaluate_window


def feasible(lp, **kw):
    lp.build_baseline(**kw)
    return lp.solve().success


def main():
    _, scan = __import__("engine").load_visit("/workspace/analysis/extracted/v07")
    lp = LP(scan)
    free = dict(weak_floor=-1.0, doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0),
                doublet_ref_cap=np.inf, ref_gain=(0.0, np.inf))

    # bisection on the minimum leakage cap with NO other constraints
    lo, hi = 0.01, 8.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if feasible(lp, weak_leak_cap=mid, **free):
            hi = mid
        else:
            lo = mid
    print(f"absolute minimum reference leakage (any allowed window): {hi:.4f} DN")

    # same but requiring the reference gain band
    free_gain = dict(free)
    free_gain["ref_gain"] = (39.5, 40.5)
    lo, hi = 0.01, 12.0
    for _ in range(18):
        mid = (lo + hi) / 2
        if feasible(lp, weak_leak_cap=mid, **free_gain):
            hi = mid
        else:
            lo = mid
    print(f"minimum leakage with reference gain 39.5-40.5: {hi:.4f} DN")

    # recover the window achieving minimum leakage under the gain band, then full evaluation
    cap = hi
    lp.build_baseline(weak_leak_cap=cap, **free_gain)
    res = lp.solve()
    w_min = full_weights(res.x)
    out = evaluate_window(w_min, lp.mods, lp.paths, lp.sigmas, full=False)
    print("\nwindow minimizing leakage (gain-band constrained):")
    print("  gain 0.47 =", out["reference_gain_0p47_dn"], " leakage =", out["reference_leakage_max_dn"],
          " weak peak =", out["weak_peak_amplitude_dn"], "at", out["weak_peak_sigma"])
    print("  side ratio =", max(out["doublet_side_to_center_ratios"].values()),
          " centers =", out["doublet_center_0p265_dn"], out["doublet_center_0p345_dn"])

    # where does the minimum leakage occur (which frequency)?
    from engine import spectrum
    sig = lp.sigmas
    ref_amp = np.abs(spectrum(w_min, lp.mods["isolated_reference"], lp.paths, sig))
    region = (sig <= 0.47 - 0.055) | (sig >= 0.47 + 0.055)
    j = np.nonzero(region)[0][np.argmax(ref_amp[region])]
    print("  worst leakage frequency:", round(sig[j], 5), "cycles/um, amplitude", ref_amp[j])

    # What weak-line amplitude is achievable at the smallest leakage that still leaves it >= 3?
    print("\nweak-line amplitude vs leakage cap (gain band held):")
    idx57 = int(np.argmin(np.abs(lp.sigmas - 0.57)))
    from engine import window_hann
    ref = spectrum(window_hann(), lp.mods["strong_plus_weak"], lp.paths, np.array([0.57]))[0]
    u = np.conj(ref) / abs(ref)
    g = lp.G["strong_plus_weak"][idx57]
    for cap in (1.2, 1.5, 2.0, 2.5, 3.0, 3.867, 5.0):
        lp.build_baseline(weak_leak_cap=cap, weak_floor=-1.0,
                          doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf,
                          ref_gain=(39.5, 40.5))
        r = lp.solve(objective=-(g * u).real)
        if r.success:
            w = full_weights(r.x)
            o = evaluate_window(w, lp.mods, lp.paths, lp.sigmas, full=False)
            print(f"  cap {cap:5.2f}: max weak amp {o['weak_peak_amplitude_dn']:6.3f} at "
                  f"{o['weak_peak_sigma']}, realized leakage {o['reference_leakage_max_dn']:5.3f}, "
                  f"gain {o['reference_gain_0p47_dn']:6.3f}")
        else:
            print(f"  cap {cap:5.2f}: infeasible")


if __name__ == "__main__":
    main()
