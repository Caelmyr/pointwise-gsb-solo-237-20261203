"""Final cross-visit validation of the adopted weak-priority robust window."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from engine import SITES, evaluate_window, fine_grid, load_visit, modulation, spectrum

VISITS = {
    7: "/workspace/analysis/extracted/v07",
    8: "/workspace/analysis/extracted/v08",
    9: "/workspace/analysis/extracted/v09",
    10: "/workspace/analysis/extracted/v10",
}


def main():
    sig = fine_grid()
    w = np.load("/workspace/analysis/scripts/w_weak_robust.npy")
    print("adopted weights: sum", w.sum(), "symmetric", np.allclose(w, w[::-1]),
          "min", w.min(), "nonnegative", np.all(w >= 0))

    for vid, path in VISITS.items():
        label, scan = load_visit(path)
        mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
        print("\n" + "=" * 95)
        print(f"VISIT {vid} ({label})")
        r = evaluate_window(w, mods, scan.paths, sig, full=False)
        print(f"  weak_promise={r['weak_line_promise']} fine_doublet_promise={r['fine_doublet_promise']}")
        print(f"  isolated ref gain 0.47 = {r['reference_gain_0p47_dn']:.4f} DN (band 39.5-40.5: {r['reference_gain_in_39p5_40p5']})")
        print(f"  reference leakage max  = {r['reference_leakage_max_dn']:.4f} DN (cap 1.0: {r['weak_leakage_le_1']})")
        print(f"  weak peak: {r['weak_peak_sigma']} cycles/um, {r['weak_peak_amplitude_dn']:.4f} DN "
              f"(target 0.57 +-0.018, floor 3) -> {r['weak_peak_ge_3']}")
        print(f"  doublet centers: 0.265 -> {r['doublet_center_0p265_dn']:.4f} (>=30), "
              f"0.345 -> {r['doublet_center_0p345_dn']:.4f} (>=28): {r['doublet_centers_ge_30_28']}")
        print(f"  doublet ref responses 0.45={r['doublet_reference_response_0p45_dn']:.4f}, "
              f"0.49={r['doublet_reference_response_0p49_dn']:.4f} (<=20: {r['doublet_ref_leakage_le_20']})")
        print(f"  doublet side ratios: { {k: round(v,4) for k,v in r['doublet_side_to_center_ratios'].items()} } "
              f"(<=0.5: {r['doublet_side_ratio_le_0p5']})")
        print(f"  doublet distinct peaks: {r['doublet_distinct_peak_near_0p265']} / "
              f"{r['doublet_distinct_peak_near_0p345']} -> two peaks: {r['doublet_two_distinct_peaks']}")
        # missing data at any site
        for name, mod in mods.items():
            if np.isnan(mod).any():
                print(f"  MISSING at {name}: {int(np.isnan(mod).sum())} exposures unobserved -> 待证 (unknown)")

    # explicit per-line independent-return verdict table for every promised line
    print("\n" + "#" * 95)
    print("Per-line verdicts under the adopted window (amplitude DN and location in tolerance)")
    lines = [("isolated_reference", 0.47, 39.5, 40.5),
             ("close_doublet", 0.265, 30.0, None),
             ("close_doublet", 0.345, 28.0, None),
             ("strong_plus_weak", 0.47, None, None),
             ("strong_plus_weak", 0.57, 3.0, None)]
    header = f"{'site':20s} {'line':>6s} " + " ".join(f"{'visit ' + str(v):>20s}" for v in VISITS)
    print(header)
    for site, target, floor, _ in lines:
        cells = []
        for vid, path in VISITS.items():
            _, scan = load_visit(path)
            mod = modulation(scan, *SITES[site])
            if np.isnan(mod).any():
                cells.append("UNKNOWN (gaps)")
                continue
            z = spectrum(w, mod, scan.paths, np.array([target]))[0]
            amp, ph = abs(z), np.degrees(np.angle(z))
            note = f"{amp:7.3f} DN ph{ph:7.2f}"
            if floor is not None:
                note += " OK" if amp >= floor else " BELOW"
            cells.append(note)
        print(f"{site:20s} {target:6.3f} " + " ".join(f"{c:>20s}" for c in cells))


if __name__ == "__main__":
    main()
