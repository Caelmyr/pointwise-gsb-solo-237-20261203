"""Apply candidate common windows to all four visits and check every promised line."""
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
    w_weak = np.load("/workspace/analysis/scripts/w_adopted_candidate.npy")
    w_doub = np.load("/workspace/analysis/scripts/w_doublet.npy")

    # 1. raw cross-visit comparison of the modulations
    print("== raw modulation differences vs visit 7 ==")
    base = {}
    for vid, path in VISITS.items():
        label, scan = load_visit(path)
        mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
        if vid == 7:
            base = mods
            base_scan = scan
        else:
            for name, mod in mods.items():
                finite = np.isfinite(mod) & np.isfinite(base[name])
                diff = np.abs(mod[finite] - base[name][finite])
                print(f"  visit {vid} {name:20s} max|DN diff|={diff.max():8.4f} mean={diff.mean():8.5f}")
        # where are visit 10 gaps
        if vid == 10:
            for name, mod in mods.items():
                if np.isnan(mod).any():
                    gaps = np.nonzero(np.isnan(mod))[0]
                    print(f"  visit 10 gap at {name}: OPD indices {gaps.tolist()} "
                          f"OPDs {np.round(scan.paths[gaps], 3).tolist()}")

    # 2. full evaluation per visit per window
    for win_name, w in (("weak-priority adopted", w_weak), ("doublet-frontier", w_doub)):
        print("\n" + "=" * 90)
        print("WINDOW:", win_name)
        for vid, path in VISITS.items():
            label, scan = load_visit(path)
            mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
            r = evaluate_window(w, mods, scan.paths, sig, full=False)
            print(f" visit {vid}: fine={r['fine_doublet_promise']!s:5} weak={r['weak_line_promise']!s:5} "
                  f"gain={r['reference_gain_0p47_dn']:7.3f} leak={r['reference_leakage_max_dn']:6.3f} "
                  f"c265={r['doublet_center_0p265_dn']:7.3f} c345={r['doublet_center_0p345_dn']:7.3f} "
                  f"sideR={max(r['doublet_side_to_center_ratios'].values()):5.3f} "
                  f"wpk={r['weak_peak_amplitude_dn']:6.3f}@{r['weak_peak_sigma']}")

    # 3. explicit strong line at (30,43) under the adopted window, all visits + phases
    print("\n== strong 0.47 line at strong_plus_weak (30,43), adopted weak window ==")
    for vid, path in VISITS.items():
        label, scan = load_visit(path)
        mod = modulation(scan, 30, 43)
        if np.isnan(mod).any():
            print(f" visit {vid}: {int(np.isnan(mod).sum())} missing observations -> unknown (待证)")
            continue
        z = spectrum(w_weak, mod, scan.paths, np.array([0.47, 0.57]))
        print(f" visit {vid}: |A(0.47)|={abs(z[0]):7.3f} phase={np.degrees(np.angle(z[0])):8.3f} deg | "
              f"|A(0.57)|={abs(z[1]):6.3f} phase={np.degrees(np.angle(z[1])):8.3f} deg")

    # 4. same for isolated reference and doublet, with phases
    print("\n== isolated reference (22,27) and doublet (48,43), adopted weak window ==")
    for vid, path in VISITS.items():
        label, scan = load_visit(path)
        zref = spectrum(w_weak, modulation(scan, 22, 27), scan.paths, np.array([0.47]))[0]
        zd = spectrum(w_weak, modulation(scan, 48, 43), scan.paths, np.array([0.265, 0.345]))
        print(f" visit {vid}: ref |A(0.47)|={abs(zref):6.3f} ph={np.degrees(np.angle(zref)):7.2f} | "
              f"d265={abs(zd[0]):6.3f} ph={np.degrees(np.angle(zd[0])):7.2f} | "
              f"d345={abs(zd[1]):6.3f} ph={np.degrees(np.angle(zd[1])):7.2f}")


if __name__ == "__main__":
    main()
