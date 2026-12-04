"""Evaluate candidate common windows against every card criterion on visit 7."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from engine import (evaluate_window, fine_grid, load_visit, modulation,
                    window_blackman, window_chebyshev, window_hann,
                    window_hann_power, window_rect, SITES)

CANDIDATES = [
    ("rectangular", window_rect()),
    ("hann", window_hann()),
    ("hann^1.5", window_hann_power(1.5)),
    ("hann^2", window_hann_power(2.0)),
    ("blackman0.16", window_blackman(0.16)),
    ("blackman0.25", window_blackman(0.25)),
    ("blackman0.40", window_blackman(0.40)),
    ("cheb40", window_chebyshev(40)),
    ("cheb50", window_chebyshev(50)),
    ("cheb60", window_chebyshev(60)),
    ("cheb80", window_chebyshev(80)),
]


def main(visit_dir):
    label, scan = load_visit(visit_dir)
    paths = scan.paths
    mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
    sigmas = fine_grid()
    print(label, "| n =", len(paths), "| step", scan.step())
    header = f"{'window':14s} {'ref0.47':>8s} {'d45':>7s} {'d49':>7s} {'c265':>7s} {'c345':>7s} " \
             f"{'sideR':>6s} {'2pk':>4s} {'fine':>5s} {'leak':>7s} {'wpk':>7s} {'wsig':>7s} {'weak':>5s} {'BOTH':>5s}"
    print(header)
    for name, w in CANDIDATES:
        r = evaluate_window(w, mods, paths, sigmas, full=False)
        sideR = max(r["doublet_side_to_center_ratios"].values())
        print(f"{name:14s} {r['reference_gain_0p47_dn']:8.3f} "
              f"{r['doublet_reference_response_0p45_dn']:7.3f} {r['doublet_reference_response_0p49_dn']:7.3f} "
              f"{r['doublet_center_0p265_dn']:7.3f} {r['doublet_center_0p345_dn']:7.3f} "
              f"{sideR:6.3f} {str(r['doublet_two_distinct_peaks']):>4s} {str(r['fine_doublet_promise']):>5s} "
              f"{r['reference_leakage_max_dn']:7.3f} {r['weak_peak_amplitude_dn']:7.3f} "
              f"{(r['weak_peak_sigma'] if r['weak_peak_sigma'] is not None else float('nan')):7.4f} "
              f"{str(r['weak_line_promise']):>5s} {str(r['both_promises']):>5s}")
    print()
    print("criterion detail for the closest windows:")
    for name, w in CANDIDATES:
        r = evaluate_window(w, mods, paths, sigmas, full=False)
        if r["fine_doublet_promise"] or r["weak_line_promise"]:
            print("-" * 70)
            print(name)
            for key in ("reference_gain_0p47_dn", "doublet_reference_response_0p45_dn",
                        "doublet_reference_response_0p49_dn", "doublet_center_0p265_dn",
                        "doublet_center_0p345_dn", "doublet_side_to_center_ratios",
                        "doublet_distinct_peak_near_0p265", "doublet_distinct_peak_near_0p345",
                        "reference_leakage_max_dn", "weak_peak_sigma", "weak_peak_amplitude_dn"):
                print(" ", key, "=", r[key])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/workspace/analysis/extracted/v07")
