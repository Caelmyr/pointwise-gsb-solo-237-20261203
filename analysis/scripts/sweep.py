"""Two-parameter window sweep to map the feasibility frontier between the two promises."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from engine import (SITES, evaluate_window, fine_grid, load_visit, modulation,
                    window_blackman, window_hann_power)


def window_cosine(coefficients, n=41):
    """General cosine-sum window w_k = sum_j a_j cos(2 pi j k/(n-1)), clipped >= 0."""
    k = np.arange(n)
    w = np.zeros(n)
    for j, a in enumerate(coefficients):
        w += a * np.cos(2 * np.pi * j * k / (n - 1))
    w = np.clip(w, 0, None)
    return w / w.sum()


def main():
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    paths = scan.paths
    mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
    sigmas = fine_grid()
    print(f"{'family':28s} {'sideR':>6s} {'leak':>8s} {'c265':>7s} {'c345':>7s} {'fine':>5s} {'weak':>5s}")

    def show(name, w):
        r = evaluate_window(w, mods, paths, sigmas, full=False)
        side = max(r["doublet_side_to_center_ratios"].values())
        print(f"{name:28s} {side:6.3f} {r['reference_leakage_max_dn']:8.3f} "
              f"{r['doublet_center_0p265_dn']:7.3f} {r['doublet_center_0p345_dn']:7.3f} "
              f"{str(r['fine_doublet_promise']):>5s} {str(r['weak_line_promise']):>5s}")
        return r

    # Hann powers
    for p in (0.75, 0.9, 1.0, 1.1, 1.25):
        show(f"hann^{p}", window_hann_power(p))
    # Generalized Blackman alpha sweep (alpha=0.16 exact blackman, 0.5 -> nearly hamming-like)
    for alpha in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16):
        show(f"blackman alpha={alpha}", window_blackman(alpha))
    # Continuous Hann->Blackman cosine sums: w = a0 + a1 cos + a2 cos2, a0+a1+a2=1 form
    for a2 in (0.02, 0.04, 0.06, 0.08, 0.10):
        # enforce w>=0 and standard relation a0=1-a2, a1=-0.5... use family (1-a2), -.5, a2/2
        show(f"cosine a2={a2}", window_cosine((1 - a2, -0.5, a2 / 2)))
    # Nuttall / Blackman-Nuttall / flat-top references
    show("nuttall11", window_cosine((0.355768, -0.487396, 0.144232, -0.012604)))
    show("blackman-nuttall", window_cosine((0.3635819, -0.4891775, 0.1365995, -0.0106411)))
    show("hamming", window_cosine((0.54, -0.46, 0.0)))


if __name__ == "__main__":
    main()
