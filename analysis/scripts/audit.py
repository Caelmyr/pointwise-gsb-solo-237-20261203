"""Detailed sub-criterion audit of the two finalist windows on the dense reporting grid."""
import json
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np

from engine import SITES, evaluate_window, fine_grid, load_visit, modulation


def main():
    sig = fine_grid()
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
    for label, path in (("weak_priority", "/workspace/analysis/scripts/w_adopted_candidate.npy"),
                        ("doublet_frontier", "/workspace/analysis/scripts/w_doublet.npy")):
        w = np.load(path)
        print("=" * 92)
        print(label, " sum =", round(float(w.sum()), 10), " symmetric =", np.allclose(w, w[::-1]),
              " min =", float(w.min()), " zeros =", int((w < 1e-12).sum()))
        r = evaluate_window(w, mods, scan.paths, sig, full=False)
        for key, val in r.items():
            if key not in ("spectra",):
                print(f"  {key}: {val}")
        # explicit card booleans
        print("  CARD: fine_doublet_promise =", r["fine_doublet_promise"],
              " weak_line_promise =", r["weak_line_promise"])


if __name__ == "__main__":
    main()
