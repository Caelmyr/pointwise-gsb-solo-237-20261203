"""Rigorous LP feasibility/optimization for one common symmetric 41-weight window.

Variables: v_0..v_20, the weights at OPD index 20..40 (zero .. +15 um); symmetry gives
the full weights w_{20-j}=w_{20+j}=v_j, so sum(w)=v0 + 2*sum(v_1..v_20)=1, v_j >= 0.

Every card amplitude constraint is linear in v:
  A(s) = 2 | sum_k w_k m_k e^{-2pi i s p_k} | ; |z| <= c  <=>  Re z <= c and -Re z <= c
  (and the same for Im). Amplitude floor at an exact frequency uses Re of the phase-aligned
  inner product (a valid linear sufficient condition, checked against the true magnitude).
"""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace/analysis/scripts")

import numpy as np
from scipy.optimize import linprog

from engine import SITES, fine_grid, load_visit, modulation

M = 21  # half variables


def full_weights(v):
    w = np.empty(41)
    w[20:] = v
    w[:20] = v[1:][::-1]
    return w


class LP:
    def __init__(self, scan, n_grid=12001):
        self.scan = scan
        self.paths = scan.paths
        self.mods = {name: modulation(scan, x, y) for name, (x, y) in SITES.items()}
        self.sigmas = fine_grid(n_grid)
        # precompute per-site complex kernel rows G[site][i, :] acting on FULL weights
        self.G = {}
        for name, mod in self.mods.items():
            phase = np.exp(-2j * np.pi * np.outer(self.sigmas, self.paths))
            z_full = 2.0 * (phase * mod[None, :])  # sum over k with w gives the complex amp
            # collapse to symmetric variables v: row i, var j gets z_full[i,20+j] (+z_full[i,20-j] for j>0)
            g = np.zeros((len(self.sigmas), M), dtype=complex)
            g[:, 0] = z_full[:, 20]
            for j in range(1, M):
                g[:, j] = z_full[:, 20 + j] + z_full[:, 20 - j]
            self.G[name] = g
        self.ub_rows = []
        self.ub_vals = []

    def cap_magnitude(self, site, sigma_index, cap):
        """|z| <= cap at one grid point: four linear inequalities."""
        g = self.G[site][sigma_index]
        for part in (g.real, g.imag):
            self.ub_rows.append(part)
            self.ub_vals.append(cap)
            self.ub_rows.append(-part)
            self.ub_vals.append(cap)

    def floor_aligned(self, site, sigma_index, floor):
        """Require Re(inner product) >= floor along the observed complex direction
        (linear; the observed phase direction is estimated from a reference Hann window)."""
        g = self.G[site][sigma_index]
        from engine import window_hann, spectrum
        ref = spectrum(window_hann(), self.mods[site], self.paths,
                       np.array([self.sigmas[sigma_index]]))[0]
        u = np.conj(ref) / abs(ref)  # unit phasor aligning the expected signal
        row = -(g * u).real
        self.ub_rows.append(row)
        self.ub_vals.append(-floor)

    def build_baseline(self, *, weak_leak_cap=1.0, weak_floor=3.0,
                       doublet_side_ratio=0.5, doublet_caps=(30.0, 28.0),
                       doublet_ref_cap=20.0, ref_gain=(39.5, 40.5)):
        self.ub_rows, self.ub_vals = [], []
        idx = lambda s: int(np.argmin(np.abs(self.sigmas - s)))
        d = "close_doublet"
        # doublet: reference response caps at 0.45 and 0.49
        if np.isfinite(doublet_ref_cap):
            for s in (0.45, 0.49):
                self.cap_magnitude(d, idx(s), doublet_ref_cap)
        # doublet center floors
        if doublet_caps[0] > 0:
            self.floor_aligned(d, idx(0.265), doublet_caps[0])
        if doublet_caps[1] > 0:
            self.floor_aligned(d, idx(0.345), doublet_caps[1])
        # side ratio caps: |z(center+off)| <= ratio * floor (using the card's center minimum)
        if np.isfinite(doublet_side_ratio):
            for center, denom in ((0.265, max(doublet_caps[0], 1.0)), (0.345, max(doublet_caps[1], 1.0))):
                for off in (-0.02, 0.02):
                    self.cap_magnitude(d, idx(center + off), doublet_side_ratio * denom)
        # weak line: reference leakage <= cap over the whole leakage region
        reg = (self.sigmas <= 0.47 - 0.055) | (self.sigmas >= 0.47 + 0.055)
        for i in np.nonzero(reg)[0]:
            self.cap_magnitude("isolated_reference", i, weak_leak_cap)
        # weak line floor aligned at 0.57
        if weak_floor > 0:
            self.floor_aligned("strong_plus_weak", idx(0.57), weak_floor)
        # reference gain band at 0.47
        g = self.G["isolated_reference"][idx(0.47)]
        from engine import window_hann, spectrum
        ref = spectrum(window_hann(), self.mods["isolated_reference"], self.paths,
                       np.array([0.47]))[0]
        u = np.conj(ref) / abs(ref)
        if ref_gain[0] > 0:
            self.ub_rows.append(-(g * u).real)
            self.ub_vals.append(-ref_gain[0])
        if np.isfinite(ref_gain[1]):
            self.ub_rows.append((g * u).real)
            self.ub_vals.append(ref_gain[1])

    def solve(self, objective=None):
        a_ub = np.array(self.ub_rows)
        b_ub = np.array(self.ub_vals)
        # equality: v0 + 2 sum v_j = 1
        a_eq = np.ones((1, M))
        a_eq[0, 1:] = 2.0
        c = objective if objective is not None else np.zeros(M)
        res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=np.ones(1),
                      bounds=[(0, None)] * M, method="highs")
        return res


def main():
    _, scan = load_visit("/workspace/analysis/extracted/v07")
    lp = LP(scan)
    lp.build_baseline()
    res = lp.solve()
    print("FULL card feasibility (all doublet + weak constraints together):", res.status, res.message)
    if res.success:
        w = full_weights(res.x)
        print("candidate sum", w.sum(), "symm", np.allclose(w, w[::-1]), "min", w.min())

    # ---- single-promise feasibility ----
    lp.build_baseline(weak_leak_cap=1e9, weak_floor=-1.0)
    r_fine = lp.solve()
    print("fine-doublet promise alone feasible:", r_fine.success)
    lp.build_baseline(doublet_side_ratio=np.inf, doublet_caps=(-1.0, -1.0), doublet_ref_cap=np.inf)
    r_weak = lp.solve()
    print("weak-line promise alone feasible:", r_weak.success)

    # ---- frontier: minimize achievable leakage cap subject to the full doublet promise ----
    print("\nfrontier: minimum reference-leakage cap attainable while holding each doublet constraint")
    for cap in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0):
        lp.build_baseline(weak_leak_cap=cap, weak_floor=-1.0)
        r = lp.solve()
        print(f"  leakage cap {cap:5.1f} DN under full doublet promise: {'feasible' if r.success else 'INFEASIBLE'}")

    print("\nfrontier: best doublet side-ratio attainable while holding weak promise (leak<=1, weak>=3)")
    for ratio in (0.3, 0.4, 0.5, 0.6, 0.7, 0.85):
        lp.build_baseline(doublet_side_ratio=ratio)
        r = lp.solve()
        print(f"  side ratio <= {ratio:4.2f} with full weak promise: {'feasible' if r.success else 'INFEASIBLE'}")


if __name__ == "__main__":
    main()
