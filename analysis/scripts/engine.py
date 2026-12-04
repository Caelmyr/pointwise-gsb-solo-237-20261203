"""Spectral engine following the line-card common-window convention.

Amplitude convention (line-card.json):
  A(sigma) = 2 * | sum_k w_k * (DN_k - background_k) * exp(-2*pi*i*sigma*OPD_k) |
with 41 nonnegative weights, symmetric about the actual zero OPD, summing to 1.
Phase is the angle of the same complex sum, referenced to signed OPD zero.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from delayatlas.frame import from_upload
from delayatlas.scans import Scan

SITES = {
    "isolated_reference": (22, 27),
    "close_doublet": (48, 43),
    "strong_plus_weak": (30, 43),
}
BG_X, BG_Y = 48, 19
BAND = (0.1, 2.0 / 3.0)


def load_visit(visit_dir):
    visit_dir = Path(visit_dir)
    manifest = json.loads((visit_dir / "captures.json").read_text())
    frames = []
    for entry in manifest["captures"]:
        photo = (visit_dir / entry["photo"]).read_bytes()
        mask = (visit_dir / entry["support"]).read_bytes()
        frames.append(from_upload(photo, entry["metadata"], support_upload=mask,
                                  source_name=Path(entry["photo"]).name,
                                  support_name=Path(entry["support"]).name, synthetic=True))
    scan = Scan.assemble(frames)
    return manifest["label"], scan


def modulation(scan, x, y):
    """Per-exposure background-subtracted modulation; NaN where the mask excludes the site."""
    values = scan.observed(x, y)
    bg = np.array([float(ex.frame.rgb[BG_Y, BG_X].mean()) if ex.frame.valid[BG_Y, BG_X] else np.nan
                   for ex in scan.exposures])
    return values - bg


def window_rect(n=41):
    return np.ones(n) / n


def window_hann(n=41):
    w = np.hanning(n)
    return w / w.sum()


def window_hann_power(p, n=41):
    w = np.hanning(n) ** p
    return w / w.sum()


def window_blackman(alpha=0.16, n=41):
    """Generalized Blackman (alpha=0.16 exact Blackman; 0.2 Hann-like; Harris variants)."""
    k = np.arange(n)
    a0 = 1 - alpha
    w = a0 + 0.5 * np.cos(2 * np.pi * k / (n - 1)) + (alpha / 2) * np.cos(4 * np.pi * k / (n - 1))
    w = np.clip(w, 0, None)
    return w / w.sum()


def window_chebyshev(atten_db, n=41):
    """Dolph-Chebyshev window (numpy only), matching the standard N-point construction."""
    r = 10 ** (atten_db / 20.0)
    order = n - 1
    beta = np.cosh(np.arccosh(r) / order)
    k = np.arange(n)
    x = beta * np.cos(np.pi * k / order)          # argument runs beta ... -beta
    t = np.where(np.abs(x) <= 1, np.cos(order * np.arccos(np.clip(x, -1, 1))),
                 np.cosh(order * np.arccosh(np.clip(np.abs(x), 1, None))) * np.sign(x) ** order)
    w = (-1.0) ** k * t                            # standard Dolph kernel: max at centre, equal ripples
    w = np.clip(w, 0, None)
    return w / w.sum()


def spectrum(weights, mod, paths, sigmas):
    """Card-convention complex weighted spectrum. NaN modulation propagates as NaN."""
    weights = np.asarray(weights, dtype=float)
    kernel = np.exp(-2j * np.pi * np.outer(sigmas, paths))
    return 2.0 * kernel @ (weights * mod)


def fine_grid(n=12001):
    return np.linspace(BAND[0], BAND[1], n)


def local_peaks(amplitude, min_sigma=None, spacing_index=8):
    """Simple local-maximum peak finder on a dense regular grid."""
    idx = []
    for i in range(1, len(amplitude) - 1):
        if amplitude[i] > amplitude[i - 1] and amplitude[i] >= amplitude[i + 1]:
            if min_sigma is None or True:
                idx.append(i)
    # enforce spacing
    kept = []
    for i in idx:
        if kept and i - kept[-1] < spacing_index:
            if amplitude[i] > amplitude[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)
    return np.array(kept, dtype=int)


def amp_at(sigmas, amplitude, target):
    i = int(np.argmin(np.abs(sigmas - target)))
    return amplitude[i], sigmas[i]


def evaluate_window(weights, mods, paths, sigmas=None, full=True):
    """Evaluate every line-card criterion. mods: dict site -> modulation array (visit 7)."""
    if sigmas is None:
        sigmas = fine_grid()
    out = {"weight_sum": float(weights.sum()),
           "symmetric": bool(np.allclose(weights, weights[::-1], atol=1e-12)),
           "nonnegative": bool(np.all(weights >= -1e-14)),
           "zero_weights": int(np.sum(weights <= 1e-14))}
    spec = {}
    for name, mod in mods.items():
        coeff = spectrum(weights, mod, paths, sigmas)
        spec[name] = (coeff, np.abs(coeff))
    # ---- reference gain at isolated site, 0.47 ----
    ref_amp, ref_grid = amp_at(sigmas, spec["isolated_reference"][1], 0.47)
    out["reference_gain_0p47_dn"] = float(ref_amp)
    out["reference_gain_in_39p5_40p5"] = bool(39.5 <= ref_amp <= 40.5)
    # ---- fine doublet criteria ----
    d_amp = spec["close_doublet"][1]
    r45, _ = amp_at(sigmas, d_amp, 0.45)
    r49, _ = amp_at(sigmas, d_amp, 0.49)
    out["doublet_reference_response_0p45_dn"] = float(r45)
    out["doublet_reference_response_0p49_dn"] = float(r49)
    out["doublet_ref_leakage_le_20"] = bool(max(r45, r49) <= 20.0)
    c1, _ = amp_at(sigmas, d_amp, 0.265)
    c2, _ = amp_at(sigmas, d_amp, 0.345)
    out["doublet_center_0p265_dn"] = float(c1)
    out["doublet_center_0p345_dn"] = float(c2)
    out["doublet_centers_ge_30_28"] = bool(c1 >= 30.0 and c2 >= 28.0)
    sides = []
    for center in (0.265, 0.345):
        for off in (-0.02, 0.02):
            a, _ = amp_at(sigmas, d_amp, center + off)
            sides.append((center + off, float(a)))
    out["doublet_side_points"] = sides
    worst_ratio = max(a / c1 if s < 0.305 else a / c2 for s, a in sides)
    # map each side point to its own center for the card ratio
    ratios = {}
    for center, denom in ((0.265, c1), (0.345, c2)):
        for off in (-0.02, 0.02):
            a, _ = amp_at(sigmas, d_amp, center + off)
            ratios[round(center + off, 4)] = float(a / denom)
    out["doublet_side_to_center_ratios"] = ratios
    out["doublet_side_ratio_le_0p5"] = bool(max(ratios.values()) <= 0.5)
    # two actual resolved peaks near the centers
    peaks = local_peaks(d_amp)
    near1 = peaks[np.abs(sigmas[peaks] - 0.265) <= 0.018]
    near2 = peaks[np.abs(sigmas[peaks] - 0.345) <= 0.018]
    out["doublet_distinct_peak_near_0p265"] = [float(sigmas[i]) for i in near1]
    out["doublet_distinct_peak_near_0p345"] = [float(sigmas[i]) for i in near2]
    out["doublet_two_distinct_peaks"] = bool(len(near1) and len(near2) and
                                             set(near1).isdisjoint(set(near2)))
    out["fine_doublet_promise"] = bool(out["doublet_ref_leakage_le_20"] and
                                       out["doublet_centers_ge_30_28"] and
                                       out["doublet_side_ratio_le_0p5"] and
                                       out["doublet_two_distinct_peaks"])
    # ---- weak line criteria ----
    w_amp = spec["strong_plus_weak"][1]
    # Reference leakage is the 40 DN isolated line's leakage, measured at the isolated site,
    # over every reported wavenumber at least 0.055 away from 0.47 (the weak line lives at
    # strong_plus_weak, so that site's 0.57 content is the signal under test, not leakage).
    ref_only_amp = spec["isolated_reference"][1]
    leakage_region = (sigmas <= 0.47 - 0.055) | (sigmas >= 0.47 + 0.055)
    leakage_max = float(np.nanmax(ref_only_amp[leakage_region]))
    out["reference_leakage_max_dn"] = leakage_max
    out["weak_leakage_le_1"] = bool(leakage_max <= 1.0)
    # weak peak: local maximum within 0.57 +- 0.018, amplitude >= 3
    peaks = local_peaks(w_amp)
    candidates = peaks[np.abs(sigmas[peaks] - 0.57) <= 0.018]
    if len(candidates):
        j = candidates[int(np.argmax(w_amp[candidates]))]
        weak_peak_sigma = float(sigmas[j])
        weak_peak_amp = float(w_amp[j])
    else:
        weak_peak_sigma, weak_peak_amp = None, 0.0
    out["weak_peak_sigma"] = weak_peak_sigma
    out["weak_peak_amplitude_dn"] = weak_peak_amp
    out["weak_peak_ge_3"] = bool(weak_peak_amp >= 3.0)
    out["weak_line_promise"] = bool(out["weak_leakage_le_1"] and
                                    weak_peak_sigma is not None and
                                    abs(weak_peak_sigma - 0.57) <= 0.018 and
                                    weak_peak_amp >= 3.0)
    out["both_promises"] = bool(out["fine_doublet_promise"] and out["weak_line_promise"])
    if full:
        out["spectra"] = {name: (sigmas, amp) for name, (_, amp) in spec.items()}
    return out
