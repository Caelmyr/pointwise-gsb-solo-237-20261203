#!/usr/bin/env python3
"""Stage 4: R12 linearity witness and return-scan re-reading with tap r bands."""
import io
import json
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, "/workspace/analysis/pylibs")
sys.path.insert(0, "/workspace")

import numpy as np

from delayatlas.intake import stage_capture_batch
from delayatlas.scans import Scan
from delayatlas.spectra import window_weights

DATA = Path("/workspace/data/regional-origins-inputs")
CARD = json.loads((DATA / "receiver-card.json").read_text())
P = CARD["native_points"]
SIG = {"label": 0.2405599, "left_guide": 0.3697917, "right_guide": 0.5201823}
TOL = F(str(CARD["ADC_linear_DN_tolerance"]))
ZIPS = ["R12", "R13", "R14", "R15", "R17", "R19"]


def load(tag):
    intake = stage_capture_batch(io.BytesIO((DATA / f"{tag}-native.zip").read_bytes()))
    return Scan.assemble(list(intake.frames))


def coeff(scan, x, y, sigma):
    v = scan.observed(x, y)
    if not np.isfinite(v).all():
        return None
    w = window_weights(len(v), "hann")
    c = np.sum(v * w) / w.sum()
    z = np.exp(-2j * np.pi * sigma * scan.paths)
    return complex(2 * np.sum((v - c) * w * z) / w.sum())


scans = {t: load(t) for t in ZIPS}
report = {}

# ---------- R12: same-visit linearity of the mixing relation on raw OPD series ----------
r12 = scans["R12"]
lx, ly = P["left_source"]; rx, ry = P["right_source"]; mx, my = P["mixed_receiver"]
L = r12.observed(lx, ly); R = r12.observed(rx, ry); M = r12.observed(mx, my)
# tap r from this same original (integer gray codes, dark subtracted)
tap = {n: r12.observed(*P[n])[0] for n in ("left_light_tap", "right_light_tap", "dark_tap")}
nL, nR, D = tap["left_light_tap"] - tap["dark_tap"], tap["right_light_tap"] - tap["dark_tap"], tap["dark_tap"]
r_tap = nL / (nL + nR)
# least squares: M = b + r L + (1-r) R ; solve (b, r)
A = np.column_stack([np.ones_like(L), L - R])
y = M - R
(b, r_fit), *_ = np.linalg.lstsq(A, y, rcond=None)
resid = M - (b + r_fit * L + (1 - r_fit) * R)
report["R12_linearity"] = {
    "tap_codes": tap, "r_from_taps": round(r_tap, 6),
    "background_dn": round(float(b), 4), "r_from_all_41_opd_samples": round(float(r_fit), 6),
    "residual_dn": {"max_abs": round(float(np.abs(resid).max()), 4),
                    "rms": round(float(np.sqrt((resid**2).mean())), 4),
                    "within_half_code": bool(np.abs(resid).max() <= 0.5)},
    "r_estimate_gap": round(abs(float(r_fit) - r_tap), 6),
}

# guide-amplitude r cross-check on R12
gL12 = coeff(r12, lx, ly, SIG["left_guide"]).real
gR12 = coeff(r12, rx, ry, SIG["right_guide"]).real
mL12 = coeff(r12, mx, my, SIG["left_guide"]).real
mR12 = coeff(r12, mx, my, SIG["right_guide"]).real
report["R12_guide_crosscheck"] = {
    "arm_left_guide": round(gL12, 4), "arm_right_guide": round(gR12, 4),
    "mixed_left_guide": round(mL12, 4), "mixed_right_guide": round(mR12, 4),
    "r_from_left_guide": round(mL12 / gL12, 6), "r_from_right_guide": round(1 - mR12 / gR12, 6),
}

# ---------- every visit: locked signed labels, guides, tap r half-code band ----------
rows = {}
for tag in ZIPS:
    sc = scans[tag]
    supported = all(e.frame.valid[my, mx] for e in sc.exposures)
    if not supported:
        continue
    c_label = coeff(sc, mx, my, SIG["label"])
    c_gl = coeff(sc, mx, my, SIG["left_guide"])
    c_gr = coeff(sc, mx, my, SIG["right_guide"])
    codes = {n: float(sc.observed(*P[n])[0]) for n in ("left_light_tap", "right_light_tap", "dark_tap")}
    nL = F(str(codes["left_light_tap"])) - F(str(codes["dark_tap"]))
    nR = F(str(codes["right_light_tap"])) - F(str(codes["dark_tap"]))
    q = nL + nR
    r_hat = nL / q
    r_lo = (nL - 2 * TOL) / q
    r_hi = (nL + TOL) / (q - TOL)
    # guide-only r bounds using arm guide interval [39,41]
    gl_lo, gl_hi = c_gl.real / 41.0, c_gl.real / 39.0
    gr_lo, gr_hi = 1 - c_gr.real / 39.0, 1 - c_gr.real / 41.0
    rows[tag] = {
        "signed_label_dn": round(c_label.real, 4),
        "left_guide_dn": round(c_gl.real, 4), "right_guide_dn": round(c_gr.real, 4),
        "weak_guide_dn": round(min(c_gl.real, c_gr.real), 4),
        "tap_codes": codes, "r_hat": round(float(r_hat), 6),
        "r_half_code_band": [round(float(r_lo), 6), round(float(r_hi), 6)],
        "r_band_from_left_guide": [round(gl_lo, 6), round(gl_hi, 6)],
        "r_band_from_right_guide": [round(gr_lo, 6), round(gr_hi, 6)],
        "guide_bands_overlap_tap_band": bool(
            max(r_lo, F(str(gl_lo)), F(str(gr_lo))) <= min(r_hi, F(str(gl_hi)), F(str(gr_hi)))),
    }
report["visits"] = rows

# ---------- swap qualification re-signed at each return's own r band ----------
AL, AH = F(26), F(30)
def envelopes(r):
    # In-place: left card positive r*A_L, right card negative -(1-r)*A_R.
    inplace = (r * AL - (1 - r) * AH, r * AH - (1 - r) * AL)
    # Swapped: the negative card is now on the left, positive on the right.
    swapped = ((1 - r) * AL - r * AH, (1 - r) * AH - r * AL)
    return inplace, swapped

for tag, row in rows.items():
    if tag == "R12":
        continue
    rlo, rhi = F(str(row["r_half_code_band"][0])), F(str(row["r_half_code_band"][1]))
    obs = F(str(row["signed_label_dn"]))
    # membership across the whole r band: evaluate envelopes at both band edges
    def membership(r):
        ip, sw = envelopes(r)
        in_ip = ip[0] - TOL <= obs <= ip[1] + TOL
        in_sw = sw[0] - TOL <= obs <= sw[1] + TOL
        return in_ip, in_sw
    m_lo = membership(rlo); m_hi = membership(rhi)
    inplace_possible = m_lo[0] or m_hi[0]
    swapped_possible = m_lo[1] or m_hi[1]
    if inplace_possible and swapped_possible:
        verdict = "indeterminate-both-placements-possible"
    elif inplace_possible:
        verdict = "in-place-only"
    elif swapped_possible:
        verdict = "swapped-only"
    else:
        verdict = "no-placement-supported-missing-evidence"
    # guaranteed |label| at this r (worst case over amplitudes and r-band edges)
    worst = min(
        min(abs(float(rlo * AL - (1 - rlo) * AH)), abs(float(rlo * AH - (1 - rlo) * AL))),
        min(abs(float(rhi * AL - (1 - rhi) * AH)), abs(float(rhi * AH - (1 - rhi) * AL))),
    )
    row["swap_verdict"] = verdict
    row["worst_case_label_magnitude_at_this_r_dn"] = round(worst, 4)
    row["observed_label_clears_14_with_half_code"] = bool(abs(obs) - TOL >= 14)

print(json.dumps(report, indent=1, ensure_ascii=False, allow_nan=False))
