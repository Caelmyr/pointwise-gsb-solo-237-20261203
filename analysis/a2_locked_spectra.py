#!/usr/bin/env python3
"""Stage 2: locked signed spectral coefficients at the three card wavenumbers.

Uses the workbench's own transform (Hann window, weighted DC removal, signed
OPD zero phase reference). Refines each line wavenumber from the R12 separate
arms, then locks every visit's coefficient at those wavenumbers so one line's
residual is never borrowed by another.
"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, "/workspace/analysis/pylibs")
sys.path.insert(0, "/workspace")

import numpy as np

from delayatlas.intake import stage_capture_batch
from delayatlas.scans import Scan
from delayatlas.spectra import local_spectrum, window_weights

DATA = Path("/workspace/data/regional-origins-inputs")
CARD = json.loads((DATA / "receiver-card.json").read_text())
POINTS = CARD["native_points"]
WN = CARD["native_wavenumbers_per_um"]
ZIPS = ["R12", "R13", "R14", "R15", "R17", "R19"]


def load_scan(tag):
    raw = (DATA / f"{tag}-native.zip").read_bytes()
    intake = stage_capture_batch(io.BytesIO(raw))
    return Scan.assemble(list(intake.frames))


def locked_coefficient(scan, x, y, sigma, window="hann"):
    """Complex coefficient at exactly sigma, with the workbench convention."""
    values = scan.observed(x, y)
    if not np.isfinite(values).all():
        return None
    paths = scan.paths
    w = window_weights(len(values), window)
    total = w.sum()
    centre = np.sum(values * w) / total
    lock = np.exp(-2j * np.pi * sigma * paths)
    return complex(2 * np.sum((values - centre) * w * lock) / total)


def peak_near(scan, x, y, target, floor=8.0):
    spec = local_spectrum(scan, x, y, {"window": "hann", "minimum_line_dn": floor})
    line = spec.observed_line(target, floor, 0.03)
    return line


def main():
    scans = {tag: load_scan(tag) for tag in ZIPS}
    out = {}

    # --- refine true line wavenumbers on the R12 separate arms ---
    r12 = scans["R12"]
    lx, ly = POINTS["left_source"]
    rx, ry = POINTS["right_source"]
    refined = {}
    for key, target, arm in (
        ("label_left", WN["signed_label"], "left"),
        ("left_guide", WN["left_guide"], "left"),
        ("label_right", WN["signed_label"], "right"),
        ("right_guide", WN["right_guide"], "right"),
    ):
        x, y = (lx, ly) if arm == "left" else (rx, ry)
        line = peak_near(r12, x, y, target)
        refined[key] = line
    out["R12_separate_arm_peaks"] = refined

    sigmas = {
        "label": refined["label_left"]["sigma_per_um"],
        "left_guide": refined["left_guide"]["sigma_per_um"],
        "right_guide": refined["right_guide"]["sigma_per_um"],
    }
    out["locked_wavenumbers_per_um"] = sigmas

    # --- locked coefficients everywhere a point is supported ---
    rows = {}
    for tag, scan in scans.items():
        per = {}
        for name, (x, y) in POINTS.items():
            if not all(e.frame.valid[y, x] for e in scan.exposures):
                per[name] = None
                continue
            coeffs = {}
            for key, sigma in sigmas.items():
                c = locked_coefficient(scan, x, y, sigma)
                coeffs[key] = {
                    "re": round(c.real, 4), "im": round(c.imag, 4),
                    "magnitude": round(abs(c), 4),
                    "phase_deg": round(np.degrees(np.angle(c)), 3),
                }
            per[name] = coeffs
        rows[tag] = per
    out["locked_coefficients"] = rows
    print(json.dumps(out, indent=1, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
