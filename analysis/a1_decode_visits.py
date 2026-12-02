#!/usr/bin/env python3
"""Stage 1: decode every regional-origins visit with the workbench's own code.

Reads each intake ZIP through delayatlas.intake, decodes signed OPD through
delayatlas.stage, and reports scan identity, OPD lattice, support and the raw
grayscale DN series at every native point named in receiver-card.json.
"""
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

sys.path.insert(0, "/workspace/analysis/pylibs")
sys.path.insert(0, "/workspace")

import numpy as np

from delayatlas.intake import stage_capture_batch
from delayatlas.stage import read_stage
from delayatlas.scans import Scan

DATA = Path("/workspace/data/regional-origins-inputs")
CARD = json.loads((DATA / "receiver-card.json").read_text())
POINTS = CARD["native_points"]
ZIPS = ["R12", "R13", "R14", "R15", "R17", "R19"]


def load_visit(tag):
    raw = (DATA / f"{tag}-native.zip").read_bytes()
    intake = stage_capture_batch(io.BytesIO(raw))
    frames = list(intake.frames)
    stages = [read_stage(f) for f in frames]
    scan = Scan.assemble(frames)
    return intake, scan, stages


def main():
    summary = {}
    for tag in ZIPS:
        intake, scan, stages = load_visit(tag)
        ticks = scan.ticks
        paths = scan.paths
        info = {
            "label": intake.title,
            "n": len(scan.exposures),
            "scan_id": scan.id,
            "role": scan.role,
            "ticks_first": int(ticks[0]),
            "ticks_last": int(ticks[-1]),
            "opd_first_um": float(paths[0]),
            "opd_last_um": float(paths[-1]),
            "uniform_step_um": float(np.diff(paths)[0]),
            "shape": list(scan.shape),
            "common_support_pixels": int(scan.common_support().sum()),
        }
        series = {}
        for name, (x, y) in POINTS.items():
            vals = scan.observed(x, y)
            support = [bool(e.frame.valid[y, x]) for e in scan.exposures]
            series[name] = {
                "xy": [x, y],
                "n_supported": int(sum(support)),
                "dn_min": float(np.nanmin(vals)),
                "dn_max": float(np.nanmax(vals)),
                "dn_first5": [float(v) for v in vals[:5]],
                "dn_last5": [float(v) for v in vals[-5:]],
            }
        info["points"] = series
        summary[tag] = info
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
