"""Load line-card visits through DelayAtlas readers and characterize the raw interferograms.

Usage: python -I explore.py <visit_dir> ...
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np
from PIL import Image

from delayatlas.frame import from_upload
from delayatlas.stage import read_stage
from delayatlas.scans import Scan

SITES = {
    "isolated_reference": (22, 27),
    "close_doublet": (48, 43),
    "strong_plus_weak": (30, 43),
}
BG = (48, 19)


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


def main(dirs):
    for visit_dir in dirs:
        label, scan = load_visit(visit_dir)
        paths = scan.paths
        step = scan.step()
        print("=" * 78)
        print(label, "| visit id", scan.id, "| role", scan.role)
        print("n =", len(paths), "| step", step, "µm | span", paths[0], "to", paths[-1],
              "| zero present:", bool(np.any(paths == 0.0)))
        print("OPD grid ticks:", scan.ticks[:5], "...", scan.ticks[-5:])
        # background per exposure
        bg = np.array([float(ex.frame.rgb[BG[1], BG[0]].mean()) if ex.frame.valid[BG[1], BG[0]] else np.nan
                       for ex in scan.exposures])
        print(f"background @ {BG}: min {np.nanmin(bg):.3f} max {np.nanmax(bg):.3f} "
              f"mean {np.nanmean(bg):.4f} std {np.nanstd(bg):.4f} n_nan {np.isnan(bg).sum()}")
        for name, (x, y) in SITES.items():
            measured = scan.observed(x, y)
            n_missing = int(np.isnan(measured).sum())
            finite = measured[np.isfinite(measured)]
            print(f"  {name:20s} xy=({x},{y}) missing={n_missing:2d} "
                  f"DN min {finite.min():7.3f} max {finite.max():7.3f} "
                  f"mean {finite.mean():8.3f} ptp {np.ptp(finite):7.3f}")
        # support coverage summary
        common = scan.common_support()
        print("common supported pixels:", int(common.sum()), "of", common.size)


if __name__ == "__main__":
    main(sys.argv[1:])
