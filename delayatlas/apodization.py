"""Common-apodization spectrum folio using one shared, nonnegative symmetric window.

The folio follows the public line-card convention exactly:

* one real nonnegative weight for every captured OPD, symmetric about the *actual*
  signed zero OPD and summing to one (zero weights allowed);
* the unmodulated background is read independently per exposure from a fixed native point;
* amplitude A(sigma) = 2 * | sum_k w_k (DN_k - background_k) exp(-2 pi i sigma OPD_k) |;
* phase is the angle of the same complex sum, referenced to the original signed zero.

The same weights are applied to every reported native site and to every independent return.
No per-pixel window mixing is performed.
"""
from dataclasses import dataclass
from math import degrees

import numpy as np

from .scans import Scan, native_plane, visits
from .values import InputError, finite_list, rounded, sequence

# Reporting band and grid from the public line card.
BAND_LOW = 0.1
BAND_HIGH = 2.0 / 3.0
GRID_POINTS = 12001
BACKGROUND_XY = (48, 19)
REFERENCE_FREQUENCY = 0.47
REFERENCE_GAIN = (39.5, 40.5)
WEAK_FREQUENCY = 0.57
DOUBLET_FREQUENCIES = (0.265, 0.345)

# Named native sites from the public card (x, y).
CARD_SITES = {
    "isolated_reference": (22, 27),
    "close_doublet": (48, 43),
    "strong_plus_weak": (30, 43),
}

# The single adopted common window for this teaching folio (41 OPDs, -15..+15 um at 0.75 um).
# Designed jointly from the measured single-line response and both teaching regions: it holds the
# weak-line promise (reference leakage <= 1 DN and the 4-DN 0.57 line >= 3 DN) while keeping the
# close doublet as two distinct peaks. It cannot also meet the doublet's strict 0.5 side-ratio
# margin, which is reported rather than hidden. See module docs and the saved finding for the cost.
ADOPTED_WEIGHTS = [
    0.004925087, 0.013342506, 0.002217979, 0.006496276, 0.017047685, 0.010255586, 0.012149954,
    0.021544528, 0.037010526, 0.013909507, 0.029315794, 0.031627035, 0.020918751, 0.031404118,
    0.038839487, 0.034620735, 0.036252093, 0.04620201, 0.030424516, 0.038532358, 0.045926937,
    0.038532358, 0.030424516, 0.04620201, 0.036252093, 0.034620735, 0.038839487, 0.031404118,
    0.020918751, 0.031627035, 0.029315794, 0.013909507, 0.037010526, 0.021544528, 0.012149954,
    0.010255586, 0.017047685, 0.006496276, 0.002217979, 0.013342506, 0.004925087,
]


def resolve_weights(options, count):
    """Use the explicit window when supplied, otherwise the adopted teaching folio window."""
    if options.get("common_weights") is None:
        options = {**options, "common_weights": ADOPTED_WEIGHTS}
    return parse_weights(options, count)


def parse_weights(options, count):
    """Validate an explicit common window against the card's weight contract."""
    raw = options.get("common_weights")
    if raw is None:
        raise InputError("Provide the adopted common window as one weight per captured OPD.")
    values = sequence(raw, "Common window weights", count, count)
    try:
        weights = np.asarray([float(v) for v in values], dtype=float)
    except (TypeError, ValueError) as exc:
        raise InputError("Every common window weight must be a real number.") from exc
    if not np.isfinite(weights).all():
        raise InputError("Common window weights must be finite.")
    if np.any(weights < 0.0):
        raise InputError("The common window must be nonnegative at every OPD.")
    if not np.allclose(weights, weights[::-1], atol=1e-9):
        raise InputError("The common window must be symmetric about the actual zero OPD.")
    total = float(weights.sum())
    if total <= 0.0 or abs(total - 1.0) > 1e-6:
        raise InputError("The common window weights must sum to one.")
    if abs(total - 1.0) > 1e-10:
        weights = weights / total
    return weights


def background_series(scan):
    """Read the unmodulated background independently from each exposure's native point."""
    x, y = BACKGROUND_XY
    values = []
    for exposure in scan.exposures:
        if not exposure.frame.valid[y, x]:
            raise InputError("The background read point is unsupported in one of the originals.")
        values.append(float(exposure.frame.rgb[y, x].mean()))
    return np.asarray(values, dtype=float)


def modulation_series(scan, x, y):
    """Per-exposure background-subtracted modulation; NaN where the site mask excludes a sample."""
    return scan.observed(x, y) - background_series(scan)


def weighted_spectrum(weights, modulation, paths, sigmas):
    """Card-convention complex weighted spectrum over a wavenumber grid."""
    kernel = np.exp(-2j * np.pi * np.outer(sigmas, paths))
    return 2.0 * kernel @ (weights * modulation)


def reporting_grid():
    return np.linspace(BAND_LOW, BAND_HIGH, GRID_POINTS)


def nearest_index(sigmas, target):
    return int(np.argmin(np.abs(sigmas - target)))


def local_maxima(amplitude, min_spacing=6):
    """Indices of strict local maxima with a small mutual-spacing merge."""
    peaks = [i for i in range(1, len(amplitude) - 1)
             if amplitude[i] > amplitude[i - 1] and amplitude[i] >= amplitude[i + 1]]
    kept = []
    for i in peaks:
        if kept and i - kept[-1] < min_spacing:
            if amplitude[i] > amplitude[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(i)
    return np.asarray(kept, dtype=int)


def peak_near(sigmas, amplitude, target, tolerance):
    """Strongest local maximum within tolerance of a target; None when absent."""
    candidates = local_maxima(amplitude)
    candidates = candidates[np.abs(sigmas[candidates] - target) <= tolerance]
    if not len(candidates):
        return None
    j = int(candidates[np.argmax(amplitude[candidates])])
    return {"sigma_per_um": rounded(sigmas[j], 7), "magnitude_dn": rounded(amplitude[j], 5),
            "offset_per_um": rounded(sigmas[j] - target, 7)}


def exact_response(weights, modulation, paths, target):
    """Complex card-convention response evaluated at one exact wavenumber."""
    z = weighted_spectrum(weights, modulation, paths, np.asarray([target], dtype=float))[0]
    return {"sigma_per_um": target, "magnitude_dn": rounded(abs(z), 5),
            "phase_deg": rounded(degrees(np.angle(z)), 4)}


@dataclass(frozen=True)
class SiteResult:
    site: str
    xy: tuple
    missing: int
    responses: dict
    peaks: object


def evaluate_site(weights, scan, name, xy, sigmas):
    """Run the full card measurement for one native site in one visit."""
    x, y = xy
    modulation = modulation_series(scan, x, y)
    missing = int(np.isnan(modulation).sum())
    if missing:
        return SiteResult(name, xy, missing, {}, None)
    coefficients = weighted_spectrum(weights, modulation, scan.paths, sigmas)
    amplitude = np.abs(coefficients)
    responses = {
        "reference_0p47": exact_response(weights, modulation, scan.paths, REFERENCE_FREQUENCY),
        "doublet_0p265": exact_response(weights, modulation, scan.paths, DOUBLET_FREQUENCIES[0]),
        "doublet_0p345": exact_response(weights, modulation, scan.paths, DOUBLET_FREQUENCIES[1]),
        "strong_0p47": exact_response(weights, modulation, scan.paths, REFERENCE_FREQUENCY),
        "weak_0p57": exact_response(weights, modulation, scan.paths, WEAK_FREQUENCY),
    }
    peaks = local_maxima(amplitude)
    return SiteResult(name, xy, 0, responses, (sigmas, amplitude, peaks))


def folio_card_criteria(weighted, sigmas):
    """Evaluate every numeric promise in the public card for the originating visit."""
    ref = weighted["isolated_reference"]
    doublet = weighted["close_doublet"]
    strong_weak = weighted["strong_plus_weak"]

    gain = ref.responses["reference_0p47"]["magnitude_dn"]

    # Reference leakage measured at the isolated (single-line) site, outside 0.47 +-0.055.
    ref_spectrum_amp = ref.peaks[1]
    outside = (sigmas <= REFERENCE_FREQUENCY - 0.055) | (sigmas >= REFERENCE_FREQUENCY + 0.055)
    leakage = float(np.max(ref_spectrum_amp[outside]))
    leakage_index = int(np.nonzero(outside)[0][np.argmax(ref_spectrum_amp[outside])])

    d_amp = doublet.peaks[1]
    r45 = d_amp[nearest_index(sigmas, 0.45)]
    r49 = d_amp[nearest_index(sigmas, 0.49)]
    c265 = doublet.responses["doublet_0p265"]["magnitude_dn"]
    c345 = doublet.responses["doublet_0p345"]["magnitude_dn"]
    side_ratios = {}
    side_amplitudes = {}
    for center, denom in ((0.265, c265), (0.345, c345)):
        for offset in (-0.02, 0.02):
            amp = float(d_amp[nearest_index(sigmas, center + offset)])
            side_amplitudes[rounded(center + offset, 4)] = rounded(amp, 5)
            side_ratios[rounded(center + offset, 4)] = rounded(amp / denom, 5)
    p265 = peak_near(sigmas, d_amp, 0.265, 0.018)
    p345 = peak_near(sigmas, d_amp, 0.345, 0.018)
    two_distinct = bool(
        p265 and p345
        and abs(p265["sigma_per_um"] - p345["sigma_per_um"]) > 2 * (sigmas[1] - sigmas[0]))

    sw_amp = strong_weak.peaks[1]
    weak_peak = peak_near(sigmas, sw_amp, WEAK_FREQUENCY, 0.018)
    strong_response = strong_weak.responses["strong_0p47"]
    weak_response = strong_weak.responses["weak_0p57"]

    fine = bool(max(r45, r49) <= 20.0 and c265 >= 30.0 and c345 >= 28.0
                and max(side_ratios.values()) <= 0.5 and two_distinct)
    weak_promise = bool(
        leakage <= 1.0 and weak_peak is not None
        and abs(weak_peak["sigma_per_um"] - WEAK_FREQUENCY) <= 0.018
        and weak_peak["magnitude_dn"] >= 3.0)

    return {
        "reference_gain_dn": rounded(gain, 5),
        "reference_gain_band": list(REFERENCE_GAIN),
        "reference_gain_in_band": bool(REFERENCE_GAIN[0] <= gain <= REFERENCE_GAIN[1]),
        "reference_leakage_max_dn": rounded(leakage, 5),
        "reference_leakage_at_per_um": rounded(sigmas[leakage_index], 7),
        "reference_leakage_cap_dn": 1.0,
        "reference_leakage_within_cap": bool(leakage <= 1.0),
        "doublet": {
            "response_0p45_dn": rounded(float(r45), 5),
            "response_0p49_dn": rounded(float(r49), 5),
            "reference_response_cap_dn": 20.0,
            "reference_response_within_cap": bool(max(r45, r49) <= 20.0),
            "center_0p265_dn": c265, "center_0p345_dn": c345,
            "center_minimum_dn": [30.0, 28.0],
            "centers_above_minimum": bool(c265 >= 30.0 and c345 >= 28.0),
            "side_amplitudes_dn": side_amplitudes,
            "side_to_center_ratios": side_ratios,
            "side_ratio_cap": 0.5,
            "side_ratio_within_cap": bool(max(side_ratios.values()) <= 0.5),
            "peak_near_0p265": p265, "peak_near_0p345": p345,
            "two_distinct_actual_peaks": two_distinct,
            "fine_doublet_promise_held": fine,
        },
        "weak_line": {
            "actual_line_per_um": WEAK_FREQUENCY,
            "location_tolerance_per_um": 0.018,
            "detected_peak": weak_peak,
            "exact_0p57_response_dn": weak_response["magnitude_dn"],
            "minimum_peak_dn": 3.0,
            "peak_above_minimum": bool(weak_peak is not None and weak_peak["magnitude_dn"] >= 3.0),
            "strong_0p47_response": strong_response,
            "weak_line_promise_held": weak_promise,
        },
    }


def weight_table(scan, weights):
    return [{"recorded_opd_um": rounded(float(path), 6),
             "delay_ticks": int(tick),
             "source_name": exposure.frame.metadata.original_name,
             "source_sha256": exposure.frame.metadata.original_sha256,
             "common_weight": rounded(float(weight), 10)}
            for exposure, tick, path, weight in
            zip(scan.exposures, scan.ticks, scan.paths, weights, strict=True)]


def compact_profile(sigmas, amplitude, every=24):
    indices = np.unique(np.r_[0, np.arange(1, len(sigmas), every), len(sigmas) - 1])
    return {"axis": finite_list(sigmas[indices], 7),
            "amplitude": finite_list(amplitude[indices], 5),
            "axis_label": "Wavenumber (cycles / µm)",
            "value_label": "Modulation (detector DN)"}


def common_apodization_folio(frames, options):
    """Adopt one common window and measure every card site in the originating visit."""
    scan = Scan.assemble(frames)
    weights = resolve_weights(options, len(scan.exposures))
    sigmas = reporting_grid()
    weighted = {}
    site_reports = {}
    for name, xy in CARD_SITES.items():
        result = evaluate_site(weights, scan, name, xy, sigmas)
        weighted[name] = result
        if result.missing:
            site_reports[name] = {"xy": list(xy), "missing_exposures": result.missing,
                                  "status": "unknown", "reason": "Required native observations are missing."}
        else:
            site_reports[name] = {"xy": list(xy), "missing_exposures": 0, "status": "measured",
                                  "responses": result.responses}
    incomplete = [name for name, result in weighted.items() if result.missing]
    if incomplete:
        raise InputError(
            "The originating folio needs complete OPD coverage at every card site. "
            "Unsupported site(s): " + ", ".join(incomplete) +
            ". Adopt the window on a complete visit; independent returns may still report gaps as unproven.")
    criteria = folio_card_criteria(weighted, sigmas)
    background = background_series(scan)
    statistics = {
        "native_exposures": len(scan.exposures),
        "opd_step_um": scan.step(),
        "opd_first_um": rounded(float(scan.paths[0]), 6),
        "opd_last_um": rounded(float(scan.paths[-1]), 6),
        "window_weight_count": int(len(weights)),
        "window_nonnegative": bool(np.all(weights >= 0.0)),
        "window_symmetric_about_zero": bool(np.allclose(weights, weights[::-1])),
        "window_sum": rounded(float(weights.sum()), 10),
        "window_zero_weight_count": int(np.sum(weights <= 1e-12)),
        "background_native_xy": list(BACKGROUND_XY),
        "background_min_dn": rounded(float(background.min()), 4),
        "background_max_dn": rounded(float(background.max()), 4),
        "fine_doublet_promise_held": criteria["doublet"]["fine_doublet_promise_held"],
        "weak_line_promise_held": criteria["weak_line"]["weak_line_promise_held"],
    }
    # The strongest-site spectrum drives the saved chart (strong + weak teaching region).
    chart_sigmas, chart_amp, _ = weighted["strong_plus_weak"].peaks
    report = {
        "statistics": statistics,
        "card_criteria": criteria,
        "site_measurements": site_reports,
        "common_window_weights": [rounded(float(w), 10) for w in weights],
        "weight_by_original": weight_table(scan, weights),
        "background_readings": [rounded(float(v), 4) for v in background],
        "spectral_profile": compact_profile(chart_sigmas, chart_amp),
        "doublet_profile": compact_profile(*weighted["close_doublet"].peaks[:2]),
        "reference_profile": compact_profile(*weighted["isolated_reference"].peaks[:2]),
        "used_originals": [item.native() for item in scan.exposures],
        "eligibility": {"eligible": True},
        "legend": ("One nonnegative symmetric unit-sum window is applied at every site. "
                   "Background is read per exposure from native (48, 19). Amplitude is twice the "
                   "magnitude of the weighted complex sum; phase keeps the original signed zero."),
    }
    x, y = CARD_SITES["strong_plus_weak"]
    return report, native_plane(scan, x=x, y=y)


def _line_verdict(result, target, floor_dn, tolerance):
    """Independent-return verdict for one promised actual line at one site."""
    if result.missing:
        return {"target_per_um": target, "status": "unknown",
                "reason": "Required native observations are missing; the line stays unproven.",
                "missing_exposures": result.missing}
    exact = None
    for row in result.responses.values():
        if row["sigma_per_um"] == target:
            exact = row
            break
    sigmas, amplitude, _ = result.peaks
    found = peak_near(sigmas, amplitude, target, tolerance)
    present = bool(found and found["magnitude_dn"] >= floor_dn)
    return {"target_per_um": target, "tolerance_per_um": tolerance,
            "minimum_magnitude_dn": floor_dn, "exact_response": exact,
            "detected_peak": found,
            "status": "present" if present else "not_established",
            "present": present}


def folio_return_verification(frames, options):
    """Verify an adopted folio's promised lines on one independent return, same window."""
    base, remote = visits(frames)
    weights = resolve_weights(options, len(base.exposures))
    if len(remote.exposures) != len(weights):
        raise InputError("The independent return must carry the same number of OPD originals as the adopted window.")
    if not np.allclose(base.paths, remote.paths, atol=1e-9):
        raise InputError("The independent return must share the original signed OPD lattice.")
    sigmas = reporting_grid()
    line_specs = {
        "isolated_reference": [(REFERENCE_FREQUENCY, 39.5, 0.018)],
        "close_doublet": [(0.265, 30.0, 0.018), (0.345, 28.0, 0.018)],
        "strong_plus_weak": [(REFERENCE_FREQUENCY, 3.0, 0.018), (WEAK_FREQUENCY, 3.0, 0.018)],
    }
    verdicts = {}
    remote_sites = {}
    for name, xy in CARD_SITES.items():
        result = evaluate_site(weights, remote, name, xy, sigmas)
        remote_sites[name] = result
        verdicts[name] = {
            "xy": list(xy),
            "missing_exposures": result.missing,
            "lines": [_line_verdict(result, target, floor, tol)
                      for target, floor, tol in line_specs[name]],
        }
    # A dominant strong line must never establish a missing weak line.
    sw = verdicts["strong_plus_weak"]
    for line in sw["lines"]:
        if line["target_per_um"] == WEAK_FREQUENCY and line["status"] == "not_established":
            line["reason"] = ("The weak 0.57 line is not independently established; the matching "
                              "0.47 strong line cannot substitute for it.")
    all_present = all(line["status"] == "present" for site in verdicts.values() for line in site["lines"])
    any_unknown = any(line["status"] == "unknown" for site in verdicts.values() for line in site["lines"])
    statistics = {
        "base_scan": base.id, "return_scan": remote.id,
        "common_window_weights": [rounded(float(w), 10) for w in weights],
        "every_promised_line_present": bool(all_present),
        "any_line_unproven": bool(any_unknown),
    }
    report = {
        "statistics": statistics,
        "return_verdicts": verdicts,
        "spectral_profile": compact_profile(*remote_sites["strong_plus_weak"].peaks[:2])
        if not remote_sites["strong_plus_weak"].missing else None,
        "eligibility": {"eligible": all_present},
        "legend": ("Every promised line is checked at its own native site under the adopted common "
                   "window and background convention. A dominant line never certifies a weaker one; "
                   "missing observations keep the line unproven."),
    }
    return report, native_plane(remote, x=CARD_SITES["strong_plus_weak"][0],
                                y=CARD_SITES["strong_plus_weak"][1])
