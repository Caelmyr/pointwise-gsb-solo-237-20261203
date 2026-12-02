"""Mixed optical receiver cards for half-period opposing tagged samples.

The receiver holds one detector fed by two fixed optical arms with fractions
r and 1-r. The two tagged cards carry opposing signed label phases at one
wavenumber; two further guide wavenumbers stay attached to the fixed arms.
Only signed OPD read from the original stage cards is used, and every line is
evaluated at one locked wavenumber so one line's fitting residual is never
borrowed by another line.
"""
from dataclasses import dataclass

import numpy as np

from .scans import Scan, native_plane
from .spectra import local_spectrum, window_name, window_weights
from .values import InputError, integer, rounded, value_range


# Receiver-card material class limits (detector DN), from the station work card.
LABEL_LOW, LABEL_HIGH = 26.0, 30.0
GUIDE_LOW, GUIDE_HIGH = 39.0, 41.0
FRACTION_LOW, FRACTION_HIGH = 0.15, 0.85
GUIDE_REQUIRED = 16.0
LABEL_REQUIRED = 14.0
HALF_CODE = 0.5
LINE_TOLERANCE_PER_UM = 0.03

DEFAULT_POINTS = {
    "left_source": (30, 43), "right_source": (68, 43), "mixed_receiver": (48, 43),
    "left_light_tap": (20, 27), "right_light_tap": (78, 27), "dark_tap": (46, 27),
}
DEFAULT_WAVENUMBERS = {"label": 0.24, "left_guide": 0.37, "right_guide": 0.52}
ADOPTED_FRACTION = 11.0 / 14.0


def _point(options, prefix, fallback):
    return (
        integer(options.get(prefix + "_x", fallback[0]), prefix + " detector column", 0, 100000),
        integer(options.get(prefix + "_y", fallback[1]), prefix + " detector row", 0, 100000),
    )


def _all_points(options):
    return {name: _point(options, name, xy) for name, xy in DEFAULT_POINTS.items()}


def _check_wavenumbers(nominal, nyquist):
    for key, value in nominal.items():
        value_range(value, key + " wavenumber", 0.001, nyquist, inclusive=False)
    if not nominal["label"] < nominal["left_guide"] < nominal["right_guide"]:
        raise InputError("Order the wavenumbers label < left guide < right guide.")


def _supported(scan, x, y):
    return all(exposure.frame.valid[y, x] for exposure in scan.exposures)


def _locked_coefficient(scan, x, y, sigma, window):
    """Complex coefficient at exactly sigma; one line never borrows another's residual."""
    values = scan.observed(x, y)
    if not np.isfinite(values).all():
        return None
    weights = window_weights(len(values), window)
    centre = np.sum(values * weights) / weights.sum()
    lock = np.exp(-2j * np.pi * sigma * scan.paths)
    return complex(2 * np.sum((values - centre) * weights * lock) / weights.sum())


def _refine(scan, x, y, target, window):
    spectrum = local_spectrum(scan, x, y, {"window": window, "minimum_line_dn": 8})
    line = spectrum.observed_line(target, 8, LINE_TOLERANCE_PER_UM)
    if line is None:
        raise InputError(f"No original spectral line near {target:g} cycles/µm at ({x}, {y}).")
    return line


@dataclass(frozen=True)
class ReceiverEvidence:
    points: dict
    sigmas: dict
    coefficients: dict


def _read_receiver(scan, points, nominal, window, *, require_arms):
    nyquist = 0.5 / scan.step()
    _check_wavenumbers(nominal, nyquist)
    for name in ("left_source", "right_source"):
        if require_arms and not _supported(scan, *points[name]):
            raise InputError(f"The {name.replace('_', ' ')} must stay independently readable on this original.")
    if not _supported(scan, *points["mixed_receiver"]):
        raise InputError("The mixed receiver site is not supported across the full OPD sweep.")
    for tap in ("left_light_tap", "right_light_tap", "dark_tap"):
        if not _supported(scan, *points[tap]):
            raise InputError(f"The {tap.replace('_', ' ')} is not supported; same-original tap r cannot be checked.")

    sigmas = dict(nominal)
    if require_arms:
        lx, ly = points["left_source"]
        rx, ry = points["right_source"]
        sigmas["label"] = _refine(scan, lx, ly, nominal["label"], window)["sigma_per_um"]
        sigmas["left_guide"] = _refine(scan, lx, ly, nominal["left_guide"], window)["sigma_per_um"]
        sigmas["right_guide"] = _refine(scan, rx, ry, nominal["right_guide"], window)["sigma_per_um"]

    coefficients = {}
    for name, (x, y) in points.items():
        if not _supported(scan, x, y):
            coefficients[name] = None
            continue
        coefficients[name] = {
            key: _locked_coefficient(scan, x, y, sigma, window) for key, sigma in sigmas.items()
        }
    return ReceiverEvidence(points, sigmas, coefficients)


def _signed(coefficient):
    return None if coefficient is None else rounded(coefficient.real, 5)


def _tap_band(scan, points):
    """Same-original integer gray codes; dark subtracted; half-code r band."""
    codes = {}
    for name in ("left_light_tap", "right_light_tap", "dark_tap"):
        x, y = points[name]
        value = float(scan.observed(x, y)[0])
        if value != round(value):
            raise InputError(f"The {name.replace('_', ' ')} code must be an original gray code.")
        codes[name] = value
    left = codes["left_light_tap"] - codes["dark_tap"]
    right = codes["right_light_tap"] - codes["dark_tap"]
    if left <= 2 * HALF_CODE or right <= 2 * HALF_CODE:
        raise InputError("The dark-subtracted tap codes are too small to bound the receiver fraction.")
    total = left + right
    estimate = left / total
    return {
        "codes": {key: int(value) for key, value in codes.items()},
        "fraction_left": rounded(estimate, 6),
        "fraction_band": [rounded((left - 2 * HALF_CODE) / total, 6),
                          rounded((left + HALF_CODE) / (total - HALF_CODE), 6)],
    }


def _envelope(r):
    """Worst-case signed label coefficient intervals over both arm amplitudes."""
    in_place = (r * LABEL_LOW - (1 - r) * LABEL_HIGH, r * LABEL_HIGH - (1 - r) * LABEL_LOW)
    swapped = ((1 - r) * LABEL_LOW - r * LABEL_HIGH, (1 - r) * LABEL_HIGH - r * LABEL_LOW)
    return in_place, swapped


def _guarantee_windows():
    guide = (GUIDE_REQUIRED / GUIDE_LOW, 1 - GUIDE_REQUIRED / GUIDE_LOW)
    swap_low = (LABEL_LOW - LABEL_REQUIRED) / (LABEL_LOW + LABEL_HIGH)
    swap_high = (LABEL_HIGH + LABEL_REQUIRED) / (LABEL_LOW + LABEL_HIGH)
    return guide, ((FRACTION_LOW, swap_low), (swap_high, FRACTION_HIGH))


def _nominal_wavenumbers(options):
    return {
        key: value_range(options.get(key + "_per_um", fallback), key + " wavenumber", 0.001, 4.0)
        for key, fallback in DEFAULT_WAVENUMBERS.items()
    }


def receiver_card(frames, options):
    """Issue the material redo card from separately photographed original arms."""
    scan = Scan.assemble(frames)
    window = window_name(options)
    points = _all_points(options)
    nominal = _nominal_wavenumbers(options)
    evidence = _read_receiver(scan, points, nominal, window, require_arms=True)
    tap = _tap_band(scan, points)

    chosen = value_range(options.get("receiver_fraction_left", ADOPTED_FRACTION),
                         "Adopted left receiver fraction", FRACTION_LOW, FRACTION_HIGH)
    guide_window, swap_windows = _guarantee_windows()
    guide_ok = guide_window[0] <= chosen <= guide_window[1]
    swap_ok = any(lo <= chosen <= hi for lo, hi in swap_windows)

    weak_guide = min(chosen * GUIDE_LOW, (1 - chosen) * GUIDE_LOW)
    in_place, swapped = _envelope(chosen)
    label_margin = min(abs(in_place[0]), abs(in_place[1]), abs(swapped[0]), abs(swapped[1]))

    # Pareto alternatives: the other guarantee kept exactly, with this one's real cost.
    def tradeoff(fraction):
        env_ip, env_sw = _envelope(fraction)
        label = min(abs(edge) for edge in (*env_ip, *env_sw))
        guide = min(fraction * GUIDE_LOW, (1 - fraction) * GUIDE_LOW)
        return {
            "fraction_left": rounded(fraction, 6),
            "weak_guide_worst_case_dn": rounded(guide, 4),
            "worst_case_swap_label_dn": rounded(label, 4),
            "weak_guide_shortfall_vs_16_dn": rounded(GUIDE_REQUIRED - guide, 4),
            "swap_label_shortfall_vs_14_dn": rounded(LABEL_REQUIRED - label, 4),
        }

    nearest_guide_fraction = min((guide_window[0], guide_window[1]),
                                 key=lambda value: abs(value - chosen))
    if swap_ok and not guide_ok:
        adopted_keeps, surrendered = "swap-label-14-dn", "the 16 DN weak-guide guarantee"
    elif guide_ok and not swap_ok:
        adopted_keeps, surrendered = "both-guides-16-dn", "the 14 DN signed-label swap guarantee"
    elif swap_ok and guide_ok:
        adopted_keeps, surrendered = "both", "nothing"
    else:
        adopted_keeps, surrendered = "neither", "both guarantees"
    guarantee_tradeoff = {
        "guarantees_share_any_fraction": False,
        "adopted_keeps": adopted_keeps,
        "surrendered": surrendered,
        "surrendered_cost": (
            f"Weak guide is guaranteed only to {weak_guide:.4f} DN, "
            f"{GUIDE_REQUIRED - weak_guide:.4f} DN short of the 16 DN request; the strong guide stays "
            f"at {max(chosen * GUIDE_LOW, (1 - chosen) * GUIDE_LOW):.4f} DN or more."
        ),
        "best_guide_priority_alternative": tradeoff(nearest_guide_fraction),
        "adopted_setting": tradeoff(chosen),
    }

    arm_rows = []
    for name in ("left_source", "right_source"):
        coeffs = evidence.coefficients[name]
        arm_rows.append({
            "source": name, "native_x": points[name][0], "native_y": points[name][1],
            "signed_label_dn": _signed(coeffs["label"]),
            "own_guide_dn": _signed(coeffs["left_guide" if name == "left_source" else "right_guide"]),
            "label_phase_deg": rounded(np.degrees(np.angle(coeffs["label"])), 3),
        })
    mixed = evidence.coefficients["mixed_receiver"]

    statistics = {
        "scan_id": scan.id, "adopted_fraction_left": rounded(chosen, 6),
        "fraction_allowed_interval": [FRACTION_LOW, FRACTION_HIGH],
        "guide_guarantee_window": [rounded(guide_window[0], 6), rounded(guide_window[1], 6)],
        "swap_guarantee_windows": [[rounded(lo, 6), rounded(hi, 6)] for lo, hi in swap_windows],
        "both_guides_16_dn_guaranteed": guide_ok,
        "swap_label_14_dn_guaranteed": swap_ok,
        "weak_guide_worst_case_dn": rounded(weak_guide, 4),
        "weak_guide_margin_vs_16_dn": rounded(weak_guide - GUIDE_REQUIRED, 4),
        "worst_case_swap_label_dn": rounded(label_margin, 4),
        "swap_label_margin_vs_14_dn": rounded(label_margin - LABEL_REQUIRED, 4),
        "setup_tap_fraction_left": tap["fraction_left"],
    }
    report = {
        "statistics": statistics,
        "card_wavenumbers_per_um": {key: rounded(value, 7) for key, value in evidence.sigmas.items()},
        "separate_arm_evidence": arm_rows,
        "mixed_receiver_reading": {
            "native_x": points["mixed_receiver"][0], "native_y": points["mixed_receiver"][1],
            "signed_label_dn": _signed(mixed["label"]),
            "left_guide_dn": _signed(mixed["left_guide"]),
            "right_guide_dn": _signed(mixed["right_guide"]),
        },
        "tap_evidence": tap,
        "label_envelopes_at_adopted_fraction": {
            "in_place_dn": [rounded(in_place[0], 4), rounded(in_place[1], 4)],
            "swapped_dn": [rounded(swapped[0], 4), rounded(swapped[1], 4)],
        },
        "guide_envelopes_at_adopted_fraction": {
            "left_arm_dn": [rounded(chosen * GUIDE_LOW, 4), rounded(chosen * GUIDE_HIGH, 4)],
            "right_arm_dn": [rounded((1 - chosen) * GUIDE_LOW, 4), rounded((1 - chosen) * GUIDE_HIGH, 4)],
        },
        "guarantee_tradeoff": guarantee_tradeoff,
        "legend": ("Card issued from separate original arms with real signed OPD and a common physical zero. "
                   "The adopted fraction keeps the guaranteed signed-label swap separation; the weak guide is "
                   "registered with its actual margin because the two guarantees have no common fraction."),
    }
    report["eligibility"] = {"eligible": bool(swap_ok)}
    if not swap_ok:
        report["decision"] = {
            "usable": False,
            "reason": "This fraction cannot keep the 14 DN signed-label swap separation for every allowed arm amplitude.",
        }
    x, y = points["mixed_receiver"]
    return report, native_plane(scan, x=x, y=y)


def _classify(observed, band):
    """Membership over the whole half-code r band, with half-code reading tolerance."""
    in_place_any = swapped_any = False
    worst_magnitude = np.inf
    for fraction in band:
        in_place, swapped = _envelope(fraction)
        in_place_any |= in_place[0] - HALF_CODE <= observed <= in_place[1] + HALF_CODE
        swapped_any |= swapped[0] - HALF_CODE <= observed <= swapped[1] + HALF_CODE
        worst_margin = min(abs(edge) for edge in (*in_place, *swapped))
        worst_magnitude = min(worst_magnitude, worst_margin)
    if in_place_any and swapped_any:
        verdict = "both-placements-possible"
    elif swapped_any:
        verdict = "swapped-only"
    elif in_place_any:
        verdict = "in-place-only"
    else:
        verdict = "missing-evidence-no-placement-supported"
    return verdict, rounded(float(worst_magnitude), 4)


def receiver_return(frames, options):
    """Re-read one assembled receiver against an existing card's wavenumbers."""
    scan = Scan.assemble(frames)
    window = window_name(options)
    points = _all_points(options)
    nominal = _nominal_wavenumbers(options)
    evidence = _read_receiver(scan, points, nominal, window, require_arms=False)
    tap = _tap_band(scan, points)
    band = tap["fraction_band"]
    mixed = evidence.coefficients["mixed_receiver"]
    observed = mixed["label"].real
    verdict, worst_magnitude = _classify(observed, band)

    # Independent guide-only fraction bands, cross-checked against the tap band.
    gl, gr = mixed["left_guide"].real, mixed["right_guide"].real
    guide_bands = {
        "from_left_guide": [rounded(gl / GUIDE_HIGH, 6), rounded(gl / GUIDE_LOW, 6)],
        "from_right_guide": [rounded(1 - gr / GUIDE_LOW, 6), rounded(1 - gr / GUIDE_HIGH, 6)],
    }
    overlap_lo = max(band[0], guide_bands["from_left_guide"][0], guide_bands["from_right_guide"][0])
    overlap_hi = min(band[1], guide_bands["from_left_guide"][1], guide_bands["from_right_guide"][1])
    guides_corroborate = overlap_lo <= overlap_hi

    clears_label = abs(observed) - HALF_CODE >= LABEL_REQUIRED
    weak_guide = min(gl, gr)
    statistics = {
        "scan_id": scan.id, "observed_fraction_left": tap["fraction_left"],
        "fraction_half_code_band": band, "swap_verdict": verdict,
        "observed_signed_label_dn": rounded(observed, 5),
        "observed_label_clears_14_dn_with_half_code": bool(clears_label),
        "worst_case_label_magnitude_at_this_fraction_dn": worst_magnitude,
        "left_guide_dn": rounded(gl, 4), "right_guide_dn": rounded(gr, 4),
        "weak_guide_dn": rounded(weak_guide, 4),
        "weak_guide_reaches_16_dn": bool(weak_guide >= GUIDE_REQUIRED),
        "guide_fraction_bands_corroborate_taps": bool(guides_corroborate),
    }
    report = {
        "statistics": statistics,
        "card_wavenumbers_per_um": {key: rounded(value, 7) for key, value in evidence.sigmas.items()},
        "mixed_receiver_reading": {
            "native_x": points["mixed_receiver"][0], "native_y": points["mixed_receiver"][1],
            "signed_label_dn": rounded(observed, 5),
            "label_phase_deg": rounded(np.degrees(np.angle(mixed["label"])), 3),
            "left_guide_dn": rounded(gl, 5), "right_guide_dn": rounded(gr, 5),
        },
        "tap_evidence": tap,
        "guide_fraction_bands": guide_bands,
        "legend": ("Return fraction comes only from same-original tap gray codes with the dark point removed. "
                   "The signed label is re-signed at this return's own fraction; a card drafted at another "
                   "fraction is not evidence for this receiver."),
        "eligibility": {"eligible": verdict in ("in-place-only", "swapped-only") and clears_label},
    }
    if verdict == "both-placements-possible":
        report["decision"] = {
            "usable": False,
            "reason": "At this return's own fraction the in-place and swapped signed-label intervals overlap, so the swap cannot be distinguished.",
        }
    elif verdict == "missing-evidence-no-placement-supported":
        report["decision"] = {
            "usable": False,
            "reason": "The signed label matches neither placement interval within half-code tolerance; collect more evidence.",
        }
    x, y = points["mixed_receiver"]
    return report, native_plane(scan, x=x, y=y)
