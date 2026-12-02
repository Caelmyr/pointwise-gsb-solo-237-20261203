"""Workbench operation metadata, dispatch and numerical reproduction."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from . import colour, colour_change, cover, contours, cube, lineaments, native_check, optical_quality, planning, quality, receiver_watch, reflectance, registration, render, scale, scans, spectra, stage, texture, transects
from .store import hash_data, json_text
from .values import InputError, mapping, record_id, sequence


@dataclass(frozen=True)
class Operation:
    title: str
    group: str
    minimum: int
    maximum: int
    drawing: str
    handler: object
    defaults: dict
    layer: str | None
    unit: str
    scan_groups: int = 0

    def public(self):
        return {
            "title": self.title, "group": self.group, "minimum": self.minimum,
            "maximum": self.maximum, "drawing": self.drawing, "defaults": self.defaults,
            "layer": self.layer, "unit": self.unit, "scan_groups": self.scan_groups,
        }

    def capture_ids(self, records):
        sources = sequence(records, "Selected captures", self.minimum, self.maximum)
        ids = [record_id(value, "capture") for value in sources]
        if len(set(ids)) != len(ids):
            raise InputError("Choose different captures for this comparison.")
        return ids


COORDINATE = {"x":30,"y":43}
SPECTRAL = {"window":"hann","minimum_line_dn":8}
AREA = {"left_px":12,"right_px":84,"top_px":22,"bottom_px":52,"window":"hann"}
BAND = {"band_lower_per_um":.51,"band_upper_per_um":.61}


TOOLS = OrderedDict([
    ("stage-card", Operation("Read optical path from the original stage card", "Optical acquisition",1,1,"none",
                             stage.stage_card,{},"selection","µm OPD")),
    ("scan-audit", Operation("Audit captured OPD sweep and detector support", "Optical acquisition",9,42,"none",
                             scans.scan_audit,{},"gaps","µm OPD",1)),
    ("original-trace", Operation("Inspect the native interferogram at one detector site", "Optical acquisition",9,42,"point",
                                 scans.original_trace,COORDINATE,"selection","detector DN",1)),
    ("positive-spectrum", Operation("Reconstruct the positive spectrum at one site", "Spatial spectrum",9,42,"point",
                                    spectra.positive_spectrum,COORDINATE|SPECTRAL,"selection","cycles / µm",1)),
    ("band-map", Operation("Map one spectral band across the native detector", "Spatial spectrum",9,42,"none",
                           cube.spatial_bands,AREA|BAND|{"minimum_modulation_dn":16},"selection","detector DN",1)),
    ("spatial-origin", Operation("Attribute two bands to original sample zones", "Spatial spectrum",9,42,"point",
                                 cube.spatial_origin,AREA|COORDINATE|{"first_lower_per_um":.51,"first_upper_per_um":.61,
                                 "second_lower_per_um":.20,"second_upper_per_um":.28,"minimum_modulation_dn":18,
                                 "minimum_dominance":1.45}, "warm","normalized band contrast",1)),
    ("receiver-card", Operation("Issue mixed receiver redo card with swap and guide margins", "Spatial spectrum",9,42,"point",
                                receiver_watch.receiver_card,
                                {"window":"hann","receiver_fraction_left":11/14,
                                 "label_per_um":.24,"left_guide_per_um":.37,"right_guide_per_um":.52},
                                "selection","detector DN",1)),
    ("receiver-return", Operation("Re-read mixed receiver return and re-sign the swap", "Spatial spectrum",9,42,"point",
                                  receiver_watch.receiver_return,
                                  {"window":"hann","label_per_um":.24,"left_guide_per_um":.37,"right_guide_per_um":.52},
                                  "selection","detector DN",1)),
    ("reference-calibration", Operation("Fit OPD scale and verify an independent reference line", "Spectral qualification",9,42,"none",
                                        spectra.reference_calibration,SPECTRAL|{"fit_x":22,"fit_y":27,"check_x":68,"check_y":27,
                                        "known_fit_per_um":.47,"known_check_per_um":.375,"verification_tolerance_per_um":.008},
                                        "selection","cycles / µm",1)),
    ("range-resolution", Operation("Compare resolution of full and shortened original sweeps", "Spectral qualification",9,42,"point",
                                   spectra.range_resolution,SPECTRAL|{"x":48,"y":43,"short_half_span_um":4.5,
                                   "band_lower_per_um":.21,"band_upper_per_um":.4},"selection","cycles / µm",1)),
    ("alias-witness", Operation("Witness aliasing with an independent finer sweep", "Spectral qualification",18,84,"point",
                                spectra.alias_witness,COORDINATE|SPECTRAL,"selection","cycles / µm",2)),
    ("repeat-spectrum", Operation("Verify phase and modulation on an independent return", "Spectral qualification",18,84,"point",
                                  spectra.repeat_spectrum,COORDINATE|SPECTRAL|{"maximum_phase_change_deg":35,
                                  "maximum_relative_magnitude_change":.12},"selection","degrees",2)),
    ("aperture-budget", Operation("Compare measured aperture policies within an exposure budget", "Spectral qualification",18,84,"point",
                                   planning.aperture_budget,SPECTRAL|{"x":48,"y":43,"target_low_per_um":.265,
                                   "target_high_per_um":.345,"required_upper_wavenumber_per_um":.59,
                                   "maximum_line_error_per_um":.018,"maximum_line_width_per_um":.075,"maximum_exposures":41},
                                   "selection","cycles / µm",2)),
    ("transect", Operation("Original transmission profile", "Inspection scan", 1, 1, "line", transects.transect,
                          {"spacing_mm": .012, "half_width_mm": .024, "blue_trace_threshold": .02, "min_change": .019}, "edge", "relative cue")),
    ("boundary-compare", Operation("Compare recorded transmission profiles", "Inspection scan", 2, 2, "line", transects.boundary_difference,
                               {"second_shift_x":0,"second_shift_y":0,"blue_trace_threshold":.02,"half_width_mm":.024}, None, "relative cue")),
    ("support", Operation("Original acquisition coverage gaps", "Inspection scan", 1, 1, "polygon", cover.survey_gap,
                         {"reliable_margin_mm":.12}, "gaps", "mm")),
    ("patch", Operation("Colour patch readings", "Photometry", 1, 1, "polygon", colour.patch_colour,
                       {"maximum_chroma":10.5}, "unusual", "L*")),
    ("neutral", Operation("Neutral-panel balance", "Photometry", 1, 1, "polygon", colour.neutral_balance,
                         {"gain_limit":1.55}, "clipping", "L*")),
    ("exposure", Operation("Broad exposure consistency", "Photometry", 1, 1, "polygon", colour.exposure_falloff,
                          {"radius":12,"limit":.18}, "shade", "relative luma")),
    ("tone", Operation("Image tone clipping", "Photometry", 1, 1, "none", render.histogram_review,
                      {"palette":"relief","low":.06,"high":.55}, None, "linear luma")),
    ("glint", Operation("Specular glint", "Photometry", 1, 1, "polygon", reflectance.glint_map,
                       {"light_limit":.65,"departure":.17,"minimum_pixels":6}, "glint", "linear luma")),
    ("shadow", Operation("Shadow interpretation", "Photometry", 1, 1, "polygon", reflectance.shadows,
                        {"reference_radius":12,"shadow_ratio":.67,"blue_change":.19}, "shade", "relative luma")),
    ("hue", Operation("Local hue departure", "Photometry", 1, 1, "polygon", reflectance.glare_gradient,
                     {"radius":4.2,"minimum":.15}, "unusual", "degrees")),
    ("registration", Operation("Repeat scan registration", "Repeat examination", 2, 2, "none", registration.registration_report,
                               {"model":"translation","shift_x":0,"shift_y":0}, None, "linear luma")),
    ("light-compare", Operation("Paired image luminance", "Repeat examination", 2, 2, "polygon", registration.paired_light,
                               {"model":"translation","shift_x":0,"shift_y":0,"delta_light":.12}, "selection", "linear luma difference")),
    ("overlay", Operation("Optical layer overlay", "Repeat examination", 2, 2, "none", registration.overlay_payload,
                         {"shift_x":0,"shift_y":0,"weight":.5}, None, "linear luma")),
    ("lab-pair", Operation("Matched photo colour change", "Repeat examination", 2, 2, "polygon", colour_change.matched_lab,
                          {"model":"translation","shift_x":0,"shift_y":0,"minimum_delta":8}, "unusual", "ΔE Lab")),
    ("texture", Operation("Surface microtexture", "Surface detail", 1, 1, "polygon", texture.surface_roughness,
                         {"radius":2.4,"rough_limit":.04}, "ripple", "local luma departure")),
    ("direction", Operation("Surface line texture direction", "Surface detail", 1, 1, "polygon", texture.surface_direction,
                           {"confidence":.61,"radius":4.5}, "ripple", "degrees")),
    ("spectrum", Operation("Surface line texture spacing spectrum", "Surface detail", 1, 1, "polygon", texture.ripple_spectrum,
                          {"minimum_cycle_pixels":4,"maximum_cycle_pixels":50}, "selection", "linear luma")),
    ("edge-density", Operation("Image edge density", "Surface detail", 1, 1, "polygon", texture.edge_density,
                              {"radius":2.5,"threshold":.07}, "edge", "local luma gradient")),
    ("scale", Operation("Measured board-scale cross-check", "Scale", 1, 1, "none", scale.scale_crosscheck,
                       {"min_coverage":.88,"relative_tolerance":.055}, "path", "linear luma")),
    ("known-area", Operation("Known-area calibration check", "Scale", 1, 1, "polygon", scale.polygon_scale,
                            {"reference_area_mm2":.55,"minimum_coverage":.75}, "selection", "linear luma")),
    ("distance", Operation("Measured plate distance", "Scale", 1, 1, "line", scale.distance_read,
                          {"spacing_mm":.012}, None, "linear luma")),
    ("edges", Operation("Connected image edges", "Surface detail", 1, 1, "polygon", lineaments.measured_edge_network,
                        {"strong_edge":.082,"near_edge":.026,"smoothing":1.2}, "edge", "luma gradient")),
    ("landmarks", Operation("Plate landmark density", "Surface detail", 1, 1, "polygon", lineaments.survey_distinctness,
                            {"footprint_px":9,"strong":.05}, "selection", "gradient interaction")),
    ("flatness", Operation("Flat target consistency", "Photometry", 1, 1, "polygon", quality.flatness_grid,
                          {"cell_px":24,"maximum_deviation":.09}, "uncertain", "linear luma")),
    ("focus", Operation("Optical focus field", "Photometry", 1, 1, "polygon", quality.focus_grid,
                       {"cell_px":32,"minimum_structure":.025}, "uncertain", "relative support")),
    ("edge-resolution", Operation("Optical edge resolution", "Photometry", 1, 1, "pair", optical_quality.inspect_edge,
                                  {"half_width_px":6.5,"minimum_contrast":.10}, "selection", "linear luma")),
    ("symmetry", Operation("Opposite-side contrast", "Photometry", 1, 1, "polygon", quality.symmetry_check,
                           {"delta_light":.065}, "uncertain", "linear luma")),
    ("contours", Operation("Luminance contour paths", "Surface detail", 1, 1, "polygon", contours.draw_contours,
                           {"smoothing":.85}, "path", "linear luma")),
    ("transport", Operation("Portable photo fidelity", "Photometry", 1, 1, "none", native_check.transport,
                           {"delta_limit":.05}, "unusual", "Lab distance")),
    ("colour-variation", Operation("Local colour variability", "Photometry", 1, 1, "polygon", native_check.contextual_colour_spread,
                                  {"averaging":3.5,"limit":5}, "unusual", "Lab chroma")),
])


def known_operation(name):
    if not isinstance(name, str) or name not in TOOLS:
        raise InputError("Choose an available measurement operation.")
    return TOOLS[name]


def compute(store, workspace_id, operation, capture_ids, parameters):
    tool = known_operation(operation)
    frame_ids = tool.capture_ids(capture_ids)
    handles = [store.find_capture(key, workspace_id) for key in frame_ids]
    frames = [store.load_frame(handle) for handle in handles]
    options = dict(tool.defaults)
    options.update(mapping(parameters, "Measurement parameters"))
    if tool.maximum > 2:
        report, arrays = tool.handler(frames, options)
    else:
        report, arrays = tool.handler(*frames, options)
    if np.asarray(arrays["main"]).shape != frames[0].shape:
        raise RuntimeError("An operation returned a plane outside its reference coordinate grid.")
    report.setdefault("title", tool.title)
    eligibility = report.get("eligibility")
    if eligibility and not eligibility["eligible"]:
        report["decision"] = {"usable": False, "reason": "The saved optical evidence does not meet this operation’s measurement requirements."}
    report["unit"] = tool.unit
    report["default_layer"] = tool.layer
    source = [
        {"id": handle.id, "name": handle.measurement.name, "capture_time": handle.measurement.captured_at}
        for handle in handles
    ]
    report["captures"] = source
    return handles, options, report, arrays


def compare_planes(expected, current):
    features = []
    for name in sorted(set(expected) | set(current)):
        a = expected.get(name)
        b = current.get(name)
        if a is None or b is None or a.shape != b.shape or a.dtype != b.dtype:
            features.append({"plane": name, "match": False, "reason": "Plane dimensions, data type or name changed."})
        elif np.array_equal(a, b, equal_nan=True):
            features.append({"plane": name, "match": True, "size": list(a.shape)})
        else:
            finite = np.isfinite(a) & np.isfinite(b)
            unequal_support = np.count_nonzero(np.isfinite(a) != np.isfinite(b))
            deviation = np.abs(a[finite].astype(float) - b[finite].astype(float))
            features.append(
                {
                    "plane": name, "match": False, "max_abs_change": float(deviation.max()) if len(deviation) else None,
                    "different_support": int(unequal_support), "size": list(a.shape),
                }
            )
    return features


def reproduce(store, result):
    store.verify_result_sources(result)
    expected = store.load_result_arrays(result)
    _, _, report, arrays = compute(store, result.workspace_id, result.operation, result.captures, result.params)
    normalized = {
        key: np.asarray(value, dtype=expected[key].dtype) if key in expected else value for key, value in arrays.items()
    }
    files = compare_planes(expected, normalized)
    same_report = json_text(report) == json_text(result.report)
    return {
        "match": same_report and all(plane["match"] for plane in files),
        "report_match": same_report,
        "current_report_hash": hash_data(json_text(report).encode()),
        "stored_report_hash": hash_data(json_text(result.report).encode()),
        "compared_planes": files,
    }
