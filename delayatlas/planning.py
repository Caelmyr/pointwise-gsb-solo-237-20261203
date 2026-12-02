"""Compare feasible aperture and sampling policies using only the measured visits."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .scans import MIN_SWEEP, coordinate, native_plane, visits
from .spectra import local_spectrum, minimum_line, window_name
from .values import InputError, integer, rounded, value_range


@dataclass(frozen=True)
class Limits:
    target_low: float
    target_high: float
    frequency_ceiling: float
    peak_tolerance: float
    maximum_width: float
    maximum_count: int

    @classmethod
    def read(cls,options):
        low=value_range(options.get("target_low_per_um",.265),"First target wavenumber",.005,2)
        high=value_range(options.get("target_high_per_um",.345),"Second target wavenumber",low,2)
        if high<=low:
            raise InputError("Use two distinct spectral target wavenumbers.")
        ceiling=value_range(options.get("required_upper_wavenumber_per_um",.59),"Highest required wavenumber",high,4)
        max_error=value_range(options.get("maximum_line_error_per_um",.018),"Allowed line-location error",.001,(high-low)*.49)
        max_width=value_range(options.get("maximum_line_width_per_um",.075),"Largest observed width",.002,.5)
        maximum=integer(options.get("maximum_exposures",41),"Allowed source count",MIN_SWEEP,42)
        return cls(low,high,ceiling,max_error,max_width,maximum)


def retained_apertures(scan):
    extent=max(abs(scan.paths[0]),abs(scan.paths[-1]))
    if not np.isfinite(extent):
        raise InputError("A measured visit needs a finite physical OPD range.")
    bounds=[extent,extent*.75,extent*.5,extent*.3]
    available={}
    for bound in bounds:
        inside=np.abs(scan.paths)<=bound
        if MIN_SWEEP<=int(inside.sum()):
            subset=scan.shorten(bound)
            available.setdefault(len(subset.exposures),subset)
    return list(available.values())


def inspect_candidate(scan,x,y,window,limits,floor):
    data=scan.audit()
    reasons=[]
    if data["nyquist_per_um"]<limits.frequency_ceiling:
        reasons.append("nyquist below required detector band")
    if len(scan.exposures)>limits.maximum_count:
        reasons.append("more exposure originals than requested")
    actual=scan.observed(x,y)
    if not np.isfinite(actual).all():
        reasons.append("missing real OPD at the selected detector site")
        fitted=(None,None)
    else:
        result=local_spectrum(scan,x,y,{"window":window})
        fitted=tuple(result.observed_line(target,floor,limits.peak_tolerance)
                     for target in (limits.target_low,limits.target_high))
        if not all(fitted) or fitted[0]["index"]==fitted[1]["index"]:
            reasons.append("distinct target lines unsupported at the requested tolerance")
        elif any(line["half_prominence_width_per_um"]>limits.maximum_width for line in fitted):
            reasons.append("empirical line width above requested limit")
    matching_widths=[line["half_prominence_width_per_um"] for line in fitted if line]
    return {
        "scan":scan.id,"apodization":window,"exposures":len(scan.exposures),
        "first_opd_um":float(scan.paths[0]),"last_opd_um":float(scan.paths[-1]),
        "step_um":scan.step(),"span_um":data["span_um"],"nyquist_per_um":data["nyquist_per_um"],
        "low_line_per_um":fitted[0]["sigma_per_um"] if fitted[0] else None,
        "high_line_per_um":fitted[1]["sigma_per_um"] if fitted[1] else None,
        "largest_line_width_per_um":rounded(max(matching_widths),7) if matching_widths else None,
        "usable":not reasons,"reasons":reasons,
        "first_original":scan.exposures[0].frame.metadata.original_name,
        "last_original":scan.exposures[-1].frame.metadata.original_name,
    }


def aperture_budget(frames,options):
    left,right=visits(frames)
    limits=Limits.read(options)
    x,y=coordinate(left,options)
    preferred=window_name(options)
    other="rectangular" if preferred=="hann" else "hann"
    floor=minimum_line(options)
    tested=[]
    origins={}
    for acquisition in (left,right):
        for scan,window in product(retained_apertures(acquisition),(preferred,other)):
            test=inspect_candidate(scan,x,y,window,limits,floor)
            tested.append(test)
            origins[(test["scan"],test["exposures"])]=scan
    accepted=[test for test in tested if test["usable"]]
    if accepted:
        winner=min(accepted,key=lambda test:(test["exposures"],test["apodization"]!=preferred,
                                             test["largest_line_width_per_um"],test["step_um"],test["scan"]))
        selected=origins[(winner["scan"],winner["exposures"])]
        media=[item.native() for item in selected.exposures]
    else:
        winner=None
        selected=left
        media=[]
    return {"statistics":{"native_x":x,"native_y":y,"tested_measured_policies":len(tested),
                          "eligible_measured_policies":len(accepted),
                          "selected_scan":winner["scan"] if winner else None,
                          "selected_exposures":winner["exposures"] if winner else None,
                          "selected_window":winner["apodization"] if winner else None},
            "observed_candidates":tested,"selected_candidate":winner,"selected_originals":media,
            "eligibility":{"eligible":bool(winner)},
            "legend":"The comparison uses only already observed apertures and native delays. Frequency coverage and empirical separation must both pass."}, \
            native_plane(selected,x=x,y=y)
