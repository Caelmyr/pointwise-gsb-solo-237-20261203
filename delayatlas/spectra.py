"""Recover positive spectral magnitude and original-zero phase from stepped OPD."""

from dataclasses import dataclass
from math import degrees

import numpy as np
from scipy.signal import find_peaks, peak_widths

from .scans import Scan, aperture, coordinate, native_plane, visits
from .values import InputError, finite_list, member, rounded, sequence, value_range


LOCAL_FFT=4096


@dataclass(frozen=True)
class Spectrum:
    axis: np.ndarray
    coefficients: np.ndarray
    step: float
    aperture: float
    window: str

    @property
    def amplitude(self):
        return np.abs(self.coefficients)

    def peaks(self,floor,detection_spacing=.015):
        delta=self.axis[1]-self.axis[0]
        indices,_=find_peaks(self.amplitude,height=floor,prominence=max(.8,floor*.14),
                             distance=max(1,round(detection_spacing/delta)))
        widths=peak_widths(self.amplitude,indices,rel_height=.5)[0] if len(indices) else []
        return [{"index":int(pixel),"sigma_per_um":rounded(self.axis[pixel],7),
                 "magnitude_dn":rounded(self.amplitude[pixel],5),"half_prominence_width_per_um":rounded(width*delta,7),
                 "phase_deg":rounded(degrees(np.angle(self.coefficients[pixel])),4)}
                for pixel,width in zip(indices,widths,strict=True) if self.axis[pixel]>=self.aperture]

    def observed_line(self,target,floor,tolerance):
        available=[row for row in self.peaks(floor) if abs(row["sigma_per_um"]-target)<=tolerance]
        return min(available,key=lambda row:abs(row["sigma_per_um"]-target)) if available else None

    def dominant(self,floor):
        return max(self.peaks(floor),key=lambda row:row["magnitude_dn"],default=None)

    def profile(self,scale=1):
        indices=np.unique(np.r_[0,np.arange(1,len(self.axis),8),len(self.axis)-1])
        return {"axis":finite_list(self.axis[indices]/scale,7),
                "amplitude":finite_list(self.amplitude[indices],5),
                "axis_label":"Wavenumber (cycles / µm)","value_label":"Modulation (detector DN)"}


def window_name(options):
    return member(options.get("window","hann"),("hann","rectangular","common"),"Apodization")


def window_weights(count,window):
    return np.hanning(count) if window=="hann" else np.ones(count)


def resolve_weights(count,options):
    """Return the actual weight array and its label.

    Backward compatible: without a common window the existing Hann/rectangular behaviour is
    unchanged. Selecting ``window == "common"`` reuses the adopted folio window (or an explicit
    ``common_weights`` array); it is one nonnegative symmetric unit-sum weight per OPD and is
    reused unchanged for every site and every return.
    """
    explicit=options.get("common_weights")
    if explicit is None and options.get("window")=="common":
        from .apodization import ADOPTED_WEIGHTS
        explicit=ADOPTED_WEIGHTS
    if explicit is not None:
        values=sequence(explicit,"Common window weights",count,count)
        try:
            weights=np.asarray([float(value) for value in values],dtype=float)
        except (TypeError,ValueError) as exc:
            raise InputError("Every common window weight must be a real number.") from exc
        if not np.isfinite(weights).all() or np.any(weights<0):
            raise InputError("The common window must be finite and nonnegative at every OPD.")
        if not np.allclose(weights,weights[::-1],atol=1e-9):
            raise InputError("The common window must be symmetric about the actual zero OPD.")
        total=float(weights.sum())
        if total<=0 or abs(total-1)>1e-6:
            raise InputError("The common window weights must sum to one.")
        if abs(total-1)>1e-10:
            weights=weights/total
        return weights,"common"
    window=window_name(options)
    return window_weights(count,window),window


def transforms(values,paths,step,window,nfft,weights=None):
    count=len(paths)
    if weights is None:
        w=window_weights(count,window)
    else:
        w=weights
    broadcast=w.reshape((count,)+(1,)*(values.ndim-1))
    total=w.sum()
    centre=np.sum(values*broadcast,axis=0)/total
    padded=np.fft.rfft((values-centre)*broadcast,n=nfft,axis=0)
    axis=np.fft.rfftfreq(nfft,d=step)
    origin=np.exp(-2j*np.pi*axis*paths[0]).reshape((len(axis),)+(1,)*(values.ndim-1))
    calibrated=2*padded*origin/total
    calibrated[-1]*=.5
    return axis,calibrated


def local_spectrum(scan,x,y,settings):
    step=scan.step()
    measured=scan.observed(x,y)
    if not np.isfinite(measured).all():
        raise InputError("This detector position lost real OPD observations. Use Original interferogram to recover their names.")
    weights,label=resolve_weights(len(measured),settings)
    axis,coefficients=transforms(measured,scan.paths,step,label,LOCAL_FFT,weights=weights)
    return Spectrum(axis,coefficients,step,1/(len(measured)*step),label)


def minimum_line(options):
    return value_range(options.get("minimum_line_dn",8),"Peak prominence threshold in detector DN",1,100)


def positive_spectrum(frames,options):
    scan=aperture(Scan.assemble(frames),options)
    x,y=coordinate(scan,options)
    spectrum=local_spectrum(scan,x,y,options)
    floor=minimum_line(options)
    peaks=spectrum.peaks(floor)
    return {"statistics":{"native_x":x,"native_y":y,"used_exposures":len(scan.exposures),
                          "nyquist_per_um":rounded(.5/spectrum.step,7),
                          "inverse_aperture_per_um":rounded(spectrum.aperture,7),
                          "apodization":spectrum.window,"detected_lines":len(peaks)},
            "spectral_lines":peaks,"spectral_profile":spectrum.profile(),
            "used_originals":[item.native() for item in scan.exposures],
            "eligibility":{"eligible":bool(peaks)},
            "legend":"Positive OPD spectrum. Display spacing is finer than the independent optical aperture."},native_plane(scan,x=x,y=y)


def reference_calibration(frames,options):
    scan=Scan.assemble(frames)
    fit_xy=coordinate(scan,options,"fit_x","fit_y")
    check_xy=coordinate(scan,options,"check_x","check_y")
    if fit_xy==check_xy:
        raise InputError("Choose a distinct reference position for the independent line.")
    known=value_range(options.get("known_fit_per_um",.47),"Known fitting line",.005,.5/scan.step())
    actual_check=value_range(options.get("known_check_per_um",.375),"Known check line",.005,.5/scan.step())
    if abs(known-actual_check)<=1/(len(scan.exposures)*scan.step()):
        raise InputError("The two known lines should be separated by at least one independent spectral interval.")
    tolerance=value_range(options.get("verification_tolerance_per_um",.008),"Reference residual tolerance",.00001,.1)
    floor=minimum_line(options)
    fit=local_spectrum(scan,*fit_xy,options)
    seen=fit.observed_line(known,floor,known*.25)
    if not seen:
        raise InputError("A qualifying original fitting line is not present in the search neighbourhood.")
    ratio=seen["sigma_per_um"]/known
    witness=local_spectrum(scan,*check_xy,options)
    check=witness.observed_line(actual_check*ratio,floor,actual_check*.16)
    corrected=check["sigma_per_um"]/ratio if check else None
    residual=abs(corrected-actual_check) if check else None
    accepted=bool(check and residual<=tolerance)
    return {"statistics":{"actual_to_recorded_opd_scale":rounded(ratio,7),
                          "raw_fitting_line_per_um":seen["sigma_per_um"],
                          "corrected_check_per_um":rounded(corrected,7),
                          "check_abs_residual_per_um":rounded(residual,7),"check_passed":accepted},
            "reference_evidence":[{"purpose":"fit","source_xy":list(fit_xy),"known_per_um":known,**seen},
                                  {"purpose":"held-out check","source_xy":list(check_xy),
                                   "known_per_um":actual_check,"line":check}],
            "spectral_profile":witness.profile(ratio),"eligibility":{"eligible":accepted},
            "legend":"The second spatial reference was checked after estimating the OPD scale at the first location."},native_plane(scan,x=check_xy[0],y=check_xy[1])


def measured_interval(spectrum,peaks,low,high):
    in_band=[peak for peak in peaks if low<=peak["sigma_per_um"]<=high]
    widths=[peak["half_prominence_width_per_um"] for peak in in_band]
    separation=in_band[-1]["sigma_per_um"]-in_band[0]["sigma_per_um"] if len(in_band)>1 else None
    return {"line_count":len(in_band),"lines":in_band,"line_separation_per_um":rounded(separation,7),
            "mean_width_per_um":rounded(np.mean(widths),7) if widths else None,
            "inverse_aperture_per_um":rounded(spectrum.aperture,7)}


def range_resolution(frames,options):
    complete=Scan.assemble(frames)
    shorter=complete.shorten(value_range(options.get("short_half_span_um",4.5),"Short half-range in µm",.25,64))
    if len(shorter.exposures)==len(complete.exposures):
        raise InputError("Use a shorter range so at least one outer original is excluded.")
    x,y=coordinate(complete,options)
    low=value_range(options.get("band_lower_per_um",.21),"Low analysis band",.001,.5/complete.step(),inclusive=False)
    high=value_range(options.get("band_upper_per_um",.40),"High analysis band",low,.5/complete.step())
    full=local_spectrum(complete,x,y,options)
    short=local_spectrum(shorter,x,y,options)
    floor=minimum_line(options)
    full_lines=measured_interval(full,full.peaks(floor),low,high)
    short_lines=measured_interval(short,short.peaks(floor),low,high)
    trace=full.profile()
    trace["reference_amplitude"]=short.profile()["amplitude"]
    trace["reference_label"]="Short original aperture"
    return {"statistics":{"full_exposures":len(complete.exposures),"short_exposures":len(shorter.exposures),
                          "full_span_um":float(np.ptp(complete.paths)),"short_span_um":float(np.ptp(shorter.paths)),
                          "full_lines":full_lines["line_count"],"short_lines":short_lines["line_count"],
                          "nyquist_both_per_um":rounded(.5/full.step,7)},
            "aperture_comparison":{"full":full_lines,"short":short_lines},
            "spectral_profile":trace,"short_originals":[item.native() for item in shorter.exposures],
            "legend":"The retained OPD aperture changes. The sampled distance and its Nyquist boundary stay fixed."},native_plane(complete,x=x,y=y)


def fold_frequency(sigma,step):
    frequency=1/step
    return abs((sigma+.5*frequency)%frequency-.5*frequency)


def alias_witness(frames,options):
    fine,coarse=sorted(visits(frames),key=lambda scan:scan.step())
    if coarse.step()<=fine.step():
        raise InputError("Select visits having different photographed delay increments.")
    x,y=coordinate(fine,options)
    f=local_spectrum(fine,x,y,options)
    c=local_spectrum(coarse,x,y,options)
    floor=minimum_line(options)
    line=f.dominant(floor)
    if not line:
        raise InputError("No qualifying original spectral line anchors the fine sweep.")
    expected=fold_frequency(line["sigma_per_um"],c.step)
    actual=c.observed_line(expected,floor,max(c.aperture*.6,.005))
    outside=line["sigma_per_um"]>.5/c.step
    return {"statistics":{"fine_step_um":f.step,"coarse_step_um":c.step,
                          "fine_nyquist_per_um":rounded(.5/f.step,7),"coarse_nyquist_per_um":rounded(.5/c.step,7),
                          "fine_line_per_um":line["sigma_per_um"],"expected_fold_per_um":rounded(expected,7),
                          "coarse_line_per_um":actual["sigma_per_um"] if actual else None,
                          "fold_observed":bool(actual and outside)},
            "sweep_support":{"fine":fine.audit(),"coarse":coarse.audit()},
            "fine_line":line,"coarse_line":actual,"spectral_profile":f.profile(),
            "coarse_spectral_profile":c.profile(),"eligibility":{"eligible":bool(actual)},
            "legend":"An independent fine sweep anchors the above-Nyquist candidate for the coarse sweep."},native_plane(fine,x=x,y=y)


def shared_phase(scan,measurements,sigma,window):
    weights=window_weights(len(measurements),window)
    baseline=np.average(measurements,weights=weights)
    lock=np.exp(-2j*np.pi*sigma*scan.paths)
    return degrees(np.angle(np.sum((measurements-baseline)*weights*lock)))


def common_phase(scan,measurements,sigma,weights):
    """Card-convention phase using the independently read per-exposure background and adopted window."""
    from .apodization import background_series
    modulation=measurements-background_series(scan)
    lock=np.exp(-2j*np.pi*sigma*scan.paths)
    return degrees(np.angle(np.sum(weights*modulation*lock)))


def _card_spectrum_lines(scan,x,y,options,floor):
    """Card-convention spectrum (background-subtracted weighted sum) peaks at one site."""
    from .apodization import local_maxima, modulation_series, reporting_grid, weighted_spectrum
    weights,_=resolve_weights(len(scan.exposures),options)
    sigmas=reporting_grid()
    coefficients=weighted_spectrum(weights,modulation_series(scan,x,y),scan.paths,sigmas)
    amplitude=np.abs(coefficients)
    delta=sigmas[1]-sigmas[0]
    indices=[int(i) for i in local_maxima(amplitude) if amplitude[i]>=floor]
    widths=peak_widths(amplitude,indices,rel_height=.5)[0] if indices else []
    rows=[{"index":i,"sigma_per_um":rounded(sigmas[i],7),"magnitude_dn":rounded(amplitude[i],5),
           "half_prominence_width_per_um":rounded(width*delta,7),
           "phase_deg":rounded(degrees(np.angle(coefficients[i])),4)}
          for i,width in zip(indices,widths,strict=True)]
    return sigmas,rows


def _card_dominant(scan,x,y,options,floor):
    _,rows=_card_spectrum_lines(scan,x,y,options,floor)
    return max(rows,key=lambda row:row["magnitude_dn"],default=None)


def _card_observed(scan,x,y,options,target,floor,tolerance):
    _,rows=_card_spectrum_lines(scan,x,y,options,floor)
    near=[row for row in rows if abs(row["sigma_per_um"]-target)<=tolerance]
    return min(near,key=lambda row:abs(row["sigma_per_um"]-target)) if near else None


def phase_return(local,remote,first_phase,second_phase,variance,amplitude_ratio):
    difference=abs((second_phase-first_phase+180)%360-180)
    amplitude=abs(remote["magnitude_dn"]-local["magnitude_dn"])/local["magnitude_dn"]
    return {"absolute_phase_change_deg":rounded(difference,4),"relative_magnitude_change":rounded(amplitude,7),
            "matching_phase":difference<=variance,"matching_magnitude":amplitude<=amplitude_ratio,
            "shared_phase_frequency_per_um":local["sigma_per_um"],
            "matched":difference<=variance and amplitude<=amplitude_ratio}


def repeat_spectrum(frames,options):
    base,repeat=visits(frames)
    x,y=coordinate(base,options)
    tolerance=value_range(options.get("maximum_phase_change_deg",35),"Allowed phase change",1,180)
    amplitude=value_range(options.get("maximum_relative_magnitude_change",.12),"Allowed magnitude fraction",.01,1)
    first=base.observed(x,y)
    second=repeat.observed(x,y)
    missing=[int(np.count_nonzero(~np.isfinite(values))) for values in (first,second)]
    statistics={"base_scan":base.id,"repeat_scan":repeat.id,"base_unobserved":missing[0],"repeat_unobserved":missing[1]}
    if any(missing):
        report={"statistics":{**statistics,"matched":False},"eligibility":{"eligible":False},
                "legend":"At least one original visit has no observation at this native point. The return cannot be tested."}
    else:
        common_mode=options.get("window")=="common" or options.get("common_weights") is not None
        floor=minimum_line(options)
        if common_mode:
            # Full card convention: background-subtracted weighted sum for magnitude and phase.
            local=_card_dominant(base,x,y,options,floor)
            remote=_card_observed(repeat,x,y,options,local["sigma_per_um"],floor,
                                  max(1/(len(base.exposures)*base.step()),
                                      1/(len(repeat.exposures)*repeat.step()))*.65) if local else None
        else:
            a=local_spectrum(base,x,y,options)
            b=local_spectrum(repeat,x,y,options)
            local=a.dominant(floor)
            remote=b.observed_line(local["sigma_per_um"],floor,max(a.aperture,b.aperture)*.65) if local else None
        if remote:
            sigma=local["sigma_per_um"]
            if common_mode:
                weights,_=resolve_weights(len(base.exposures),options)
                first_phase=common_phase(base,first,sigma,weights)
                second_phase=common_phase(repeat,second,sigma,weights)
            else:
                first_phase=shared_phase(base,first,sigma,a.window)
                second_phase=shared_phase(repeat,second,sigma,b.window)
            comparison=phase_return(local,remote,first_phase,second_phase,tolerance,amplitude)
        else:
            comparison={"matched":False}
        report={"statistics":statistics|comparison,"base_line":local,"repeat_line":remote,
                "spectral_profile":local_spectrum(base,x,y,options).profile(),"eligibility":{"eligible":bool(remote)},
                "legend":"Phases are referenced to signed OPD zero. A magnitude agreement alone leaves path alignment unverified."}
        if common_mode:
            report["apodization"]="common"
    report["basis_originals"]={"base":base.observations(x,y),"repeat":repeat.observations(x,y)}
    return report,native_plane(base,x=x,y=y)
