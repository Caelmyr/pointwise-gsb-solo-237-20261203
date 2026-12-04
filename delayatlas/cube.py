"""Spatially resolved spectral maps on the original detector coordinates."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .scans import Scan, aperture, coordinate
from .spectra import resolve_weights, transforms, window_name
from .values import InputError, integer, rounded, value_range


CUBE_FFT=512
MAX_REGION_PIXELS=12000


@dataclass(frozen=True)
class Region:
    left: int
    right: int
    top: int
    bottom: int

    @classmethod
    def read(cls,shape,options):
        height,width=shape
        left=integer(options.get("left_px",12),"Left detector column",0,width-1)
        right=integer(options.get("right_px",min(84,width)),"Column after region",left+1,width)
        top=integer(options.get("top_px",22),"Top detector row",0,height-1)
        bottom=integer(options.get("bottom_px",min(52,height)),"Row after region",top+1,height)
        region=cls(left,right,top,bottom)
        if (right-left)*(bottom-top)>MAX_REGION_PIXELS:
            raise InputError("Select at most twelve thousand original detector sites per spatial reconstruction.")
        return region

    @property
    def slices(self):
        return np.s_[self.top:self.bottom,self.left:self.right]

    def global_plane(self,array,shape,value):
        result=np.full(shape,value,dtype=array.dtype)
        result[self.slices]=array
        return result

    def coordinates(self):
        return [self.left,self.top,self.right,self.bottom]


@dataclass(frozen=True)
class SpatialSpectrum:
    scan: Scan
    region: Region
    support: np.ndarray
    axis: np.ndarray
    amplitude: np.ndarray

    @classmethod
    def from_originals(cls,scan,region,options):
        step=scan.step()
        measured=np.stack([item.frame.rgb[region.slices].mean(axis=2) for item in scan.exposures])
        valid=scan.common_support()[region.slices]
        count=len(scan.exposures)
        if options.get("window")=="common" or options.get("common_weights") is not None:
            weights,label=resolve_weights(count,options)
            axis,coefficient=transforms(measured,scan.paths,step,label,CUBE_FFT,weights=weights)
        else:
            axis,coefficient=transforms(measured,scan.paths,step,window_name(options),CUBE_FFT)
        return cls(scan,region,valid,axis,np.abs(coefficient))

    def observed_band(self,lower,upper):
        channels=(self.axis>=lower)&(self.axis<=upper)
        if not channels.any():
            raise InputError("The selected interval contains no evaluated spectral samples. Choose a wider interval.")
        native=self.amplitude[channels]
        centre=np.argmax(native,axis=0)
        peak=np.take_along_axis(native,centre[None],axis=0)[0]
        location=self.axis[channels][centre]
        return np.where(self.support,peak,np.nan),np.where(self.support,location,np.nan)

    def restored(self,local,value):
        return self.region.global_plane(local,self.scan.shape,value)


def band_interval(options,nyquist,low_key,high_key,default):
    low=value_range(options.get(low_key,default[0]),"Lower wavenumber boundary",0,nyquist,inclusive=False)
    high=value_range(options.get(high_key,default[1]),"Upper wavenumber boundary",low,nyquist)
    if high<=low:
        raise InputError("Give the band an upper wavenumber above its lower boundary.")
    return low,high


def measure_cube(frames,options):
    scan=aperture(Scan.assemble(frames),options)
    return SpatialSpectrum.from_originals(scan,Region.read(scan.shape,options),options)


def represented_bands(cube,magnitude,peak,low,high,floor):
    in_roi=int(cube.support.size)
    usable=int(cube.support.sum())
    detected = cube.support & (magnitude >= floor)
    return {"scan_id":cube.scan.id,"detector_bounds_exclusive":cube.region.coordinates(),
            "minimum_sigma_per_um":low,"maximum_sigma_per_um":high,
            "supported_sites":usable,"unsupported_sites":in_roi-usable,
            "max_modulation_dn":rounded(np.nanmax(magnitude),5) if usable else None,
            "sites_above_modulation_floor":int(detected.sum()),
            "median_detected_peak_per_um":rounded(np.median(peak[detected]),7) if detected.any() else None,
            "actual_opd_span_um":rounded(np.ptp(cube.scan.paths),7)}


def spatial_bands(frames,options):
    cube=measure_cube(frames,options)
    low,high=band_interval(options,cube.axis[-1],"band_lower_per_um","band_upper_per_um",(.51,.61))
    amplitudes,peaks=cube.observed_band(low,high)
    native_shape=cube.scan.shape
    roi=np.zeros(native_shape,dtype=bool)
    roi[cube.region.slices]=True
    support=cube.restored(cube.support,False)
    selected_floor=value_range(options.get("minimum_modulation_dn",16),"Highlight modulation floor",1,100)
    return {"statistics":represented_bands(cube,amplitudes,peaks,low,high,selected_floor),
            "band_coordinates":{"left_inclusive":cube.region.left,"right_exclusive":cube.region.right,
                                "top_inclusive":cube.region.top,"bottom_exclusive":cube.region.bottom},
            "eligibility":{"eligible":bool(support.any())},
            "legend":"Each native detector location is transformed independently. Checked gaps identify locations lacking any required original."}, \
            {"main":cube.restored(amplitudes,np.nan),"support":support,
             "gaps":roi&~support,"sigma":cube.restored(peaks,np.nan),
             "selection":cube.restored(cube.support&(amplitudes>=selected_floor),False)}


def islands(mask,strength,region):
    labelled,count=label(mask)
    if not count:
        return []
    locations=np.argwhere(mask)
    identifiers=labelled[tuple(locations.T)]
    order=np.argsort(identifiers,kind="stable")
    boundaries=np.flatnonzero(np.diff(identifiers[order]))+1
    output=[]
    for rows in np.split(locations[order],boundaries):
        y,x=rows.mean(axis=0)
        top,left=rows.min(axis=0)
        bottom,right=rows.max(axis=0)+1
        output.append({"pixels":len(rows),"sample_x":rounded(x+region.left,3),
                       "sample_y":rounded(y+region.top,3),
                       "detector_bounds":[int(left+region.left),int(top+region.top),
                                          int(right+region.left),int(bottom+region.top)],
                       "median_dn":rounded(np.median(strength[tuple(rows.T)]),5)})
    return sorted(output,key=lambda row:(-row["pixels"],row["sample_y"],row["sample_x"]))[:24]


def spatial_origin(frames,options):
    cube=measure_cube(frames,options)
    first=band_interval(options,cube.axis[-1],"first_lower_per_um","first_upper_per_um",(.51,.61))
    second=band_interval(options,cube.axis[-1],"second_lower_per_um","second_upper_per_um",(.20,.28))
    if max(first[0],second[0])<=min(first[1],second[1]):
        raise InputError("The two attribution bands must not overlap.")
    a,_=cube.observed_band(*first)
    b,_=cube.observed_band(*second)
    floor=value_range(options.get("minimum_modulation_dn",18),"Minimum observed carrier level",1,100)
    dominance=value_range(options.get("minimum_dominance",1.45),"Winner to competitor ratio",1.01,8)
    winner_a=cube.support&(a>=floor)&(a>=b*dominance)
    winner_b=cube.support&(b>=floor)&(b>=a*dominance)
    usable=cube.support & ((a+b)>1e-10)
    balance=np.divide(a-b,a+b,out=np.full(a.shape,np.nan),where=usable)
    x,y=coordinate(cube.scan,options)
    if not cube.region.left<=x<cube.region.right or not cube.region.top<=y<cube.region.bottom:
        raise InputError("Choose the attribution point inside the native detector bounds.")
    row,col=y-cube.region.top,x-cube.region.left
    accepted=bool(winner_a[row,col] or winner_b[row,col])
    origin="first band" if winner_a[row,col] else "second band" if winner_b[row,col] else "unattributed"
    return {"statistics":{"native_x":x,"native_y":y,"origin":origin,"first_dn":rounded(a[row,col],5),
                          "second_dn":rounded(b[row,col],5),"first_attributed_pixels":int(winner_a.sum()),
                          "second_attributed_pixels":int(winner_b.sum()),
                          "unattributed_supported_pixels":int((cube.support&~(winner_a|winner_b)).sum())},
            "first_band":{"interval":first,"connected_sample_zones":islands(winner_a,a,cube.region)},
            "second_band":{"interval":second,"connected_sample_zones":islands(winner_b,b,cube.region)},
            "eligibility":{"eligible":accepted},
            "legend":"Competing carrier bands are attributed in native coordinates. Weak, close, or unsupported positions remain unattributed."}, \
            {"main":cube.restored(balance,np.nan),"support":cube.restored(cube.support,False),
             "warm":cube.restored(winner_a,False),"cold":cube.restored(winner_b,False),
             "first_band":cube.restored(a,np.nan),"second_band":cube.restored(b,np.nan)}
