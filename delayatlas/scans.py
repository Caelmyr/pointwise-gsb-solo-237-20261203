"""Build reproducible sampling support from independently decoded OPD originals."""

from collections import defaultdict
from dataclasses import dataclass
from math import gcd

import numpy as np

from .stage import FRACTION_UM, read_stage
from .values import InputError, integer, rounded, value_range


MIN_SWEEP=9
MAX_SWEEP=42
MAX_LOCATOR_DRIFT=.65


@dataclass(frozen=True)
class Exposure:
    frame: object
    stage: object

    def native(self):
        return {
            **self.stage.public(),
            "source_name":self.frame.metadata.original_name,
            "source_sha256":self.frame.metadata.original_sha256,
            "mask_sha256":self.frame.metadata.support_sha256,
            "synthetic":self.frame.metadata.synthetic,
        }


@dataclass(frozen=True)
class Scan:
    exposures: tuple

    @classmethod
    def assemble(cls,frames):
        if not MIN_SWEEP<=len(frames)<=MAX_SWEEP:
            raise InputError(f"Choose one visit with {MIN_SWEEP} to {MAX_SWEEP} native interferograms.")
        images=sorted((Exposure(frame,read_stage(frame)) for frame in frames),key=lambda item:item.stage.ticks)
        first=images[0]
        ticks=[]
        for item in images:
            if (item.stage.scan_id,item.stage.pass_id)!=(first.stage.scan_id,first.stage.pass_id):
                raise InputError("One sweep must come from the same original visit and acquisition role.")
            check_grid(first,item)
            ticks.append(item.stage.ticks)
        if len(set(ticks))!=len(ticks):
            raise InputError("Two originals claim the same signed delay in this sweep. Resolve the duplicate before reconstruction.")
        return cls(tuple(images))

    @property
    def ticks(self):
        return np.array([item.stage.ticks for item in self.exposures])

    @property
    def paths(self):
        return self.ticks*FRACTION_UM

    @property
    def shape(self):
        return self.exposures[0].frame.shape

    @property
    def id(self):
        return self.exposures[0].stage.scan_id

    @property
    def role(self):
        return self.exposures[0].stage.public()["acquisition_role"]

    def audit(self):
        steps=np.diff(self.ticks)
        uniform=bool(np.all(steps==steps[0]))
        pitch=int(steps[0]) if uniform else gcd(*(int(step) for step in steps))
        expected=range(int(self.ticks[0]),int(self.ticks[-1])+1,pitch)
        actual=set(int(value) for value in self.ticks)
        missing=[tick*FRACTION_UM for tick in expected if tick not in actual]
        return {"scan_id":self.id,"acquisition_role":self.role,"original_exposures":len(self.exposures),
                "opd_first_um":float(self.paths[0]),"opd_last_um":float(self.paths[-1]),
                "span_um":float(np.ptp(self.paths)),"minimum_step_um":float(steps.min()*FRACTION_UM),
                "maximum_step_um":float(steps.max()*FRACTION_UM),"uniform":uniform,
                "unobserved_lattice_delays_um":missing,
                "nyquist_per_um":rounded(.5/(pitch*FRACTION_UM),7) if uniform else None,
                "inverse_aperture_per_um":rounded(1/(len(self.exposures)*pitch*FRACTION_UM),7) if uniform else None}

    def step(self):
        audit=self.audit()
        if not audit["uniform"]:
            raise InputError("This sweep has uneven or missing delay steps. The ordinary transform needs a contiguous uniform sweep.")
        return audit["minimum_step_um"]

    def shorten(self,bound):
        return self.clip(-bound,bound)

    def clip(self,lower,upper):
        kept=tuple(item for item in self.exposures if lower<=item.stage.opd_um<=upper)
        if len(kept)<MIN_SWEEP:
            raise InputError(f"The selected optical aperture retains fewer than {MIN_SWEEP} actual exposures.")
        return Scan(kept)

    def observed(self,x,y):
        return np.array([native_value(item.frame,y,x) for item in self.exposures],dtype=float)

    def common_support(self):
        return np.logical_and.reduce([item.frame.valid for item in self.exposures])

    def observations(self,x,y):
        return [{"recorded_opd_um":item.stage.opd_um,"source_name":item.frame.metadata.original_name,
                 "source_sha256":item.frame.metadata.original_sha256,
                 "detector_dn":rounded(native_value(item.frame,y,x),3),
                 "supported":bool(item.frame.valid[y,x])} for item in self.exposures]


def native_value(frame,y,x):
    return float(frame.rgb[y,x].mean()) if frame.valid[y,x] else float("nan")


def check_grid(first,second):
    if first.frame.shape!=second.frame.shape:
        raise InputError("The two original exposures have different native detector dimensions.")
    relative=np.asarray(first.stage.points)-np.asarray(second.stage.points)
    if float(np.linalg.norm(relative,axis=1).max())>MAX_LOCATOR_DRIFT:
        raise InputError("The four original fiducials disagree. Compare the same native grid before reconstruction.")


def visits(frames):
    groups=defaultdict(list)
    for frame in frames:
        groups[read_stage(frame).scan_id].append(frame)
    if len(groups)!=2:
        raise InputError("Choose two distinct optical visits read from the original stage cards.")
    left,right=[Scan.assemble(items) for items in groups.values()]
    check_grid(left.exposures[0],right.exposures[0])
    return left,right


def public_index(store,workspace):
    matches=defaultdict(list)
    excluded=[]
    for handle in store.list_captures(workspace):
        try:
            stage=read_stage(store.load_frame(handle))
        except InputError as exc:
            excluded.append({"capture":handle.id,"reason":str(exc)})
        else:
            matches[stage.scan_id].append((stage,handle))
    groups=[]
    for key,items in sorted(matches.items()):
        ordered=sorted(items,key=lambda pair:pair[0].ticks)
        first,handle=ordered[0]
        groups.append({"id":key,"name":handle.measurement.name.split(" · ")[0],
                       "role":first.public()["acquisition_role"],
                       "count":len(ordered),"minimum_opd_um":first.opd_um,"maximum_opd_um":ordered[-1][0].opd_um,
                       "members":[entry.id for _,entry in ordered]})
    return {"scans":groups,"excluded":excluded}


def coordinate(scan,options,px="x",py="y"):
    height,width=scan.shape
    return integer(options.get(px,30),px+" detector coordinate",0,width-1),integer(options.get(py,43),py+" detector coordinate",0,height-1)


def aperture(scan,options):
    paths=scan.paths
    low=value_range(options.get("first_opd_um",paths[0]),"First recorded OPD",float(paths[0]),float(paths[-1]))
    high=value_range(options.get("last_opd_um",paths[-1]),"Last recorded OPD",low,float(paths[-1]))
    return scan.clip(low,high)


def native_plane(scan,*,x=None,y=None):
    check=scan.common_support()
    centre=min(scan.exposures,key=lambda item:abs(item.stage.ticks)).frame
    arrays={"main":centre.rgb.mean(axis=2)/255,"support":check,"gaps":~check}
    if x is not None:
        spot=np.zeros(scan.shape,dtype=bool)
        spot[max(0,y-1):y+2,max(0,x-1):x+2]=True
        arrays["selection"]=spot
    return arrays


def scan_audit(frames,options):
    scan=Scan.assemble(frames)
    common=scan.common_support()
    audit=scan.audit()
    return {"statistics":{**audit,"common_detector_pixels":int(common.sum()),
                           "lost_detector_pixels":int(common.size-common.sum())},
            "originals":[item.native() for item in scan.exposures],
            "eligibility":{"eligible":audit["uniform"]},
            "legend":"The lattice, visit, and support come from original photographs and their masks."},native_plane(scan)


def original_trace(frames,options):
    scan=Scan.assemble(frames)
    x,y=coordinate(scan,options)
    sample=scan.observations(x,y)
    original_count=sum(row["supported"] for row in sample)
    return {"statistics":{"native_x":x,"native_y":y,"supported_exposures":original_count,
                          "unsupported_exposures":len(sample)-original_count},
            "interferogram":sample,"eligibility":{"eligible":original_count==len(sample)},
            "legend":"Each row is one unchanged detector observation. A missing sample is left empty."},native_plane(scan,x=x,y=y)
