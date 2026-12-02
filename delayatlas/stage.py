"""Read signed optical path and common detector registration from native RGB originals."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from .values import InputError


FRACTION_UM=.125
FIELDS=(10,2,5)
CELL_COUNT=sum(FIELDS)+2
ENDPOINT=(75,245,221)
LOW=(30,50,88)
HIGH=(242,123,31)
FIDUCIALS=((237,55,74),(50,205,118),(67,138,249),(239,203,61))
PASS_NAMES={0:"science",1:"independent reference",2:"independent repeat",3:"support exercise"}


@dataclass(frozen=True)
class Stage:
    ticks: int
    pass_id: int
    scan_id: int
    points: tuple
    cells: tuple

    @property
    def opd_um(self):
        return self.ticks*FRACTION_UM

    def public(self):
        return {"scan_id":self.scan_id,"delay_ticks":self.ticks,"recorded_opd_um":self.opd_um,
                "acquisition_role":PASS_NAMES[self.pass_id], "parity_verified":True}


def encode(ticks,pass_id,scan_id):
    states=[]
    for value,width in zip((ticks & 1023,pass_id,scan_id),FIELDS,strict=True):
        states.extend(value>>index&1 for index in range(width))
    return states+[sum(states[::2])%2,sum(states[1::2])%2]


def nearest_colour(frame,colour):
    loss=np.max(abs(frame.rgb.astype(np.int16)-np.asarray(colour)),axis=2)
    return np.argwhere(frame.valid & (loss<=25))


def read_marker(points,name):
    if not (8<=len(points)<=220) or np.ptp(points,axis=0).max()>14:
        raise InputError(f"The original must show one supported {name} on the native detector.")
    y,x=points.mean(axis=0)
    return float(x),float(y)


def two_endpoints(frame):
    recorded=nearest_colour(frame,ENDPOINT)
    if not 15<=len(recorded)<=450:
        raise InputError("The two cyan delay-card endpoints are not independently readable.")
    between=(recorded[:,1].max()+recorded[:,1].min())/2
    return read_marker(recorded[recorded[:,1]<between],"left delay stop"),read_marker(recorded[recorded[:,1]>between],"right delay stop")


def read_clock(frame):
    left,right=two_endpoints(frame)
    step=hypot(right[0]-left[0],right[1]-left[1])/(CELL_COUNT+1)
    if step<4:
        raise InputError("The filmed stage marks are not separately resolved at this detector pitch.")
    states=[]
    evidence=[]
    for number in range(1,CELL_COUNT+1):
        share=number/(CELL_COUNT+1)
        x,y=(round(a+(b-a)*share) for a,b in zip(left,right,strict=True))
        if not (1<=x<frame.shape[1]-1 and 1<=y<frame.shape[0]-1):
            raise InputError("The delay mark falls outside its recorded original.")
        spot=np.s_[y-1:y+2,x-1:x+2]
        if not frame.valid[spot].all():
            raise InputError(f"Delay cell {number} has a real detector support gap.")
        code=np.median(frame.rgb[spot],axis=(0,1))
        a,b=np.linalg.norm(np.array([LOW,HIGH])-code,axis=1)
        if min(a,b)>50 or abs(a-b)<57:
            raise InputError(f"Delay cell {number} has ambiguous raw code values.")
        mark=int(b<a)
        states.append(mark)
        evidence.append({"cell":number,"source_x":x,"source_y":y,"bit":mark,
                         "native_red":int(code[0]),"native_green":int(code[1]),"native_blue":int(code[2])})
    values=[]
    offset=0
    for width in FIELDS:
        values.append(sum(bit<<ix for ix,bit in enumerate(states[offset:offset+width])))
        offset+=width
    if encode(*values)!=states or values[2]<1:
        raise InputError("The filmed visit code or detector parity does not agree.")
    signed=values[0]-1024 if values[0]>=512 else values[0]
    return (signed,values[1],values[2]),tuple(evidence)


def read_stage(frame):
    values,cells=read_clock(frame)
    points=tuple(read_marker(nearest_colour(frame,tint),label) for tint,label in
                 zip(FIDUCIALS,("upper red locator","upper green locator","lower blue locator","lower amber locator"),strict=True))
    a,b,c,d=points
    if min(b[0]-a[0],d[0]-c[0],c[1]-a[1],d[1]-b[1])<8:
        raise InputError("The four actual detector registration points do not form the expected native grid.")
    return Stage(*values,points,cells)


def stage_card(frame,options):
    original=read_stage(frame)
    located=np.zeros(frame.shape,dtype=bool)
    for row in original.cells:
        x,y=row['source_x'],row['source_y']
        located[y-1:y+2,x-1:x+2]=True
    marks=[{"source_x":x,"source_y":y,"locator":label} for (x,y), label in
           zip(original.points,("red","green","blue","amber"),strict=True)]
    return {"statistics":original.public(),"native_delay_code":list(original.cells),"detector_locators":marks,
            "legend":"Signed optical path difference is decoded from the filmed instrument card, in micrometres. It is not assumed from frame order."}, \
            {"main":frame.rgb.mean(axis=2)/255,"support":frame.valid,"selection":located}
