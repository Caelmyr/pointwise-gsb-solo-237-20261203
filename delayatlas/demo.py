"""Deterministic labelled teaching interferogram inputs and independent support masks."""

from datetime import datetime, timedelta, timezone
from io import BytesIO

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .frame import from_upload
from .stage import CELL_COUNT, ENDPOINT, FIDUCIALS, FRACTION_UM, HIGH, LOW, encode


TRAINING_SOURCE='delayatlas-teaching-cube-v2'
TRAINING_LABEL='DelayAtlas · Synthetic optical detector'
SHAPE=(62,96)
LOCATORS=((5,17),(90,17),(5,51),(90,51))
TRIALS=(('Split filters',1,41,.75,0,'normal'),('Coarse sampling',2,25,1.25,0,'normal'),
        ('Reference scale witness',3,41,.75,1,'drift'),('Swapped sample sectors',4,41,.75,2,'swap'),
        ('Covered acquisition',5,41,.75,3,'covered'),('Shifted path repeat',6,41,.75,2,'phase'))


def encode_png(image):
    buffer=BytesIO()
    image.save(buffer,format='PNG')
    return buffer.getvalue()


def put_box(paint,x,y,size,ink):
    paint.rectangle((x-size,y-size,x+size,y+size),fill=ink)


def draw_tags(paint,ticks,role,scan):
    x0,x1=6,89
    for edge in (x0,x1):
        put_box(paint,edge,6,2,ENDPOINT)
    for index,bit in enumerate(encode(ticks,role,scan),1):
        x=round(x0+index*(x1-x0)/(CELL_COUNT+1))
        put_box(paint,x,6,1,HIGH if bit else LOW)
    for (x,y),colour in zip(LOCATORS,FIDUCIALS,strict=True):
        put_box(paint,x,y,2,colour)


def original_detector(opd,mode,scan,variant):
    path=opd*.92 if variant=='drift' else opd
    signals=np.full(SHAPE,125.,dtype=float)
    signals[22:34,12:38]+=40*np.cos(2*np.pi*.47*path)
    signals[22:34,58:84]+=40*np.cos(2*np.pi*.375*path)
    low,high=.24,.56
    if variant=='swap':
        low,high=high,low
    phase_delay=.75 if variant=='phase' else 0.
    signals[37:52,12:40]+=43*np.cos(2*np.pi*high*(path-phase_delay))
    signals[37:52,56:84]+=43*np.cos(2*np.pi*low*path)
    signals[37:52,42:54]+=33*np.cos(2*np.pi*.265*path)+31*np.cos(2*np.pi*.345*path)
    raw=Image.fromarray(np.repeat(np.rint(signals).clip(0,255).astype(np.uint8)[:,:,None],3,axis=2))
    paint=ImageDraw.Draw(raw)
    draw_tags(paint,round(opd/FRACTION_UM),mode,scan)
    paint.text((8,54),'SYNTHETIC FTS',fill=(226,245,245),font=ImageFont.load_default(size=8))
    return raw


def capture(name,scan,count,step,role,variant,ix):
    opd=(ix-count//2)*step
    video=original_detector(opd,role,scan,variant)
    support=np.ones(SHAPE,dtype=np.uint8)*255
    if variant=='covered' and ix in {6,9,18,25}:
        support[39:48,25:36]=0
    stamp=datetime(2026,11,11,8,0,tzinfo=timezone.utc)+timedelta(hours=scan,seconds=2*ix)
    metadata={'name':f'{name} · {opd:+.3f} µm','captured_at':stamp.isoformat(),'mm_per_pixel':.025,
              'orientation':'upright','light_mode':'transmitted','specimen_kind':'interferogram','specimen_part':'independent' if role else 'science',
              'instrument':'Programmatic teaching step stage','notes':'Synthetic photo carrying a filmed optical path code.'}
    base=f'SYNTH-DELAY-{scan:02d}-{ix:02d}'
    return from_upload(encode_png(video),metadata,encode_png(Image.fromarray(support)),
                       source_name=base+'.png',support_name=base+'-support.png',synthetic=True)


def survey_frames():
    return [capture(*run,order) for run in TRIALS for order in range(run[2])]
