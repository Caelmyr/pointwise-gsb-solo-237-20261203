"""Portable detector-plus-trace plates for saved spectral evidence."""

from dataclasses import dataclass
from math import isfinite

from PIL import Image, ImageDraw, ImageFont

from .render import checker_raw, legend_ticks, png_bytes
from .values import InputError


BACKGROUND=(246,249,245)
PANEL=(237,243,241)
INK=(26,45,53)
SUBTLE=(75,103,109)
GRID=(201,216,214)
PLOT_COLORS=((0,118,119),(169,62,21))


@dataclass(frozen=True)
class Trace:
    x: tuple
    y: tuple
    name: str

    def segments(self):
        segment=[]
        for x,y in zip(self.x,self.y,strict=True):
            if y is None or not isfinite(y):
                if segment:
                    yield segment
                    segment=[]
            else:
                segment.append((x,y))
        if segment:
            yield segment


def traces_from(report):
    if isinstance(report.get("spectral_profile"),dict):
        data=report["spectral_profile"]
        traces=[Trace(tuple(data["axis"]),tuple(data["amplitude"]),"Optical spectrum")]
        comparator=data.get("reference_amplitude")
        if comparator:
            traces.append(Trace(tuple(data["axis"]),tuple(comparator),data["reference_label"]))
        return traces,"Wavenumber (cycles/um)","Modulation (detector DN)"
    if isinstance(report.get("interferogram"),list):
        data=report["interferogram"]
        trace=Trace(tuple(item["recorded_opd_um"] for item in data),
                    tuple(item["detector_dn"] for item in data),"Native detector samples")
        return [trace],"Signed optical path difference (um)","Recorded detector DN"
    raise InputError("This saved result does not contain a spectral or interferogram trace.")


@dataclass(frozen=True)
class Plot:
    left: int
    top: int
    width: int
    height: int
    x_domain: tuple
    y_domain: tuple

    def point(self,x,y):
        xmin,xmax=self.x_domain
        ymin,ymax=self.y_domain
        return (self.left+self.width*(x-xmin)/(xmax-xmin),
                self.top+self.height*(1-(y-ymin)/(ymax-ymin)))

    @classmethod
    def create(cls,traces):
        finite=[item for trace in traces for segment in trace.segments() for item in segment]
        if not finite:
            raise InputError("The archived trace did not record any supported observations.")
        x=sorted(value for trace in traces for value in trace.x)
        y=sorted(value for _,value in finite)
        low=min(y[0],0) if x[0]>=0 else y[0]
        upper=max(y[-1],low+max(.001,abs(low)*.01))
        return cls(387,106,503,202,(x[0],max(x[-1],x[0]+.00001)),(low,upper))


def detector_thumb(frame):
    view=Image.fromarray(checker_raw(frame.rgb,frame.valid))
    view.thumbnail((323,236),Image.Resampling.NEAREST)
    if view.width<220 and view.height<130:
        factor=max(1,min(323//view.width,236//view.height))
        view=view.resize((view.width*factor,view.height*factor),Image.Resampling.NEAREST)
    return view


def crosshair(draw,x,y,photo_w,photo_h,thumb):
    px=18+(x+.5)*thumb.width/photo_w
    py=79+(y+.5)*thumb.height/photo_h
    draw.line((px-7,py,px+7,py),fill=(255,221,91),width=2)
    draw.line((px,py-7,px,py+7),fill=(255,221,91),width=2)


def draw_scale(draw,plot,x_label,y_label,font):
    for value in legend_ticks(*plot.x_domain):
        px,py=plot.point(value,plot.y_domain[0])
        draw.line((px,plot.top,px,py),fill=GRID)
        draw.text((px,py+6),f"{value:.4g}",fill=SUBTLE,font=font,anchor="mt")
    for value in legend_ticks(*plot.y_domain):
        px,py=plot.point(plot.x_domain[0],value)
        draw.line((px,py,px+plot.width,py),fill=GRID)
        draw.text((px-7,py),f"{value:.4g}",fill=SUBTLE,font=font,anchor="rm")
    draw.text((plot.left+plot.width/2,plot.top+plot.height+27),x_label,fill=INK,font=font,anchor="mt")
    draw.text((plot.left,plot.top-17),y_label,fill=INK,font=font)


def add_traces(draw,plot,traces,font):
    for index,trace in enumerate(traces):
        colour=PLOT_COLORS[index]
        for segment in trace.segments():
            points=[plot.point(*item) for item in segment]
            if len(points)==1:
                x,y=points[0]
                draw.ellipse((x-2,y-2,x+2,y+2),fill=colour)
            else:
                draw.line(points,fill=colour,width=2)
        key_x=plot.left+index*191
        draw.line((key_x,360,key_x+23,360),fill=colour,width=3)
        draw.text((key_x+30,360),trace.name,fill=INK,font=font,anchor="lm")


def source_coordinates(report):
    stats=report.get("statistics",{})
    x,y=stats.get("native_x"),stats.get("native_y")
    if isinstance(x,int) and isinstance(y,int):
        return x,y
    for row in report.get("reference_evidence",()):
        if row.get("purpose")=="held-out check":
            return tuple(row["source_xy"])
    return None


def spectral_plate(frame,report):
    traces,x_label,y_label=traces_from(report)
    plot=Plot.create(traces)
    plate=Image.new("RGB",(925,398),BACKGROUND)
    plate.paste(PANEL,(12,67,349,377))
    thumb=detector_thumb(frame)
    plate.paste(thumb,(18,79))
    draw=ImageDraw.Draw(plate)
    body=ImageFont.load_default(size=12)
    heading=ImageFont.load_default(size=18)
    draw.text((18,15),report["title"][:100],font=heading,fill=INK)
    draw.text((18,45),"DelayAtlas / "+frame.metadata.original_name,fill=SUBTLE,font=body)
    point=source_coordinates(report)
    if point and 0<=point[0]<frame.shape[1] and 0<=point[1]<frame.shape[0]:
        crosshair(draw,*point,frame.shape[1],frame.shape[0],thumb)
        draw.text((18,336),f"Original detector column {point[0]} / row {point[1]}",fill=INK,font=body)
    if frame.metadata.synthetic:
        draw.text((18,355),"SYNTHETIC TEACHING DETECTOR",fill=SUBTLE,font=body)
    draw_scale(draw,plot,x_label,y_label,body)
    add_traces(draw,plot,traces,body)
    return png_bytes(plate)
