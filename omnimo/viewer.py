"""Portable motion inspection. HTML embeds all frames, so treat it like the source."""
from __future__ import annotations

import base64
import json
from html import escape
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .core.clip import MotionClip


def _track(clip):
    fps = float(clip.fps)
    if not len(clip) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Preview requires at least one frame and a positive finite fps.")
    xyz = np.asarray(clip.positions, dtype=float)
    if not np.isfinite(xyz).all():
        raise ValueError("Repair non-finite joint positions before previewing.")
    tags = {}
    if hasattr(clip, "names") and hasattr(clip, "parents"):
        names, parents = list(clip.names), list(map(int, clip.parents))
        units, up = clip.units, clip.up
    else:
        joints = clip.skeleton.joint_list
        names = [joint.name for joint in joints]
        parents = [joint.parent.index if joint.parent is not None else -1 for joint in joints]
        tags = clip.metadata.tags
        units, up = tags.get("units", "unknown"), tags.get("up", "unknown")
    if not names or xyz.shape != (len(clip), len(names), 3) or len(parents) != len(names):
        raise ValueError("Match positions to the skeleton with shape (frames, joints, 3).")
    up = str(up).upper().strip("+")
    # Rotate to a Y-up display without reflecting the rig.
    if up == "Z":
        xyz = xyz[..., [0, 2, 1]] * [1, 1, -1]
    elif up == "X":
        xyz = xyz[..., [1, 0, 2]] * [-1, 1, 1]
    elif up != "Y":
        up += " (display assumes Y)"
    low = xyz.min(axis=(0, 1))
    high = xyz.max(axis=(0, 1))
    mapped = set(tags.get("mapped_joints", names)) - set(tags.get("unmapped_joints", []))
    profile = tags.get("observation_profile") or {}
    families = profile.get("families", {})
    for name in names:
        family = {}
        for side in ("Left", "Right"):
            if name.startswith(tuple(side + digit for digit in
                                     ("Thumb", "Index", "Middle", "Ring", "Little"))):
                family = families.get("fingers_" + side.lower(), {})
        entry = profile.get("joints_override", {}).get(name, family)
        if isinstance(entry, dict) and entry.get("state") == "absent":
            mapped.discard(name)
    return dict(names=names, parents=parents, fps=fps, units=str(units),
                missing=[i for i, name in enumerate(names) if name not in mapped],
                points=xyz.tolist(), center=((high + low) / 2).tolist(),
                span=float(np.linalg.norm(high - low)) or 1,
                info=f"{len(clip)} frames · {fps:g} fps · units {units} · up {up}")


def _masks(track, contacts):
    result = []
    unavailable = []
    for name, mask in (contacts or {}).items():
        if mask is None:
            unavailable.append(name)
            continue
        if name not in track["names"]:
            raise ValueError(f"Unknown contact joint {name!r}. Choose a joint in the first clip.")
        values = np.asarray(mask)
        if values.dtype.kind != "b" or values.shape != (len(track["points"]),):
            raise ValueError(f"Provide one boolean per frame for {name!r}.")
        result.append([track["names"].index(name), values.tolist()])
    return result, unavailable


def _intervals(annotations, length):
    """Copy only visible labels and clip-local bounds into the preview."""
    result = []
    for item in (() if annotations is None else annotations):
        if not isinstance(item, dict):
            raise ValueError("Use annotation dictionaries with frame_start, frame_end and text.")
        start, stop = item.get("frame_start"), item.get("frame_end")
        label = item.get("text", item.get("label"))
        if (not all(type(i) is int or isinstance(i, np.integer) for i in (start, stop))
                or not 0 <= start < stop <= length or not isinstance(label, str)):
            raise ValueError("Use text or label and clip-local frames 0 <= frame_start < frame_end <= length.")
        result.append([int(start), int(stop), label])
    return result


def _svg(tracks, masks, frame, plane, intervals, unavailable):
    if plane not in ("xy", "xz", "yz", "3d"):
        raise ValueError("Choose plane='xy', 'xz', 'yz' or '3d' in display coordinates.")
    captions = [label for a, b, label in intervals if a <= frame < b]
    if unavailable:
        captions.append("Contact unavailable for " + ", ".join(unavailable))
    height = max(570 + 22 * len(captions), 110 + 22 * max(len(t["names"]) for t in tracks))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {800*len(tracks)} {height}" '
           'font-family="sans-serif" font-size="14" fill="#203047">',
           '<rect width="100%" height="100%" fill="#f5f8fa"/>']
    for k, t in enumerate(tracks):
        n = min(int(frame * t["fps"] / tracks[0]["fps"] + .5), len(t["points"]) - 1)
        xyz = np.asarray(t["points"][n])
        x, y, z = (xyz - xyz.mean(axis=0)).T
        a, b = {"xy": (x, y), "yz": (y, z), "xz": (x, z),
                "3d": (.87*x + .5*z, .97*y + .25*(.5*x - .87*z))}[plane]
        scale = 400 / (max(np.ptp(a), np.ptp(b)) or 1)
        u = 250 + (a - (a.min()+a.max())/2)*scale
        v = 300 - (b - (b.min()+b.max())/2)*scale
        active = {i for i, m in masks if m[n]} if not k else set()
        status = "" if k else (" · teal = contact" if masks else " · contacts unavailable")
        out.extend([f'<g transform="translate({800*k} 0)">',
                    f'<text x="24" y="32" font-weight="bold">OmniMo · {"AB"[k]} · '
                    f'frame {n} · {plane.upper()}{status}</text>',
                    f'<text x="24" y="58">{escape(t["info"])}</text>'])
        for i, p in enumerate(t["parents"]):
            if p >= 0:
                out.append(f'<line x1="{u[p]}" y1="{v[p]}" x2="{u[i]}" y2="{v[i]}" '
                           'stroke="#90a6bd" stroke-width="5"/>')
        for i, name in enumerate(t["names"]):
            missing = i in t["missing"]
            color = "#8f4c16" if missing else "#008679" if i in active else "#334c99"
            if missing:
                name += " · unmapped"
            out.append(f'<circle cx="{u[i]}" cy="{v[i]}" r="7" fill="{color}"/>'
                       f'<text x="{u[i]+8}" y="{v[i]-6}">{i}</text>'
                       f'<text fill="{color}" x="490" y="{98+22*i}">{i} · {escape(name)}</text>')
        if not k:
            for i, label in enumerate(captions):
                out.append(f'<text x="24" y="{535+22*i}">{escape(label)}</text>')
        out.append("</g>")
    return "".join(out) + "</svg>"


def _wave_panel(clip):
    """Only pair the rendered wave with its exact, unmodified synthetic motion."""
    if (getattr(getattr(clip, "metadata", None), "source_format", None) != "synthetic"
            or len(clip) != 150 or clip.fps != 30):
        return ""
    from .example import wave
    original = wave()
    if (not np.array_equal(clip.poses, original.poses)
            or not np.array_equal(clip.positions, original.positions)
            or clip.metadata.tags != original.metadata.tags
            or [j.name for j in clip.skeleton.joint_list] !=
            [j.name for j in original.skeleton.joint_list]):
        return ""
    data = files("omnimo").joinpath("mira-wave.webp").read_bytes()
    src = base64.b64encode(data).decode("ascii")
    return f"""<aside aria-label="Mira animation">
<div id="mira" role="img" aria-label="Mira performing the same wave"
style="background-image:url(data:image/webp;base64,{src})"></div>
<small>Mira · Talking Avatar Kit by Ghazanfar Ali · CC BY 4.0 · Animated by OmniMo</small></aside>"""


def _render(clip, compare=None, contacts=None, frame=0, plane="3d", svg=False, annotations=None):
    tracks = [_track(clip)]
    if compare is not None:
        tracks.append(_track(compare))
    if not isinstance(frame, int) or not 0 <= frame < len(clip):
        raise ValueError(f"Choose a starting frame from 0 to {len(clip)-1}.")
    masks, unavailable = _masks(tracks[0], contacts)
    intervals = _intervals(annotations, len(clip))
    if svg:
        return _svg(tracks, masks, frame, plane, intervals, unavailable)
    if plane != "3d":
        raise ValueError("Use an .svg path for a fixed 2D plane.")
    payload = json.dumps([tracks, masks, frame, intervals, unavailable],
                         allow_nan=False, separators=(",", ":"))
    panel = _wave_panel(clip) if compare is None else ""
    return _PAGE.replace("__MIRA__", panel).replace("__DATA__", payload.replace("<", r"\u003c"))


def preview(clip: MotionClip, path: str | Path = "preview.html", *,
            compare: MotionClip | None = None, contacts=None, annotations=None, **kwargs) -> Path:
    """Write a new HTML viewer or SVG pose. Never launches a browser.

    frame is zero-based. SVG plane can be 3d, xy, xz or yz after up-axis
    alignment. B follows A by elapsed time, holding its last frame. Each
    view fits independently. Contacts map A joint names to boolean vectors
    or None for unavailable evidence. Pass annotations=take.words for a full
    take, or dictionaries with text or label and clip-local frame_start
    (inclusive) and frame_end (exclusive). Labels are embedded in the file.
    """
    target = Path(path).expanduser()
    ext = target.suffix.lower()
    if ext not in {".html", ".svg"}:
        raise ValueError("Choose a new .html or .svg preview path.")
    content = _render(clip, compare, contacts, svg=ext == ".svg", annotations=annotations, **kwargs)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(content)
    except FileExistsError as exc:
        raise FileExistsError(f"{target} already exists. Choose a new preview path.") from exc
    return target.resolve()


class _Notebook:
    def __init__(self, page):
        self.page = page

    def _repr_html_(self):
        return ('<iframe title="OmniMo" sandbox="allow-scripts" width="100%" height="760" '
                f'srcdoc="{escape(self.page)}"></iframe>')


def notebook(clip: MotionClip, **kwargs) -> _Notebook:
    """Display as the last expression in a trusted notebook cell, without writing files."""
    return _Notebook(_render(clip, **kwargs))


_PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OmniMo · Motion inspector</title>
<style>
*{box-sizing:border-box}body{background:#101520;color:#e7eef9;font:14px system-ui;margin:auto;
max-width:1440px;padding:clamp(10px,3vw,36px);--mint:#67e7c5;accent-color:var(--mint)}
header,nav,footer,.row{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header{margin-bottom:20px}strong{font-size:22px;letter-spacing:-1px}
b{color:var(--mint)}small,footer{color:#acbdd4}small{font-size:13px}
button,select{color:inherit;background:#253147;border:1px solid #3c4a62;border-radius:8px;
font:inherit;cursor:pointer;padding:8px 12px;max-width:100%}button:hover{border-color:var(--mint)}
#play{background:var(--mint);color:#0d2630;font-weight:bold;width:88px}
main{background:radial-gradient(ellipse at center,#24334a,#151e2e);border:1px solid #303e55;
border-radius:16px;overflow:hidden}canvas{display:block;width:100%}
#scene{height:clamp(270px,52vh,670px);cursor:grab;touch-action:none}
.stage{display:flex}.stage>*{flex:1;min-width:0}
aside{display:grid;place-items:center;position:relative;container-type:size;
background:radial-gradient(ellipse at center,#fff,#d5e7ef);color:#234055}
aside small{position:absolute;bottom:4px;text-align:center;font-size:11px;color:inherit}
#mira{width:min(100cqw,74cqh);aspect-ratio:4/5;background-size:1500% 1000%;
background-repeat:no-repeat;filter:drop-shadow(2px 5px 5px #18344930)}
@media(max-width:630px){aside small{font-size:9px}#mira{width:min(100cqw,65cqh)}}
#scene:active{cursor:grabbing}nav{padding:14px;background:#192335}
#seek{flex:1;min-width:100px}output{font-variant-numeric:tabular-nums}
footer{margin-top:15px}#joint{max-width:230px}#info{line-height:1.8;margin-bottom:8px}
#signal{height:38px;background:#111b29}#status,#caption{overflow-wrap:anywhere}
#caption{color:#ffcf96;text-align:center;padding:8px;background:#151e2e}
</style>
<header><strong><b>◈</b> OmniMo</strong><small>MOTION INSPECTOR</small>
<small style="margin-left:auto">Drag to orbit · Scroll to zoom</small></header>
<div id="info"></div>
<main><div class="stage"><canvas id="scene" aria-label="3D joint motion"></canvas>__MIRA__</div>
<canvas id="signal" aria-label="Selected joint speed and contact timeline"></canvas>
<div id="caption" hidden></div>
<nav><button id="play">Play</button><output id="clock"></output>
<input type="range" id="seek" aria-label="Frame" min="0" step="1">
<select id="speed" aria-label="Playback speed"><option value=".25">0.25×</option>
<option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></nav></main>
<footer><label>Joint <select id="joint"></select></label>
<label><input type="checkbox" id="labels"> Labels</label>
<label><input type="checkbox" id="trail" checked> Trail</label>
<button id="reset">Reset camera</button><span id="status"></span></footer>
<script>
"use strict";
const [tracks,masks,start,intervals,unavailable]=__DATA__;
const $=id=>document.getElementById(id), scene=$("scene"), signal=$("signal"),
      seek=$("seek"), joint=$("joint"), play=$("play"), A=tracks[0], N=A.points.length;
let loop;
let yaw=.45,pitch=.2,zoom=1,drag=null,playing=false,time=start/A.fps,last=0;
seek.max=N-1; seek.value=start;
A.names.forEach((name,i)=>joint.add(new Option(i+" · "+name+(A.missing.includes(i)?" · unmapped":""),i)));
$("caption").hidden=!intervals.length;
tracks.forEach((t,k)=>{
  const row=document.createElement("small");
  row.textContent="AB"[k]+"   /   "+t.info+" · "+t.names.length+" joints";
  if(t.missing.length)row.textContent+=" · "+t.missing.length+" unmapped (muted)";
  row.style.display="block"; $("info").append(row);
});
function surface(el){
  const w=el.clientWidth,h=el.clientHeight,r=devicePixelRatio||1;
  if(el.width!==Math.round(w*r)||el.height!==Math.round(h*r)){
    el.width=Math.round(w*r);el.height=Math.round(h*r);
  }
  const c=el.getContext("2d");c.setTransform(r,0,0,r,0,0);c.clearRect(0,0,w,h);
  c.font="12px system-ui";c.lineCap="round";return [c,w,h];
}
function line(c,a,b,color,width){
  c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(...a);c.lineTo(...b);c.stroke();
}
let speeds,peak;
function feature(){
  const j=+joint.value;
  peak=0;
  speeds=A.points.map((p,i)=>{
    const s=i?Math.hypot(...p[j].map((v,d)=>v-A.points[i-1][j][d]))*A.fps:0;
    peak=Math.max(peak,s);return s;
  });
  draw();
}
function draw(){
  const f=+seek.value,j=+joint.value,[c,w,h]=surface(scene),width=w/tracks.length;
  const mira=$("mira");
  if(mira)mira.style.backgroundPosition=(f%15*100/14)+"% "+(Math.floor(f/15)*100/9)+"%";
  $("clock").textContent=f+" / "+(N-1)+"  ·  "+(f/A.fps).toFixed(2)+" s";
  const active=masks.filter(([i,m])=>m[f]).map(([i])=>i);
  $("caption").textContent=intervals.filter(([a,b])=>a<=f&&f<b).map(x=>x[2]).join(" · ")||"—";
  $("status").textContent=(A.missing.includes(j)?"Unmapped joint":"Speed "+speeds[f].toFixed(2)+" "+A.units+"/s")+" · "+
    (masks.length?"Contact "+(active.map(i=>A.names[i]).join(", ")||"none"):"Contacts unavailable")+
    (unavailable.length?" · Unavailable for "+unavailable.join(", "):"");
  tracks.forEach((t,k)=>{
    c.save();c.translate(k*width,0);c.beginPath();c.rect(0,0,width,h);c.clip();
    const n=Math.min(t.points.length-1,Math.round(f*t.fps/A.fps)),p=t.points[n],
      selected=k?t.names.indexOf(A.names[j]):j, scale=.86*Math.min(width,h)*zoom/t.span,
      tint=k?"#ffbc79":"#67e7c5";
    function project(point){
      const [x,y,z]=point.map((v,d)=>v-t.center[d]);
      return [width/2+(mira?-1:1)*scale*(x*Math.cos(yaw)+z*Math.sin(yaw)),
        h/2-scale*(y*Math.cos(pitch)+(x*Math.sin(yaw)-z*Math.cos(yaw))*Math.sin(pitch))];
    }
    for(let i=-10;i<=10;i++){
      const grid=(x,z)=>project([t.center[0]+x*t.span/10,t.center[1]-t.span*.47,t.center[2]+z*t.span/10]);
      line(c,grid(i,-10),grid(i,10),"#394861",.65);
      line(c,grid(-10,i),grid(10,i),"#394861",.65);
    }
    if(selected>=0 && !t.missing.includes(selected) && $("trail").checked){
      for(let m=Math.max(1,n-Math.round(t.fps));m<=n;m++){
        c.globalAlpha=Math.max(.06,1-(n-m)/t.fps);
        line(c,project(t.points[m-1][selected]),project(t.points[m][selected]),tint,2);
      }
      c.globalAlpha=1;
    }
    const pts=p.map(project);
    pts.forEach((q,i)=>{
      const parent=t.parents[i];
      if(parent>=0)line(c,pts[parent],q,t.missing.includes(i)?"#586880":i===selected?tint:"#b5c7de",4);
    });
    pts.forEach(([x,y],i)=>{
      const hit=!k&&active.includes(i);
      c.fillStyle=t.missing.includes(i)?"#78899f":hit?"#ffe07b":i===selected?tint:"#f4f9ff";
      c.beginPath();c.arc(x,y,hit||i===selected?7:3,0,2*Math.PI);c.fill();
      if($("labels").checked||i===selected){
        c.strokeStyle="#101520";c.lineWidth=3;c.strokeText(t.names[i],x+10,y-7);
        c.fillText(t.names[i],x+10,y-7);
      }
    });
    c.fillStyle=tint;c.fillText("AB"[k]+"   /   "+n+(selected<0?" · joint missing":
      t.missing.includes(selected)?" · unmapped":""),15,24);
    c.restore();
  });
  const [g,W,H]=surface(signal),dx=W/N;
  g.fillStyle="#ffe07b";
  masks.forEach(([i,m],r)=>m.forEach((on,l)=>{
    if(on)g.fillRect(l*dx,r*10/masks.length,Math.max(dx,1),9/masks.length);
  }));
  g.beginPath();g.strokeStyle="#67e7c5";
  if(!A.missing.includes(j))speeds.forEach((v,i)=>g.lineTo((i+.5)*dx,H-2-20*v/(peak||1)));
  g.stroke();
  g.fillStyle="#ffbc79";
  intervals.forEach(([a,b])=>g.fillRect(a*dx,10,Math.max(1,(b-a)*dx),3));
  line(g,[(f+.5)*dx,0],[(f+.5)*dx,H],"white",2);
}
function toggle(){
  playing=!playing;play.textContent=playing?"Pause":"Play";
  last=performance.now();if(playing)loop=requestAnimationFrame(tick);else cancelAnimationFrame(loop);
}
function tick(now){
  if(!playing)return;
  time=(time+Math.max(0,now-last)*Number($("speed").value)/1000)%(N/A.fps);
  last=now;seek.value=Math.floor(time*A.fps);draw();loop=requestAnimationFrame(tick);
}
play.onclick=toggle;
seek.oninput=()=>{if(playing)toggle();time=Number(seek.value)/A.fps;draw()};
joint.onchange=feature;$("labels").onchange=$("trail").onchange=draw;
$("reset").onclick=()=>{yaw=.45;pitch=.2;zoom=1;draw()};
scene.onpointerdown=e=>{scene.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,yaw,pitch]};
scene.onpointermove=e=>{
  if(!drag)return;
  yaw=drag[2]+(e.clientX-drag[0])*.01;
  pitch=Math.max(-1.56,Math.min(1.56,drag[3]+(e.clientY-drag[1])*.01));draw();
};
scene.onlostpointercapture=()=>drag=null;
scene.onwheel=e=>{e.preventDefault();zoom=Math.min(50,Math.max(.2,zoom*Math.exp(-e.deltaY*.001)));draw()};
feature();new ResizeObserver(draw).observe(scene);
</script></html>"""
