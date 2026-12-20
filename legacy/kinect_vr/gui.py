"""Local browser GUI for Kinect IR/depth tracking; no Tk/Pillow dependency."""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import webbrowser
from typing import Any

from .sources.libfreenect_sensor import LibfreenectSensorSource
from .tracking.detectors import create_detector
from .tracking.pipeline import TrackingPipeline


_PAGE = r"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kinect IR Tracker</title><style>
:root{color-scheme:dark;font:15px system-ui,sans-serif;background:#101318;color:#e8edf4}*{box-sizing:border-box}
body{margin:0;padding:20px}.top{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:16px}
h1{font-size:20px;margin:0}.muted{color:#9aa7b5}.badge{padding:5px 10px;border-radius:99px;background:#202833}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:14px}
.panel{background:#191f27;border:1px solid #2b3541;border-radius:12px;padding:12px;min-width:0}
.panel h2{font-size:15px;margin:0 0 10px}.view{position:relative;width:100%;aspect-ratio:640/488;background:#05070a;overflow:hidden;border-radius:8px}
canvas{width:100%;height:100%;display:block;image-rendering:pixelated}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin-top:14px}
.card{background:#191f27;border:1px solid #2b3541;border-radius:10px;padding:12px}.card strong{display:block;margin-bottom:7px}
.good{color:#69e6a6}.warn{color:#ffd166}.bad{color:#ff7373}button{border:0;border-radius:8px;padding:8px 13px;color:#111;background:#ff7b72;font-weight:700;cursor:pointer}
pre{white-space:pre-wrap;word-break:break-word;margin:8px 0 0;font-size:12px;color:#b8c3cf}
@media(max-width:600px){body{padding:10px}}
</style></head><body>
<div class="top"><h1>Kinect 360 · IR + Depth Tracker</h1><span id="conn" class="badge warn">подключение…</span><span id="sensorFps" class="badge">сенсор: — FPS</span><span id="fps" class="badge">GUI: — FPS</span><button id="stop">Остановить</button></div>
<p class="muted">RGB и отдельный IR-видеопоток отключены ради FPS. ИК-проектор Kinect активен и формирует DEPTH_MM. Compute: <span id="backend">ожидание</span>.</p>
<div class="grid">
 <section class="panel"><h2>ИК-проектор · источник глубины</h2><div class="view" style="display:grid;place-items:center"><div class="muted" style="max-width:34em;padding:24px;text-align:center">Отдельный поток VIDEO_IR_8BIT отключён ради пропускной способности. Сам ИК-проектор включён — без него Kinect не смог бы построить карту глубины.</div></div></section>
 <section class="panel"><h2>Depth · DEPTH_MM + точки трекинга</h2><div class="view"><canvas id="depth" width="640" height="488"></canvas></div></section>
</div><div class="stats">
 <div class="card"><strong>Голова</strong><span id="head" class="muted">ожидание данных</span></div>
 <div class="card"><strong>Левая кисть</strong><span id="left" class="muted">ожидание данных</span></div>
 <div class="card"><strong>Правая кисть</strong><span id="right" class="muted">ожидание данных</span></div>
 <div class="card"><strong>Детектор</strong><span id="detect" class="muted">ожидание данных</span><pre id="info"></pre></div>
</div>
<script>
const $=id=>document.getElementById(id), depthCanvas=$('depth'), dep=depthCanvas.getContext('2d');
let last=performance.now(),n=0;
const preview=document.createElement('canvas');const pctx=preview.getContext('2d');
function paint(ctx,b64,mode,points,w,h){if(!b64)return;w=w||640;h=h||488;preview.width=w;preview.height=h;const raw=atob(b64),im=pctx.createImageData(w,h),limit=Math.min(raw.length,w*h);for(let i=0;i<limit;i++){let v=raw.charCodeAt(i),p=i*4;if(mode==='ir'){im.data[p]=v;im.data[p+1]=v;im.data[p+2]=v}else if(v===0){im.data[p]=0;im.data[p+1]=0;im.data[p+2]=0}else{im.data[p]=Math.min(255,v*2);im.data[p+1]=Math.max(0,180-Math.abs(v-100)*2);im.data[p+2]=255-v}im.data[p+3]=255}pctx.putImageData(im,0,0);ctx.imageSmoothingEnabled=false;ctx.drawImage(preview,0,0,640,488);if(mode==='depth')for(const q of points||[]){if(!q||q.x<0||q.x>=w||q.y<0||q.y>=h)continue;let x=q.x*640/w,y=q.y*488/h;ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.fillStyle=q.color;ctx.fill();ctx.lineWidth=2;ctx.strokeStyle='#fff';ctx.stroke();ctx.fillStyle='#fff';ctx.font='14px sans-serif';ctx.fillText(q.label,x+11,y-8)}}
function setPose(id,obj,extra){const el=$(id);if(!obj){el.textContent='не обнаружена';el.className='warn';return}el.textContent=`${obj.status||'visible'} · confidence ${(obj.confidence??0).toFixed(2)} · (${obj.position.x.toFixed(2)}, ${obj.position.y.toFixed(2)}, ${obj.position.z.toFixed(2)}) м${extra||''}`;el.className=(obj.status==='observed'||obj.status==='visible')?'good':obj.status==='predicted'?'warn':'muted'}
async function poll(){try{const r=await fetch('/api/frame',{cache:'no-store'});const d=await r.json();$('conn').textContent=d.running?'Kinect подключён':'остановлено';$('conn').className='badge '+(d.running?'good':'bad');$('sensorFps').textContent='сенсор: '+(d.sensor_fps?d.sensor_fps.toFixed(1):'—')+' FPS';$('backend').textContent=d.compute_backend||'ожидание';if(d.depth)paint(dep,d.depth,'depth',d.points,d.width,d.height);if(d.pose){const j=d.pose.joints||{},s=d.pose.hand_status||{},hp=(d.pose.points||{}).head;if(hp){setPose('head',{position:hp.position.position,confidence:hp.position.confidence,status:hp.position.state},` · yaw ${hp.yaw_deg.toFixed(1)}° (${hp.rotation_state}, conf ${hp.rotation_confidence.toFixed(2)})`)}else{setPose('head',null)}setPose('left',s.hand_left||null);setPose('right',s.hand_right||null);const detName=d.detector?d.detector+' · ':'';$('detect').textContent=detName+(d.detected?'якоря обнаружены':'человек не обнаружен')+` · joints: ${Object.keys(j).length}`;$('detect').className=d.detected?'good':'warn'}else{$('detect').textContent=d.error||d.status||'ожидание кадров';$('detect').className=d.error?'bad':'muted'}$('info').textContent=`frame ${d.frame??'—'} · детектор ${d.detector||'—'} · backend ${d.compute_backend||'—'} · depth ${d.depth_range||'—'} · IR ${d.ir_available?'есть':'нет'}${d.error?'\n'+d.error:''}`;n++;let now=performance.now();if(now-last>1000){$('fps').textContent='GUI: '+(n*1000/(now-last)).toFixed(1)+' FPS';n=0;last=now}}catch(e){$('conn').textContent='сервер недоступен';$('conn').className='badge bad'}setTimeout(poll,50)}
$('stop').onclick=()=>fetch('/api/stop',{method:'POST'});poll();
</script></body></html>"""


class KinectGui:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        device_index: int = 0,
        backend: str = "auto",
        detector: str = "auto",
        model_path: str | None = None,
    ) -> None:
        self.host = host
        self.port = port
        self.device_index = device_index
        self.backend = backend
        self.detector = detector
        self.model_path = model_path
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state: dict[str, Any] = {
            "running": True,
            "frame": -1,
            "detected": False,
            "detector": None,
            "compute_backend": f"запуск ({backend})",
        }
        self._worker: threading.Thread | None = None
        self._server: ThreadingHTTPServer | None = None
        self._error: str | None = None
        self._previous_ticks: int | None = None

    @staticmethod
    def _b64(array: Any) -> str:
        return base64.b64encode(array.tobytes()).decode("ascii")

    def _update(self, **values: Any) -> None:
        with self._lock:
            self._state.update(values)

    def _capture(self) -> None:
        index = 0
        try:
            detector = create_detector(
                self.detector, backend=self.backend, model_path=self.model_path
            )
            self._update(
                compute_backend=f"{detector.name}/{detector.backend}",
                detector=detector.name,
            )
            pipeline = TrackingPipeline()
            # DEPTH_MM is supported in medium mode. The active depth stream
            # needs the IR projector; omit the extra IR video endpoint for FPS.
            with LibfreenectSensorSource(
                device_index=self.device_index,
                resolution="medium",
                capture_ir=False,
            ) as source:
                self._update(status="Ожидание кадров Kinect…")
                for frame in source.frames():
                    if self._stop.is_set():
                        break
                    depth = frame.depth_mm
                    observation = detector.detect(frame.depth_mm, frame.timestamp)
                    estimate = None
                    points: list[dict[str, Any]] = []
                    if observation is not None:
                        pipeline.push(observation)
                    estimate = pipeline.estimate(frame.timestamp)
                    if estimate is not None:
                        estimate_joints = estimate.joints
                        intr = detector.intrinsics_for(depth.shape[1], depth.shape[0])
                        head_state = (
                            (estimate.points.get("head") or {}).get("position") or {}
                        ).get("state")
                        for label, name, color in (
                            ("HEAD", "head", "#ffffff"),
                            ("L", "hand_left", "#50e3c2"),
                            ("R", "hand_right", "#ffb454"),
                            ("EL", "elbow_left", "#3aa88f"),
                            ("ER", "elbow_right", "#c98a3d"),
                        ):
                            joint = estimate_joints.get(name)
                            if joint is None or joint.position.z <= 0.05:
                                continue
                            if name == "head" and head_state == "lost":
                                continue
                            if name in ("hand_left", "hand_right"):
                                status = (estimate.hand_status.get(name) or {}).get("status")
                                if status in ("lost", "neutral"):
                                    continue
                            p = joint.position
                            points.append({
                                "x": intr.fx * p.x / p.z + intr.cx,
                                "y": intr.cy - intr.fy * p.y / p.z,
                                "label": label,
                                "color": color,
                            })
                    # DEPTH_MM is uint16 millimetres. Map 0.4–4.0 m to a
                    # visible grayscale range for the canvas without Pillow.
                    import numpy as np

                    depth_vis = np.clip((depth.astype(np.float32) - 400.0) * (255.0 / 3600.0), 0, 255).astype(np.uint8)
                    sensor_fps = None
                    if self._previous_ticks is not None:
                        delta_ticks = (frame.device_timestamp_ticks - self._previous_ticks) & 0xFFFFFFFF
                        if delta_ticks:
                            sensor_fps = 60_000_000.0 / delta_ticks
                    self._previous_ticks = frame.device_timestamp_ticks
                    state = {
                        "running": True,
                        "frame": index,
                        "timestamp": frame.timestamp,
                        "sensor_fps": sensor_fps,
                        "width": int(depth.shape[1]),
                        "height": int(depth.shape[0]),
                        "depth": self._b64(depth_vis),
                        "ir_available": frame.ir_8bit is not None,
                        "detected": observation is not None,
                        "detector": detector.name,
                        "compute_backend": f"{detector.name}/{detector.backend}",
                        "status": "Захват работает",
                        "pose": estimate.to_dict() if estimate else None,
                        "points": points,
                        "depth_range": f"{int(depth.min())}–{int(depth.max())} mm",
                    }
                    self._update(**state)
                    index += 1
        except BaseException as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._update(compute_backend=self.backend, status="Ошибка запуска")
        finally:
            self._update(running=False, error=self._error or "Захват остановлен")

    def run(self) -> None:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/":
                    body = _PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                elif self.path == "/api/frame":
                    with owner._lock:
                        body = json.dumps(owner._state, separators=(",", ":")).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                else:
                    self.send_error(404)
                    return
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                if self.path != "/api/stop":
                    self.send_error(404)
                    return
                owner._stop.set()
                self.send_response(204)
                self.end_headers()

            def log_message(self, *_: object) -> None:
                pass

        self._worker = threading.Thread(target=self._capture, name="kinect-gui-capture", daemon=True)
        self._worker.start()
        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        url = f"http://{self.host}:{self.port}/"
        print(f"Kinect GUI: {url} (Ctrl+C для выхода)", flush=True)
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        try:
            self._server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass
        finally:
            self._stop.set()
            self._server.shutdown()
            self._server.server_close()
            if self._worker:
                self._worker.join(timeout=4.0)
