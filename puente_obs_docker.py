"""
Puente de Video OBS / VDO.Ninja (Windows) -> Docker / Dokploy (WSL2 Linux)
---------------------------------------------------------------------------
Cuando Neuro_Trash_YL corre dentro de Docker (WSL2 / Dokploy), el contenedor Linux
no tiene acceso directo a la Cámara Virtual de OBS instalada en Windows.

Este script corre en Windows, captura la señal de OBS Virtual Camera (o la ventana
de OBS / cámara USB) usando `src/camera_sources.py` y la expone como un stream
HTTP/MJPEG ligero en el puerto 8090 (`/video`), listo para pegarse en:
  http://neurotrash.172-26-137-204.sslip.io/
  -> "📱 Vínculo de Sitio Web / Teléfono" -> "🔗 Stream Directo" o "🌐 Enlace VDO.Ninja"

Uso rápido:
    .\.env\Scripts\python.exe puente_obs_docker.py
    .\.env\Scripts\python.exe puente_obs_docker.py --port 8090 --kind obs
    .\.env\Scripts\python.exe puente_obs_docker.py --source 1 --kind obs
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from src.camera_sources import (
    get_directshow_camera_names,
    is_virtual_device_name,
    list_camera_catalog,
    open_video_source,
)


class LatestFrameBuffer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._ts: float = 0.0
        self._shape: Tuple[int, int] = (0, 0)

    def update(self, frame_bgr: np.ndarray, quality: int = 80) -> None:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return
        with self._lock:
            self._jpeg = buf.tobytes()
            self._ts = time.time()
            self._shape = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

    def get(self) -> Tuple[Optional[bytes], float, Tuple[int, int]]:
        with self._lock:
            return self._jpeg, self._ts, self._shape


def detect_host_ipv4s() -> List[Tuple[str, str]]:
    """Lista las IPv4 útiles en Windows (priorizando la interfaz vEthernet WSL y Wi-Fi/LAN)."""
    found: List[Tuple[str, str]] = []
    try:
        out = subprocess.check_output(["ipconfig"], text=True, errors="ignore")
        current_adapter = "Interfaz"
        for line in out.splitlines():
            stripped = line.strip()
            if stripped.endswith(":") and ("adapter" in stripped.lower() or "adaptador" in stripped.lower()):
                current_adapter = stripped[:-1]
            elif "IPv4" in line:
                m = re.search(r"(\d+\.\d+\.\d+\.\d+)", line)
                if m:
                    ip = m.group(1)
                    if not ip.startswith(("127.", "169.254.")):
                        found.append((current_adapter, ip))
    except Exception:
        pass
    # Priorizar vEthernet (WSL) primero porque es la puerta directa desde Docker/WSL2
    found.sort(key=lambda item: (0 if "wsl" in item[0].lower() else 1, item[1]))
    return found


def make_handler(buffer: LatestFrameBuffer, source_label: str, fps_limit: float):
    frame_interval = 1.0 / max(1.0, fps_limit)

    class MJPEGHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return  # Evitar spam por cada request en consola

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                _, _, (w, h) = buffer.get()
                html = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Puente OBS Virtual Camera -> Docker (Neuro_Trash_YL)</title>
<style>body{{background:#070b13;color:#e2e8f0;font-family:Segoe UI,sans-serif;text-align:center;padding:20px}}
img{{max-width:92vw;max-height:70vh;border:2px solid #00f5ff;border-radius:10px}}
.tip{{max-width:760px;margin:14px auto 0;padding:12px 16px;background:#101726;border:1px solid rgba(0,245,255,0.3);border-radius:10px;font-size:13px;text-align:left;color:#cbd5e1}}</style></head>
<body><h2>Puente OBS Virtual Camera (VDO.Ninja) → Docker activo</h2>
<p>Dispositivo capturado: <b>{source_label}</b> ({w}x{h}) · Stream MJPEG: <code>/video</code></p>
<img src="/video" alt="Stream OBS Virtual Camera" />
<div class="tip"><b>Importante en OBS Studio:</b> Este puente lee exclusivamente la <b>OBS Virtual Camera</b> (nunca la ventana del escritorio). Si ves tu escritorio dentro del video, en la escena de OBS desactiva <i>Captura de pantalla</i> y deja visible solo tu fuente <i>Navegador</i> con:<br/><code>https://vdo.ninja/?view=9MVEGaM&amp;cleanoutput&amp;autostart</code></div>
</body></html>"""
                data = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/snapshot.jpg":
                jpg, _, _ = buffer.get()
                if not jpg:
                    self.send_error(503, "Esperando fotograma de OBS...")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
                return

            if path in ("/video", "/video_feed", "/mjpeg"):
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        jpg, _, _ = buffer.get()
                        if jpg:
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(frame_interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            self.send_error(404, "Usa /video o /snapshot.jpg")

    return MJPEGHandler


def pick_source(requested_source: Optional[str], kind: str) -> Tuple[object, str]:
    if requested_source is not None:
        src: object = int(requested_source) if requested_source.isdigit() else requested_source
        return src, f"Cámara manual DirectShow índice {src}"

    # 1. Buscar directamente por nombre real DirectShow (ej. 'OBS Virtual Camera'),
    #    NUNCA abrir captura de ventana/pantalla de OBS (obs_window).
    dshow_names = get_directshow_camera_names()
    if dshow_names:
        print("  Cámaras DirectShow encontradas en Windows:")
        for idx, name in enumerate(dshow_names):
            print(f"    [{idx}] {name}")
        for idx, name in enumerate(dshow_names):
            if kind == "obs" and is_virtual_device_name(name):
                return idx, f"{name} (DirectShow índice {idx})"
            if kind == "usb" and not is_virtual_device_name(name):
                return idx, f"{name} (USB DirectShow índice {idx})"

    catalog = list_camera_catalog(max_index=6)
    candidates = [
        c for c in catalog.get(kind, [])
        if not str(c.get("index", "")).startswith("obs_window:")
    ]
    if candidates:
        chosen = candidates[0]
        return chosen["index"], str(chosen["label"])

    fallback = "obs_auto" if kind == "obs" else "usb_auto"
    return fallback, f"Detección automática ({fallback})"


def capture_loop(
    source: object,
    kind: str,
    buffer: LatestFrameBuffer,
    stop_event: threading.Event,
    fps: float,
    quality: int,
) -> None:
    interval = 1.0 / max(1.0, fps)
    cap = None
    while not stop_event.is_set():
        if cap is None or not cap.isOpened():
            cap = open_video_source(source, allow_fallback_index=False, source_kind=kind)
            if not cap.isOpened():
                time.sleep(1.0)
                continue
        ok, frame = cap.read()
        if not ok or frame is None:
            try:
                cap.release()
            except Exception:
                pass
            cap = None
            time.sleep(0.5)
            continue
        buffer.update(frame, quality=quality)
        time.sleep(interval)

    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Puente OBS/VDO.Ninja (Windows) -> Docker MJPEG")
    parser.add_argument("--port", type=int, default=8090, help="Puerto HTTP local (default: 8090)")
    parser.add_argument("--kind", choices=["obs", "usb"], default="obs", help="Fuente a capturar (obs o usb)")
    parser.add_argument("--source", default=None, help="Índice opcional de cámara (ej. 0, 1, 2)")
    parser.add_argument("--fps", type=float, default=20.0, help="Fotogramas por segundo máximos")
    parser.add_argument("--quality", type=int, default=80, help="Calidad JPEG (40-95)")
    args = parser.parse_args()

    source, label = pick_source(args.source, args.kind)
    print("=" * 72)
    print("  NEURO_TRASH_YL · PUENTE OBS / VDO.NINJA (WINDOWS) -> DOCKER (WSL2)")
    print("=" * 72)
    print(f"  Fuente detectada : {label}")

    buffer = LatestFrameBuffer()
    stop_event = threading.Event()
    worker = threading.Thread(
        target=capture_loop,
        args=(source, args.kind, buffer, stop_event, args.fps, args.quality),
        daemon=True,
    )
    worker.start()

    # Esperar brevemente el primer frame para confirmar señal
    for _ in range(30):
        jpg, _, (w, h) = buffer.get()
        if jpg:
            print(f"  Señal de video   : OK ({w}x{h})")
            break
        time.sleep(0.1)
    else:
        print("  Señal de video   : Esperando señal... (verifica 'Iniciar Cámara Virtual' en OBS)")

    ips = detect_host_ipv4s()
    print("\n  Pega cualquiera de estas URLs en Dokploy (Stream Directo o VDO.Ninja):")
    if ips:
        for adapter, ip in ips:
            tag = " [RECOMENDADA WSL2/DOCKER]" if "wsl" in adapter.lower() else ""
            print(f"    -> http://{ip}:{args.port}/video   ({adapter}){tag}")
    else:
        print(f"    -> http://host.docker.internal:{args.port}/video")

    print(f"\n  Prueba local en tu navegador Windows: http://localhost:{args.port}/")
    print("  Si Docker no conecta, abre PowerShell como Administrador y ejecuta:")
    print(
        f'    New-NetFirewallRule -DisplayName "NeuroTrash OBS Bridge {args.port}" '
        f"-Direction Inbound -Protocol TCP -LocalPort {args.port} -Action Allow"
    )
    print("\n  Presiona Ctrl + C para detener el puente.")
    print("=" * 72)

    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(buffer, label, args.fps))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDeteniendo puente OBS -> Docker...")
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
