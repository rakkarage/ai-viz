"""Real-time AI visualizer server.

Runs the analyzer over a live audio source and streams control frames to the
browser (SSE) and/or to a graphics engine over OSC.

  python3 engine/server.py --audio audio/test_track.wav --loop
  python3 engine/server.py --mic
  python3 engine/server.py --audio track.mp3 --osc-port 9000

No web framework: stdlib http.server only, so it runs anywhere Python does.
"""
import argparse
import json
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyzer import Analyzer           # noqa: E402
import osc as oscenc                    # noqa: E402

SR = 24000
CHUNK = 4800
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIS_DIR = os.path.join(ROOT, "visualizer")


# ----------------------------------------------------------------------
# audio sources
# ----------------------------------------------------------------------
class AudioSource:
    """Yields 24 kHz mono float32 blocks, paced to wall-clock when realtime."""

    def __init__(self, path=None, mic=False, loop=False, realtime=True):
        self.path, self.mic, self.loop, self.realtime = path, mic, loop, realtime
        self.proc = None
        self.wav = None
        self.t0 = time.time()
        self.audio_time = 0.0
        if mic:
            self._start_mic()
        elif path:
            if path.lower().endswith(".wav"):
                self.wav = wave.open(path, "rb")
            else:
                self._start_ffmpeg(path)

    def _start_mic(self):
        if sys.platform == "darwin":
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
                   "-i", ":0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        else:
            cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "alsa",
                   "-i", "default", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=CHUNK * 8)

    def _start_ffmpeg(self, path):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-i", path,
               "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=CHUNK * 8)

    def read_block(self):
        import numpy as np
        if self.wav is not None:
            data = self.wav.readframes(CHUNK)
            if len(data) < CHUNK * 2:
                if not self.loop:
                    return None
                self.wav.rewind()
                data = self.wav.readframes(CHUNK)
                if len(data) < CHUNK * 2:
                    return None
            out = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
        else:
            raw = self.proc.stdout.read(CHUNK * 2)
            if not raw or len(raw) < CHUNK * 2:
                return None
            out = np.frombuffer(raw[:CHUNK * 2], dtype="<i2").astype(np.float32) / 32768.0
        self.audio_time += len(out) / SR
        if self.realtime:
            target = self.t0 + self.audio_time
            drift = target - time.time()
            if drift > 0:
                time.sleep(drift)
        return out

    def close(self):
        if self.wav:
            self.wav.close()
        if self.proc:
            try:
                self.proc.kill()
            except Exception:
                pass


# ----------------------------------------------------------------------
class Hub:
    """Shared state between the audio thread and the HTTP handlers."""

    def __init__(self, use_ai=True, osc_port=None):
        self.q = queue.Queue(maxsize=240)
        self.osc_port = osc_port
        self.osc_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if osc_port else None
        self.analyzer = Analyzer(use_ai=use_ai)
        self.chords = []
        self.started = time.time()
        self.frames = 0
        self.last_chord = None
        self.lock = threading.Lock()

    def publish(self, frames):
        for f in frames:
            if f.get("chord") != self.last_chord:
                self.last_chord = f.get("chord")
                with self.lock:
                    self.chords.append({"t": f["t"], "chord": f["chord"],
                                         "conf": f["chord_conf"]})
            try:
                self.q.put_nowait(f)
            except queue.Full:
                try:
                    self.q.get_nowait()
                    self.q.put_nowait(f)
                except queue.Empty:
                    pass
        with self.lock:
            self.frames += len(frames)
        if self.osc_sock is not None:
            self._send_osc(frames)

    def _send_osc(self, frames):
        for f in frames:
            msgs = [
                oscenc.message("/viz/level", float(f["rms"])),
                oscenc.message("/viz/beat", int(f["beat_count"])),
                oscenc.message("/viz/downbeat", int(f["downbeat_count"])),
                oscenc.message("/viz/chord", str(f["chord"])),
                oscenc.message("/viz/chord_conf", float(f["chord_conf"])),
                oscenc.message("/viz/key", str(f["key"])),
                oscenc.message("/viz/bpm", float(f["bpm"] or 0.0)),
                oscenc.message("/viz/centroid", float(f["centroid"])),
                oscenc.message("/viz/flux", float(f["flux"])),
                oscenc.message("/viz/flatness", float(f["flatness"])),
                oscenc.message("/viz/arousal", float(f["arousal"])),
                oscenc.message("/viz/valence", float(f["valence"])),
            ]
            try:
                self.osc_sock.sendto(oscenc.bundle(msgs), ("127.0.0.1", self.osc_port))
            except OSError:
                self.osc_sock = None


# ----------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    hub = None
    osc_port = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        # Decode URL-escaped filenames (e.g. spaces in local demo track names).
        path = unquote(self.path.split("?")[0])
        if path in ("/", "/index.html"):
            return self._serve_file(os.path.join(VIS_DIR, "index.html"), "text/html; charset=utf-8")
        if path in ("/2d", "/2d.html"):
            return self._serve_file(os.path.join(VIS_DIR, "2d.html"), "text/html; charset=utf-8")
        if path in ("/3d", "/3d.html"):
            return self._serve_file(os.path.join(VIS_DIR, "3d.html"), "text/html; charset=utf-8")
        if path == "/stream":
            return self._stream()
        if path == "/api/state":
            a = self.hub.analyzer
            with self.hub.lock:
                chords = list(self.hub.chords)
            return self._send(200, json.dumps({
                "uptime_s": round(time.time() - self.hub.started, 2),
                "frames": self.hub.frames,
                "chord": a.ai["chord"], "key": a.ai["key"], "bpm": a.bpm,
                "beats": a.beat_count, "downbeats": a.downbeat_count,
                "chords": chords[-60:],
            }))
        if path == "/api/chords":
            with self.hub.lock:
                chords = list(self.hub.chords)
            return self._send(200, json.dumps(chords))
        if path == "/health":
            return self._send(200, json.dumps({"ok": True}))
        # static files: /demo/* from docs/demo, else from visualizer/
        if path.startswith("/demo/"):
            rel = path[len("/demo/"):]
            base = os.path.join(ROOT, "docs", "demo")
            return self._serve_static(base, rel)
        rel = path.lstrip("/")
        return self._serve_static(VIS_DIR, rel)

    def _serve_file(self, path, ctype):
        if not os.path.exists(path):
            return self._send(404, json.dumps({"error": "missing visualizer"}))
        with open(path, "rb") as f:
            self._send(200, f.read(), ctype)

    def _serve_static(self, base, rel):
        # prevent path traversal
        target = os.path.normpath(os.path.join(base, rel))
        if not target.startswith(os.path.normpath(base)):
            return self._send(403, json.dumps({"error": "forbidden"}))
        if not os.path.isfile(target):
            return self._send(404, json.dumps({"error": "not found"}))
        ctype = "application/octet-stream"
        if target.endswith(".html"): ctype = "text/html; charset=utf-8"
        elif target.endswith(".js"): ctype = "text/javascript; charset=utf-8"
        elif target.endswith(".css"): ctype = "text/css; charset=utf-8"
        elif target.endswith(".json"): ctype = "application/json; charset=utf-8"
        elif target.endswith(".wav"): ctype = "audio/wav"
        elif target.endswith(".mp3"): ctype = "audio/mpeg"
        elif target.endswith(".mp4"): ctype = "video/mp4"
        elif target.endswith(".m4a"): ctype = "audio/mp4"
        elif target.endswith(".webm"): ctype = "video/webm"
        elif target.endswith(".png"): ctype = "image/png"
        with open(target, "rb") as f:
            self._send(200, f.read(), ctype)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        sock = self.connection
        sock.settimeout(None)
        try:
            while True:
                try:
                    frame = self.hub.q.get(timeout=5.0)
                except queue.Empty:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(("data: " + json.dumps(frame) + "\n\n").encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", help="audio file to analyse (wav/mp3/flac/...)")
    ap.add_argument("--mic", action="store_true", help="capture live audio input")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--osc-port", type=int, default=None, help="also send OSC to UDP port")
    ap.add_argument("--no-ai", action="store_true", help="disable the MuSTream AI layer")
    ap.add_argument("--record", default=None, help="write the control stream to a JSONL file")
    args = ap.parse_args()

    if not args.audio and not args.mic:
        ap.error("give --audio FILE or --mic")

    hub = Hub(use_ai=not args.no_ai, osc_port=args.osc_port)
    Handler.hub = hub

    src = AudioSource(path=args.audio, mic=args.mic, loop=args.loop)
    rec = open(args.record, "w") if args.record else None

    def pump():
        while True:
            blk = src.read_block()
            if blk is None:
                break
            for f in hub.analyzer.push(blk):
                hub.publish([f])
                if rec:
                    rec.write(json.dumps(f) + "\n")
        time.sleep(0.2)

    t = threading.Thread(target=pump, daemon=True)
    t.start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"AI visualizer  ->  http://{args.host}:{args.port}")
    if args.osc_port:
        print(f"OSC out        ->  udp://127.0.0.1:{args.osc_port}")
    print(f"AI layer       ->  {'ON (MuSTream 26M)' if not args.no_ai else 'OFF (DSP only)'}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if rec:
            rec.close()
        src.close()


if __name__ == "__main__":
    main()
