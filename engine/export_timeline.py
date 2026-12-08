"""Export a precomputed AI-visualizer timeline for static/GitHub Pages playback.

Usage:
  .venv/bin/python engine/export_timeline.py \
      --audio audio/test_track.wav \
      --out docs/demo/timeline.json \
      --pretty

The output JSON contains the 60 Hz control frames produced by Analyzer plus a
chord summary. The static visualizer can play this back in sync with the audio
without any Python server.
"""
import argparse
import json
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyzer import Analyzer  # noqa: E402

SR = 24000
CHUNK = 4800


def read_wav_mono_24k(path):
    """Read a 16-bit mono 24k WAV as float32. For other formats, use ffmpeg."""
    with wave.open(path, "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != SR:
            raise ValueError("expected 16-bit mono 24 kHz WAV; use ffmpeg to convert or pass a .wav in that format")
        data = wf.readframes(wf.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def read_audio_24k(path):
    if path.lower().endswith(".wav"):
        try:
            return read_wav_mono_24k(path)
        except Exception:
            pass
    # fallback: ffmpeg
    import subprocess
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
           "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--pretty", action="store_true", help="indent JSON (larger file)")
    args = ap.parse_args()

    audio = read_audio_24k(args.audio)
    duration = len(audio) / SR
    print(f"audio: {args.audio}  ({duration:.2f}s, {len(audio)} samples @ {SR} Hz)")

    analyzer = Analyzer(use_ai=not args.no_ai)
    frames = []
    chords = []
    last_chord = None

    for i in range(0, len(audio), CHUNK):
        block = audio[i:i + CHUNK]
        if len(block) < CHUNK:
            # pad final block so the analyzer can emit its last frames
            pad = np.zeros(CHUNK, dtype=np.float32)
            pad[:len(block)] = block
            block = pad
        for f in analyzer.push(block):
            # keep only fields the visualizer uses (drops mfcc etc.) to keep the file small
            slim = {k: f[k] for k in (
                "t","rms","centroid","flatness","flux","chroma",
                "chord","chord_conf","key","bpm",
                "beat","downbeat","beat_count","downbeat_count",
                "arousal","valence",
            ) if k in f}
            frames.append(slim)
            if f.get("chord") != last_chord:
                last_chord = f.get("chord")
                chords.append({"t": f["t"], "chord": f["chord"], "conf": f.get("chord_conf", 0)})

    payload = {
        "meta": {
            "source": os.path.basename(args.audio),
            "duration_s": round(duration, 4),
            "fps": 60,
            "sr": SR,
            "frames": len(frames),
            "ai": not args.no_ai,
        },
        "chords": chords,
        "frames": frames,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        if args.pretty:
            json.dump(payload, f, indent=2)
        else:
            json.dump(payload, f, separators=(",", ":"))
    size = os.path.getsize(args.out)
    print(f"wrote {args.out}  ({len(frames)} frames, {len(chords)} chord changes, {size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
