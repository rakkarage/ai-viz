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


def read_audio_24k_stereo(path):
    """Return (mono, left, right) float32 arrays at SR. Falls back to mono duplicated."""
    import subprocess
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path,
           "-f", "s16le", "-ac", "2", "-ar", str(SR), "pipe:1"]
    try:
        raw = subprocess.check_output(cmd)
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if len(data) < 4:
            raise ValueError("empty")
        stereo = data.reshape(-1, 2)
        left, right = stereo[:, 0], stereo[:, 1]
        mono = 0.5 * (left + right)
        return mono, left, right
    except Exception:
        mono = read_audio_24k(path)
        return mono, mono.copy(), mono.copy()


def compute_extra_features(left, right, mono, sr=SR, fps=60):
    """Per-60Hz-frame stereo/band/tension features, aligned to analyzer frames."""
    hop = int(sr / fps)  # 400 samples at 24k/60
    n = max(len(mono), len(left), len(right))
    # Analyzer processes full 0.2s chunks, padding the final one. Match that
    # padded length so every exported analyzer frame also has these features.
    chunk = int(sr * 0.2)
    padded_n = int(np.ceil(n / chunk) * chunk)
    n_frames = padded_n // hop
    # pad
    def pad(x):
        if len(x) < padded_n: return np.pad(x, (0, padded_n-len(x)))
        return x[:padded_n]
    left, right, mono = pad(left), pad(right), pad(mono)

    # precompute band energies using simple FFT per frame
    win = np.hanning(hop * 2).astype(np.float32)
    freqs = np.fft.rfftfreq(hop * 2, 1.0 / sr)
    bass_mask = (freqs >= 20) & (freqs < 180)
    mid_mask = (freqs >= 180) & (freqs < 2500)
    high_mask = (freqs >= 2500) & (freqs < 8000)

    feats = []
    prev_spec = None
    tension_smooth = 0.0
    for i in range(n_frames):
        a = i * hop
        b = a + hop * 2
        seg_m = mono[a:b]
        seg_l = left[a:min(b, len(left))]
        seg_r = right[a:min(b, len(right))]
        if len(seg_m) < hop * 2:
            seg_m = np.pad(seg_m, (0, hop*2-len(seg_m)))
        if len(seg_l) < len(seg_m):
            seg_l = np.pad(seg_l, (0, len(seg_m)-len(seg_l)))
        if len(seg_r) < len(seg_m):
            seg_r = np.pad(seg_r, (0, len(seg_m)-len(seg_r)))

        # stereo
        l_rms = float(np.sqrt(np.mean(seg_l[:hop*2]**2) + 1e-12))
        r_rms = float(np.sqrt(np.mean(seg_r[:hop*2]**2) + 1e-12))
        pan = float((r_rms - l_rms) / (r_rms + l_rms + 1e-9))  # -1 left, +1 right
        width = float(1.0 - np.clip(np.mean(seg_l[:hop*2]*seg_r[:hop*2]) / ((l_rms*r_rms) + 1e-9), -1, 1))
        width = float(np.clip(width, 0, 1))

        # spectrum / bands
        spec = np.abs(np.fft.rfft(seg_m * win)).astype(np.float32)
        total = float(np.sum(spec) + 1e-9)
        bass = float(np.sum(spec[bass_mask]) / total)
        mid = float(np.sum(spec[mid_mask]) / total)
        high = float(np.sum(spec[high_mask]) / total)

        # onset/percussive proxy: positive spectral flux
        if prev_spec is not None:
            diff = spec - prev_spec
            flux = float(np.sum(diff[diff > 0]) / total)
        else:
            flux = 0.0
        prev_spec = spec

        # simple tension proxy (will be smoothed across frames too)
        rms = float(np.sqrt(np.mean(seg_m[:hop]**2)))
        tension = float(np.clip(rms*3.0 + flux*4.0 + high*0.5, 0, 1.5) / 1.5)
        tension_smooth = tension_smooth*0.92 + tension*0.08

        feats.append({
            "pan": round(pan, 4),
            "width": round(width, 4),
            "bass": round(bass, 4),
            "mid": round(mid, 4),
            "high": round(high, 4),
            "onset": round(min(1.0, flux*6.0), 4),
            "tension": round(float(tension_smooth), 4),
        })

    # light smoothing pass for pan/width
    for k in ("pan", "width", "bass", "mid", "high", "onset"):
        vals = np.array([f[k] for f in feats], dtype=np.float32)
        # moving average window 5
        if len(vals) > 5:
            kernel = np.ones(5, dtype=np.float32) / 5.0
            sm = np.convolve(vals, kernel, mode="same")
            for i, v in enumerate(sm):
                feats[i][k] = round(float(v), 4)
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-ai", action="store_true")
    ap.add_argument("--pretty", action="store_true", help="indent JSON (larger file)")
    args = ap.parse_args()

    mono, left, right = read_audio_24k_stereo(args.audio)
    duration = len(mono) / SR
    print(f"audio: {args.audio}  ({duration:.2f}s, {len(mono)} samples @ {SR} Hz)")

    print("computing stereo/band/tension features...")
    extra = compute_extra_features(left, right, mono, sr=SR, fps=60)

    analyzer = Analyzer(use_ai=not args.no_ai)
    frames = []
    chords = []
    last_chord = None

    for i in range(0, len(mono), CHUNK):
        block = mono[i:i + CHUNK]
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
            # merge stereo/band/tension features
            idx = len(frames)
            if idx < len(extra):
                slim.update(extra[idx])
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
            "version": 2,
            "fields": ["pan","width","bass","mid","high","onset","tension"],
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
