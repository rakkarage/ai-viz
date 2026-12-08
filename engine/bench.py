"""Run the full real-time stack over an audio file and report accuracy + latency.

Simulates live streaming: audio is fed in 0.2 s chunks, exactly as a live
capture would deliver it.
"""
import json
import os
import sys
import time
import wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mustream import MuSTream, CHUNK          # noqa: E402
from dsp import RealtimeDSP, FRAME_RATE       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return data, sr


def run(path, verbose=True):
    audio, sr = read_wav(path)
    ms = MuSTream()
    dsp = RealtimeDSP(sr=sr)

    infer_times, chunk_wall = [], []
    chords, keys, beat_log = [], [], []
    t_audio = 0.0
    i = 0
    while i + CHUNK <= len(audio):
        blk = audio[i:i + CHUNK]
        t0 = time.perf_counter()
        res = ms.push(blk)
        dt = time.perf_counter() - t0
        infer_times.append(dt)
        chunk_wall.append(t0)
        if res.get("chord"):
            chords.append((t_audio, res["chord"], res["chord_conf"]))
        if res.get("key"):
            keys.append((t_audio, res["key"], res["key_conf"]))
        if res.get("beat") is not None:
            beat_log.append((t_audio, res["beat"], res["downbeat"]))
        dsp.push(blk)
        i += CHUNK
        t_audio += CHUNK / sr

    # ---- BPM from beat probe activations -------------------------------
    acts = np.array([b for _, b, _ in beat_log]) if beat_log else np.zeros(0)
    downs = np.array([d for _, _, d in beat_log]) if beat_log else np.zeros(0)
    bpm = None
    if len(acts) > 100:
        x = acts - acts.mean()
        ac = np.correlate(x, x, mode="full")[len(x) - 1:]
        ac /= (ac[0] + 1e-9)
        lo, hi = int(75 / 200 * FRAME_RATE), int(75 / 60 * FRAME_RATE)  # 60-200 BPM @ 75 Hz
        lag = lo + int(np.argmax(ac[lo:hi]))
        bpm = 60.0 * 75.0 / lag

    infer_times = np.array(infer_times) * 1000.0
    out = {
        "file": os.path.basename(path),
        "duration_s": round(len(audio) / sr, 2),
        "chunks": len(infer_times),
        "inference_ms_mean": round(float(infer_times.mean()), 2),
        "inference_ms_p95": round(float(np.percentile(infer_times, 95)), 2),
        "inference_ms_max": round(float(infer_times.max()), 2),
        "realtime_factor": round(len(audio) / sr / (infer_times.sum() / 1000.0), 1),
        "algorithmic_latency_ms": 200,
        "estimated_bpm": round(bpm, 1) if bpm else None,
        "final_key": keys[-1][1] if keys else None,
        "key_conf": round(keys[-1][2], 3) if keys else None,
        "chord_timeline": [(round(t, 2), c, round(p, 2)) for t, c, p in chords],
        "beat_peak_count": int(np.sum(acts > 0.5)),
        "downbeat_peak_count": int(np.sum(downs > 0.5)),
    }
    return out, ms, chords, keys, beat_log


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "audio", "test_track.wav")
    out, ms, chords, keys, beat_log = run(path)
    print(json.dumps({k: v for k, v in out.items() if k != "chord_timeline"}, indent=2))
    print("\nchord timeline (t, chord, conf):")
    for row in out["chord_timeline"]:
        print("  ", row)
