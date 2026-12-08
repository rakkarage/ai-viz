"""Score the streaming AI stack against ground truth + measure latency.

Metrics
  chord frame accuracy   vs ground-truth chord per 0.5 s
  beat F1 / precision    onset tolerance +/- 70 ms
  downbeat F1            4-beat period
  tempo error            BPM vs truth
  key correctness
  latency                wall-clock per 0.2 s chunk (CPU) + algorithmic lag
"""
import json
import os
import sys
import time
import wave
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mustream import MuSTream, CHUNK          # noqa: E402
from dsp import RealtimeDSP                   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BEAT_RATE = 75.0
TOL = 0.070


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    return data, sr


def peak_pick(x, thr):
    """Local maxima above threshold (series is smoothed, so use neighbours, not levels)."""
    pk = []
    for i in range(len(x)):
        left = x[i - 1] if i > 0 else -1.0
        right = x[i + 1] if i < len(x) - 1 else -1.0
        if x[i] > thr and x[i] >= left and x[i] >= right and x[i] > 0:
            pk.append(i)
    return pk


def _f1(tp, n_pred, n_true):
    if not n_pred or not n_true:
        return 0.0
    p, r = tp / n_pred, tp / n_true
    return 2 * p * r / (p + r) if (p + r) else 0.0


def match(pred_t, truth_t, tol=TOL):
    used = set()
    hits = []
    for p in pred_t:
        best, bi = 1e9, -1
        for i, g in enumerate(truth_t):
            if i in used:
                continue
            d = abs(g - p)
            if d < best:
                best, bi = d, i
        if bi >= 0 and best <= tol:
            used.add(bi)
            hits.append((p, truth_t[bi], p - truth_t[bi]))
    return hits


def evaluate(wav, truth_path, label=""):
    audio, sr = read_wav(wav)
    truth = json.load(open(truth_path))
    ms = MuSTream()
    dsp = RealtimeDSP(sr=sr)

    times, chord_names, chord_probs, key_names, key_probs = [], [], [], [], []
    infer_ms, cpu_times = [], []
    i, t = 0, 0.0
    flux_series, rms_series, centroid_series, chroma_series = [], [], [], []
    while i + CHUNK <= len(audio):
        blk = audio[i:i + CHUNK]
        t0 = time.perf_counter()
        res = ms.push(blk)
        infer_ms.append((time.perf_counter() - t0) * 1000.0)
        for fr in dsp.push(blk):
            flux_series.append(fr["flux"])
            rms_series.append(fr["rms"])
            centroid_series.append(fr["centroid"])
            chroma_series.append(fr["chroma"])
        if res.get("chord"):
            times.append(t)
            chord_names.append(res["chord"])
            chord_probs.append(res["chord_conf"])
            key_names.append(res["key"])
            key_probs.append(res["key_conf"])
        i += CHUNK
        t += CHUNK / sr

    # ---------------- chords ----------------
    truth_by_t = [(b["t"], b["chord"]) for b in truth["bars"]]
    correct = total = 0
    for tt, cn in zip(times, chord_names):
        want = None
        for bt, bc in truth_by_t:
            if bt <= tt < bt + 2.0:
                want = bc
                break
        if want is None:
            continue
        total += 1
        root = cn.split(":")[0]
        wroot = want.split(":")[0]
        if root == wroot:
            correct += 1
    chord_acc = correct / total if total else 0.0

    # ---------------- beats ----------------
    bf = np.array(ms.beat_frames)
    beat_act, down_act = bf[:, 0], bf[:, 1]
    thr = float(np.percentile(beat_act, 99.5)) * 0.45
    thr = max(thr, 0.25)
    beat_idx = peak_pick(beat_act, thr)
    pred_beats = [i / BEAT_RATE for i in beat_idx]
    truth_beats = truth["beat_times"]
    hits = match(pred_beats, truth_beats)
    tp = len(hits)
    prec = tp / len(pred_beats) if pred_beats else 0.0
    rec = tp / len(truth_beats) if truth_beats else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    lag = float(np.median([h[2] for h in hits])) if hits else None

    # downbeats (every 4 beats)
    dthr = max(float(np.percentile(down_act, 99.5)) * 0.45, 0.25)
    d_idx = peak_pick(down_act, dthr)
    pred_down = [i / BEAT_RATE for i in d_idx]
    truth_down = truth_beats[::4]
    dhits = match(pred_down, truth_down)
    df1 = _f1(len(dhits), len(pred_down), len(truth_down))

    # ---------------- tempo ----------------
    x = beat_act - beat_act.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    if ac[0] > 0:
        ac = ac / ac[0]
    # beat period in frames: 75 frames/s * 60 s/min / BPM
    lo, hi = int(BEAT_RATE * 60 / 200), int(BEAT_RATE * 60 / 60)
    lag_b = lo + int(np.argmax(ac[lo:hi])) if hi > lo else 0
    est_bpm = 60.0 * BEAT_RATE / lag_b if lag_b else None

    infer_ms = np.array(infer_ms)
    report = {
        "label": label or os.path.basename(wav),
        "duration_s": round(len(audio) / sr, 2),
        "ground_truth": {"bpm": truth["bpm"], "key": truth["key"],
                         "chords": [b["chord"] for b in truth["bars"]][:4]},
        "accuracy": {
            "chord_root_frame_accuracy": round(chord_acc, 3),
            "beat_f1": round(f1, 3),
            "beat_precision": round(prec, 3),
            "beat_recall": round(rec, 3),
            "downbeat_f1": round(df1, 3),
            "key_detected": key_names[-1] if key_names else None,
            "key_correct": (key_names[-1] == truth["key"]) if key_names else False,
            "bpm_estimated": round(est_bpm, 1) if est_bpm else None,
            "bpm_error": round(abs(est_bpm - truth["bpm"]), 2) if est_bpm else None,
        },
        "latency": {
            "inference_ms_mean": round(float(infer_ms.mean()), 2),
            "inference_ms_p95": round(float(np.percentile(infer_ms, 95)), 2),
            "inference_ms_max": round(float(infer_ms.max()), 2),
            "realtime_factor_x": round((len(audio) / sr) / (infer_ms.sum() / 1000.0), 2),
            "algorithmic_latency_ms": 200,
            "measured_beat_lag_ms": round(lag * 1000.0, 1) if lag is not None else None,
        },
        "senses": {
            "chord_classes": 121,
            "key_classes": 24,
            "beat_rate_hz": BEAT_RATE,
            "dsp_frame_rate_hz": 60.0,
            "dsp_features": ["rms", "spectral_centroid", "spectral_spread", "spectral_flatness",
                              "spectral_rolloff", "spectral_flux", "chroma12", "mfcc13"],
        },
    }
    return report


if __name__ == "__main__":
    wav = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "audio", "test_track.wav")
    tp = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "audio", "test_track_truth.json")
    rep = evaluate(wav, tp)
    print(json.dumps(rep, indent=2))
    outp = os.path.join(ROOT, "bench_report.json")
    json.dump(rep, open(outp, "w"), indent=2)
    print("\nwrote", outp)
