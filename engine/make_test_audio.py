"""Synthesise a test track with known ground truth.

C major, 120 BPM, 4/4, 16 bars, progression C - Am - F - G.
Writes a 24 kHz mono WAV plus a JSON ground-truth file.
"""
import json
import os
import wave
import numpy as np

SR = 24000


def _adsr(n, a=0.01, d=0.08, s=0.7, r=0.2):
    env = np.zeros(n)
    an = max(1, int(a * SR))
    dn = max(1, int(d * SR))
    rn = max(1, int(r * SR))
    env[:an] = np.linspace(0, 1, an)
    if dn < n:
        env[an:an + dn] = np.linspace(1, s, dn)
        env[an + dn:n - rn] = s
    env[max(0, n - rn):] = np.linspace(s, 0, min(rn, n))
    return env


def _saw(freq, n, sr=SR, harmonics=6):
    t = np.arange(n) / sr
    ph = 2 * np.pi * freq * t
    return sum(np.sin(ph * k) / k for k in range(1, harmonics + 1))


def _note(freq, dur, amp=0.25, atk=0.02, rel=0.3, dec=0.1, sus=0.6):
    n = int(dur * SR)
    t = np.arange(n) / SR
    v = _saw(freq, n) + 0.5 * np.sin(2 * np.pi * freq * 2 * t)
    return amp * v * _adsr(n, atk, dec, sus, rel)


def _kick(dur=0.2):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = 130 * np.exp(-t * 26) + 45
    return 0.7 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 10)


def _snare(dur=0.18):
    n = int(dur * SR)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n)
    noise = np.convolve(noise, np.ones(140) / 140, mode="same")
    body = 0.3 * np.sin(2 * np.pi * 190 * np.arange(n) / SR)
    return (0.5 * noise + body) * np.exp(-np.arange(n) / SR * 24)


def _hat(dur=0.05):
    n = int(dur * SR)
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(n)
    noise = noise - np.convolve(noise, np.ones(220) / 220, mode="same")
    return 0.16 * noise * np.exp(-np.arange(n) / SR * 70)


def build(path, gt_path=None, bpm=120, bars=16, sr=SR):
    beat = 60.0 / bpm
    bar = beat * 4
    total = bar * bars
    n = int(total * sr)
    out = np.zeros(n)
    truth = {"bpm": bpm, "key": "C major", "bars": [], "beats": [], "beat_times": []}

    prog = [("C:maj", [48, 52, 55, 60]), ("A:min", [57, 60, 64, 69]),
            ("F:maj", [53, 57, 60, 65]), ("G:maj", [55, 59, 62, 67])]

    midi_hz = lambda m: 440.0 * 2 ** ((m - 69) / 12.0)

    for b in range(bars):
        name, notes = prog[b % len(prog)]
        start = int(b * bar * sr)
        truth["bars"].append({"bar": b, "t": round(b * bar, 3), "chord": name})
        # sustained pad across the bar so harmony is continuous
        pad_len = int(bar * sr)
        pad = np.zeros(pad_len)
        for m in notes:
            seg = _note(midi_hz(m), bar, 0.085, atk=0.06, dec=0.25, sus=0.75, rel=0.35)
            pad[:len(seg)] += seg[:pad_len]
        out[start:start + len(pad)] += pad
        # bass root on beats 1 and 3
        for k in (0, 2):
            t0 = start + int(k * beat * sr)
            seg = _note(midi_hz(notes[0] - 12), beat * 0.8, 0.30, atk=0.01, dec=0.12, sus=0.55, rel=0.25)
            seg = seg[:len(out) - t0]
            out[t0:t0 + len(seg)] += seg
        # drums: kick 1 & 3, snare 2 & 4, hats on 8ths
        for k in range(4):
            t0 = start + int(k * beat * sr)
            truth["beats"].append({"beat": b * 4 + k, "t": round((b * 4 + k) * beat, 3),
                                   "kind": "kick" if k in (0, 2) else "snare"})
            seg = _kick() if k in (0, 2) else _snare()
            out[t0:t0 + len(seg)] += seg
            for h in (0.0, 0.5):
                ht0 = t0 + int(h * beat * sr)
                seg = _hat()
                out[ht0:ht0 + len(seg)] += seg
    truth["beat_times"] = [b["t"] for b in truth["beats"]]
    out = np.tanh(out * 0.85) * 0.92
    pcm = (out * 32767).astype("<i2")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    if gt_path:
        json.dump(truth, open(gt_path, "w"), indent=1)
    return truth


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    t = build(os.path.join(root, "audio", "test_track.wav"),
              os.path.join(root, "audio", "test_track_truth.json"))
    print("wrote test track:", len(t["bars"]), "bars,", len(t["beats"]), "beats,",
          t["bpm"], "BPM, key", t["key"])
