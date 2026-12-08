"""Fuse DSP + MuSTream into a 60 Hz stream of visual control frames.

Two clocks, deliberately:
  FAST clock  60 Hz  - DSP frame features (energy, flux, centroid, chroma)
                      latency ~17 ms  -> keeps visuals locked to the beat
  SLOW clock  5 Hz   - AI semantic state (chord, key, tempo, mood proxies)
                      latency ~200 ms -> drives meaning, colour, structure

Semantic outputs are temporally smoothed: raw per-chunk key/chord predictions
flicker, which would make the visuals strobe for no musical reason.
"""
import numpy as np

from dsp import RealtimeDSP, FRAME_RATE
from mustream import MuSTream

BEAT_RATE = 75.0
CHUNK_SEC = 0.2


class Analyzer:
    def __init__(self, sr=24000, use_ai=True, smooth=3):
        self.sr = sr
        self.dsp = RealtimeDSP(sr=sr)
        self.ms = MuSTream() if use_ai else None
        self.t = 0.0
        self.audio_pos = 0.0
        self.ai = {"chord": None, "chord_conf": 0.0, "key": None, "key_conf": 0.0,
                   "beat": 0.0, "downbeat": 0.0}
        self.beat_hist = np.zeros(0)
        self.down_hist = np.zeros(0)
        self.beat_idx = 0            # index into the 75 Hz series
        self.prev_beat = 0.0
        self.prev_down = 0.0
        self.beat_pulse = 0.0
        self.down_pulse = 0.0
        self.beat_count = 0
        self.downbeat_count = 0
        self.pending_events = []
        self.chord_smooth = None
        self.key_votes = {}
        self.bpm = None
        self.smooth = smooth
        self.chroma_smooth = np.zeros(12)
        self.rms_long = 0.0

    # ------------------------------------------------------------------
    def _semantic(self, res):
        """Update smoothed chord / key / beat state from one 0.2 s chunk."""
        if res.get("chord"):
            chord, conf = res["chord"], res["chord_conf"]
            if self.chord_smooth is None or chord != self.chord_smooth[0]:
                self.chord_smooth = (chord, conf)
            else:
                c0, cf0 = self.chord_smooth
                self.chord_smooth = (c0, cf0 * 0.75 + conf * 0.25)
            self.ai["chord"] = self.chord_smooth[0]
            self.ai["chord_conf"] = float(self.chord_smooth[1])
            self.ai["key_raw"] = res.get("key")
            self.ai["key_conf_raw"] = res.get("key_conf", 0.0)

        key = res.get("key")
        if key:
            self.key_votes[key] = self.key_votes.get(key, 0.0) + res.get("key_conf", 0.0)
            if len(self.key_votes) > 4:
                for k in sorted(self.key_votes, key=self.key_votes.get)[:-2]:
                    self.key_votes.pop(k, None)
            best = max(self.key_votes.items(), key=lambda kv: kv[1])
            self.ai["key"] = best[0]
            self.ai["key_conf"] = float(min(1.0, best[1]))

        # beat / downbeat from the full 75 Hz activation series
        bp = res.get("beat_probs")
        if bp is not None:
            beat_col, down_col = bp[:, 0], bp[:, 1]
            hist = list(self.beat_hist[-int(BEAT_RATE * 4):])
            p98 = float(np.percentile(hist, 98)) if len(hist) > 60 else 0.9
            thr_b = max(0.22, 0.55 * p98)
            dhist = list(self.down_hist[-int(BEAT_RATE * 4):])
            p98d = float(np.percentile(dhist, 98)) if len(dhist) > 60 else 0.9
            thr_d = max(0.18, 0.55 * p98d)
            for k in range(len(beat_col)):
                b, d = float(beat_col[k]), float(down_col[k])
                t_audio = (self.beat_idx + k) / BEAT_RATE - CHUNK_SEC
                if b > thr_b and self.prev_beat <= thr_b:
                    self.beat_count += 1
                    self.pending_events.append({"type": "beat", "t": round(t_audio, 3)})
                if d > thr_d and self.prev_down <= thr_d:
                    self.downbeat_count += 1
                    self.pending_events.append({"type": "downbeat", "t": round(t_audio, 3)})
                self.prev_beat, self.prev_down = b, d
            self.beat_idx += len(beat_col)
            self.beat_hist = np.append(self.beat_hist, beat_col)[-int(BEAT_RATE * 20):]
            self.down_hist = np.append(self.down_hist, down_col)[-int(BEAT_RATE * 20):]
            self.ai["beat"] = float(beat_col[-1])
            self.ai["downbeat"] = float(down_col[-1])

    def _tempo(self):
        if len(self.beat_hist) < BEAT_RATE * 4:
            return self.bpm
        x = self.beat_hist[-int(BEAT_RATE * 12):]
        x = x - x.mean()
        ac = np.correlate(x, x, mode="full")[len(x) - 1:]
        if ac[0] <= 0:
            return self.bpm
        ac = ac / ac[0]
        lo, hi = int(BEAT_RATE * 60 / 200), int(BEAT_RATE * 60 / 60)
        lag = lo + int(np.argmax(ac[lo:hi]))
        bpm = 60.0 * BEAT_RATE / lag
        self.bpm = self.bpm * 0.8 + bpm * 0.2 if self.bpm else bpm
        return self.bpm

    # ------------------------------------------------------------------
    def push(self, samples):
        """Feed audio; return a list of control frames (one per 60 Hz frame)."""
        if self.ms is not None:
            self._semantic(self.ms.push(samples))
        frames = []
        for fr in self.dsp.push(samples):
            self.t += 1.0 / FRAME_RATE
            self.audio_pos += 1.0 / FRAME_RATE
            self.beat_pulse *= 0.86
            self.down_pulse *= 0.88
            self.chroma_smooth = 0.7 * self.chroma_smooth + 0.3 * fr["chroma"]
            self._tempo()

            evs = [e for e in self.pending_events
                   if self.t - 1.0 / FRAME_RATE <= e["t"] < self.t]
            self.pending_events = [e for e in self.pending_events if e["t"] >= self.t]
            for e in evs:
                if e["type"] == "beat":
                    self.beat_pulse = 1.0
                else:
                    self.down_pulse = 1.0
                    self.beat_pulse = 1.0

            self.rms_long = self.rms_long * 0.995 + fr["rms"] * 0.005
            chord = self.ai["chord"] or "?"
            quality = "maj" if chord.endswith(":maj") else ("min" if chord.endswith(":min") else "x")
            arousal = float(np.clip(fr["flux"] * 9.0 + self.ai["beat"] * 0.35, 0, 1))
            valence = float(np.clip(0.5 + (0.45 if quality == "maj" else -0.45 if quality == "min" else 0.0)
                                    + 0.25 * (fr["centroid"] / 4000.0), 0, 1))
            frames.append({
                "t": round(self.t, 4),
                "rms": round(float(fr["rms"]), 5),
                "db": round(float(fr["db"]), 2),
                "centroid": round(float(fr["centroid"]), 1),
                "spread": round(float(fr["spread"]), 1),
                "flatness": round(float(fr["flatness"]), 5),
                "rolloff": round(float(fr["rolloff"]), 1),
                "flux": round(float(fr["flux"]), 5),
                "chroma": [round(float(x), 4) for x in self.chroma_smooth],
                "mfcc": [round(float(x), 3) for x in fr["mfcc"]],
                "chord": chord,
                "chord_conf": round(float(self.ai["chord_conf"]), 3),
                "key": self.ai["key"],
                "key_conf": round(float(self.ai["key_conf"]), 3),
                "bpm": round(self.bpm, 1) if self.bpm else None,
                "beat": round(float(self.beat_pulse), 3),
                "beat_act": round(float(self.ai["beat"]), 3),
                "downbeat": round(float(self.down_pulse), 3),
                "beat_count": self.beat_count,
                "downbeat_count": self.downbeat_count,
                "arousal": round(arousal, 3),
                "valence": round(valence, 3),
                "intensity": round(float(np.clip(self.rms_long * 6.0, 0, 1)), 3),
                "events": evs,
            })
        return frames
