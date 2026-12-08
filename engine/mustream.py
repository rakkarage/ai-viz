"""Streaming wrapper around Yamaha's MuSTream ONNX models.

MuSTream (yamaha-research/MuSTream) is a *causal* distillation of MERT:
a 25M-param streaming backbone that consumes 0.2 s of 24 kHz audio at a
time and keeps a KV cache, so it never needs to look ahead.

Three task probes ride on top of the shared backbone:
  chord  -> 121 classes (maj/min/7/maj7/min7/sus4/dim/dim7/hdim7/aug/N)
  key    -> 24 classes (12 major + 12 minor)
  beat   -> 2 channels (beat / downbeat) at 75 Hz

This is the "AI that can keep up with the music" — it is the same network
family the model authors run on a phone CPU in real time.
"""
import json
import os
import numpy as np
import onnxruntime as ort

CHUNK = 4800          # 0.2 s @ 24 kHz
LABEL_RATE = 15.0     # chord/key label rate (Hz)
FRAME_RATE = 75.0     # beat label rate (Hz)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


def _sess(path):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 0
    return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])


class MuSTream:
    def __init__(self, model_dir=MODEL_DIR, size="26M", variant="r0"):
        self.model_dir = model_dir
        bb = os.path.join(model_dir, f"backbone_{size}_{variant}.onnx")
        self.chord_cfg = json.load(open(os.path.join(model_dir, f"chord_{size}_{variant}.json")))
        self.key_cfg = json.load(open(os.path.join(model_dir, f"key_{size}_{variant}.json")))
        self.beat_cfg = json.load(open(os.path.join(model_dir, f"beat_{size}_{variant}.json")))
        self.backbone = _sess(bb)
        self.chord = _sess(os.path.join(model_dir, f"chord_{size}_{variant}.onnx"))
        self.key = _sess(os.path.join(model_dir, f"key_{size}_{variant}.onnx"))
        try:
            self.beat = _sess(os.path.join(model_dir, f"beat_{size}_{variant}.onnx"))
        except Exception:
            self.beat = None
        self.chord_labels = self.chord_cfg["chord_labels"]
        self.key_labels = self.key_cfg["key_labels"]
        self.reset()

    def reset(self):
        self.offset = 0
        self.k_cache = np.zeros((12, 1, 8, 750, 54), dtype=np.float32)
        self.v_cache = np.zeros((12, 1, 8, 750, 54), dtype=np.float32)
        self.conv = [np.zeros((1, 1, 5), dtype=np.float32)] + [
            np.zeros((1, 256, 1), dtype=np.float32) for _ in range(4)]
        self.chord_h = np.zeros((2, 1, 256), dtype=np.float32)
        self.chord_c = np.zeros((2, 1, 256), dtype=np.float32)
        self.crf_score = np.zeros((1, 121), dtype=np.float32)
        self.crf_started = np.zeros((1,), dtype=np.int64)
        self.key_h = np.zeros((2, 1, 256), dtype=np.float32)
        self.key_c = np.zeros((2, 1, 256), dtype=np.float32)
        self.beat_h = np.zeros((2, 1, 256), dtype=np.float32)
        self.beat_c = np.zeros((2, 1, 256), dtype=np.float32)
        self.beat_frames = []   # beat activations (75 Hz), absolute time base
        self.beat_frame_index = 0

    # ------------------------------------------------------------------
    def push(self, audio):
        """Push >= CHUNK samples. Returns dict of newest semantic results."""
        audio = np.asarray(audio, dtype=np.float32).reshape(1, -1)
        n = audio.shape[1]
        out = {"chord": None, "chord_conf": 0.0, "key": None, "key_conf": 0.0,
               "beat": 0.0, "downbeat": 0.0, "beats": [], "chunk_frames": 0}
        while n >= CHUNK:
            blk = audio[:, :CHUNK]
            audio = audio[:, CHUNK:]
            n -= CHUNK
            res = self._chunk(blk)
            if res:
                out = res
        return out

    def _chunk(self, blk):
        feeds = {
            "audio": blk.astype(np.float32),
            "offset": np.array([self.offset], dtype=np.int64),
            "k_cache": self.k_cache,
            "v_cache": self.v_cache,
            "conv_state_0": self.conv[0],
            "conv_state_1": self.conv[1],
            "conv_state_2": self.conv[2],
            "conv_state_3": self.conv[3],
            "conv_state_4": self.conv[4],
        }
        bb_out = self.backbone.run(None, feeds)
        bb = {o.name: v for o, v in zip(self.backbone.get_outputs(), bb_out)}
        feats = bb["hidden_states"]
        self.k_cache = bb["k_cache_out"]
        self.v_cache = bb["v_cache_out"]
        self.conv = [bb["conv_state_0_out"], bb["conv_state_1_out"], bb["conv_state_2_out"],
                     bb["conv_state_3_out"], bb["conv_state_4_out"]]
        self.offset += CHUNK // 320   # offset counts HOP frames (320 samples), not samples

        res = {"chunk_frames": feats.shape[2]}

        # ---- chord probe (121 classes)
        c_out = self.chord.run(None, {
            "features": feats, "h0": self.chord_h, "c0": self.chord_c,
            "crf_score": self.crf_score, "crf_started": self.crf_started})
        c = {o.name: v for o, v in zip(self.chord.get_outputs(), c_out)}
        self.chord_h, self.chord_c = c["h_out"], c["c_out"]
        self.crf_score, self.crf_started = c["crf_score_out"], c["crf_started_out"]
        tags = c["tags"][0]
        valid = c["tags_valid"][0]
        # the probe already emits log-probs (emission_mode = logprobs)
        logprobs = c["logits"][0]
        probs = np.exp(logprobs - logprobs.max(axis=-1, keepdims=True))
        probs = probs / probs.sum(axis=-1, keepdims=True)
        # trust the most recent frame the decoder marked valid
        vidx = int(np.max(np.nonzero(valid)[0])) if np.any(valid > 0) else probs.shape[0] - 1
        idx = int(tags[vidx]) if valid[vidx] > 0 else int(np.argmax(probs[vidx]))
        res["chord"] = self.chord_labels[idx]
        res["chord_conf"] = float(probs[vidx, idx])
        res["chord_probs"] = probs[vidx]
        res["chord_logprobs"] = logprobs[vidx]

        # ---- key probe (24 classes)
        k_out = self.key.run(None, {"features": feats, "h0": self.key_h, "c0": self.key_c})
        k = {o.name: v for o, v in zip(self.key.get_outputs(), k_out)}
        self.key_h, self.key_c = k["h_out"], k["c_out"]
        klogits = k["logits"][0][-1]
        kprobs = np.exp(klogits - klogits.max())
        kprobs = kprobs / kprobs.sum()
        kidx = int(np.argmax(kprobs))
        res["key"] = self.key_labels[kidx]
        res["key_conf"] = float(kprobs[kidx])
        res["key_probs"] = kprobs

        # ---- beat probe (2 channels @ 75 Hz)
        if self.beat is not None:
            b_out = self.beat.run(None, {"features": feats, "h0": self.beat_h, "c0": self.beat_c})
            b = {o.name: v for o, v in zip(self.beat.get_outputs(), b_out)}
            self.beat_h, self.beat_c = b["h_out"], b["c_out"]
            blogits = b["logits"][0]
            bprobs = 1.0 / (1.0 + np.exp(-blogits))
            self.beat_frames.extend(bprobs.tolist())
            self.beat_frame_index += bprobs.shape[0]
            res["beat"] = float(bprobs[-1, 0])
            res["downbeat"] = float(bprobs[-1, 1])
            res["beat_probs"] = bprobs
        return res
