"""Realtime audio features — numpy only, no librosa needed.

Frame rate: 60 Hz (hop 400 samples @ 24 kHz). Window: 1024 samples (42.7 ms).
Everything here is causal: a frame only ever looks at the past.
"""
import numpy as np

SR = 24000
N_FFT = 1024
HOP = 400
FRAME_RATE = SR / HOP  # 60.0

_WIN = np.hanning(N_FFT).astype(np.float64)

# frequency -> pitch class weight matrix (12 bins), precomputed
_f = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_midi = 69.0 + 12.0 * np.log2(np.maximum(_f, 1e-6) / 440.0)
_pc = np.round(_midi).astype(int)
_chroma_map = np.zeros((12, len(_f)))
for i, p in enumerate(_pc):
    _chroma_map[p % 12, i] = 1.0
# widen each pitch class a little so tuning error still lands in the right bin
_chroma_map = _chroma_map + 0.25 * np.roll(_chroma_map, 1, axis=0) + 0.25 * np.roll(_chroma_map, -1, axis=0)
_chroma_map[:, _f < 55] = 0.0  # ignore sub-bass rumble

# 26-band mel filterbank for MFCC
def _mel_filterbank(n_mels=26, n_fft=N_FFT, sr=SR, fmin=30.0, fmax=11000.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    freqs = mel2hz(mels)
    bins = np.floor((n_fft + 1) * freqs / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(n_mels):
        l, c, r = bins[m], bins[m + 1], bins[m + 2]
        if c == l:
            c = l + 1
        if r == c:
            r = c + 1
        if r >= fb.shape[1]:
            r = fb.shape[1] - 1
        if c >= r:
            continue
        fb[m, l:c] = np.linspace(0, 1, c - l, endpoint=False)
        fb[m, c:r] = np.linspace(1, 0, r - c, endpoint=False)
    return fb


_FB = _mel_filterbank()

# DCT-II matrix for MFCC
_N_MFCC = 13
_DCT = np.zeros((_N_MFCC, _FB.shape[0]))
for k in range(_N_MFCC):
    for n in range(_FB.shape[0]):
        _DCT[k, n] = np.cos(np.pi * k * (n + 0.5) / _FB.shape[0])


class RealtimeDSP:
    """Causal frame-by-frame feature extractor."""

    def __init__(self, sr=SR):
        self.sr = sr
        self.buf = np.zeros(N_FFT, dtype=np.float64)
        self.prev_mag = None
        self.flux_hist = []
        self.rms_hist = []
        self.frame_index = 0

    def push(self, samples):
        """Feed samples, return a list of feature dicts (one per HOP)."""
        samples = np.asarray(samples, dtype=np.float64)
        out = []
        # keep the last N_FFT-HOP samples as carry-over
        n = len(samples)
        i = 0
        while i < n:
            take = min(HOP, n - i)
            self.buf = np.concatenate([self.buf[take:], samples[i:i + take]])
            i += take
            if take == HOP:
                out.append(self._frame())
        return out

    def _frame(self):
        spec = np.abs(np.fft.rfft(self.buf * _WIN))
        power = spec ** 2
        total = float(power.sum())
        rms = float(np.sqrt(np.mean(self.buf ** 2)))

        # spectral centroid / spread / flatness / rolloff
        if total > 1e-12:
            centroid = float((spec * _f).sum() / spec.sum())
            spread = float(np.sqrt(((spec * (_f - centroid) ** 2).sum()) / spec.sum()))
            flatness = float(np.exp(np.mean(np.log(power + 1e-12))) / (np.mean(power) + 1e-12))
        else:
            centroid, spread, flatness = 0.0, 0.0, 0.0
        cum = np.cumsum(spec)
        rolloff = float(_f[int(np.searchsorted(cum, 0.85 * cum[-1]))]) if cum[-1] > 0 else 0.0

        # spectral flux (positive differences) — onset strength
        if self.prev_mag is None:
            flux = 0.0
        else:
            diff = spec - self.prev_mag
            flux = float(np.sum(np.maximum(diff, 0.0)) / (spec.sum() + 1e-9))
        self.prev_mag = spec

        # chroma
        chroma = _chroma_map @ spec
        csum = chroma.sum()
        chroma = chroma / csum if csum > 1e-9 else chroma

        # MFCC
        mel = np.log(_FB @ power + 1e-10)
        mfcc = _DCT @ mel

        self.flux_hist.append(flux)
        self.rms_hist.append(rms)
        if len(self.flux_hist) > 512:
            self.flux_hist.pop(0)
        if len(self.rms_hist) > 512:
            self.rms_hist.pop(0)

        self.frame_index += 1
        return {
            "t": (self.frame_index - 1) / FRAME_RATE,
            "rms": rms,
            "db": float(20 * np.log10(rms + 1e-9)),
            "centroid": centroid,
            "spread": spread,
            "flatness": flatness,
            "rolloff": rolloff,
            "flux": flux,
            "chroma": chroma,
            "mfcc": mfcc,
        }
