# ai-viz - a real-time AI music visualizer

The audio does not just drive this picture. A causal music-understanding model listens
live and tells the renderer what it hears: the chord, the key, the tempo, the beat, the
bar. The renderer turns that into colour, structure and motion.

![preview](visualizer_preview.png)

## Quickstart

### Static demo (GitHub Pages)

The `docs/` folder is a static, serverless build that works on GitHub Pages. It plays
the bundled test track **and** drives the visualizer from a precomputed AI timeline (the
same MuSTream analysis, exported ahead of time) — no Python, no models, no backend.

- Open `docs/index.html` via GitHub Pages (or any static file host).
- Click **Play demo** to hear the audio and watch the AI-driven visualisation in sync.
- Use **Load audio** to play your own file (audio or video containers like `.mp3`, `.wav`, `.m4a`, `.mp4`, `.webm`, `.mov`) with basic audio-reactive visuals.
- Click **Analyze with AI** (after loading a file, or on the demo) to run the MuSTream model **in your browser** (ONNX Runtime Web). It downloads the ~112 MB ONNX models from Hugging Face on first use, then analyzes the audio live and drives the visualizer with real chord/key/beat predictions while it plays.

To deploy on GitHub Pages: in the repo settings, set Pages source to **GitHub Actions**
(the included workflow deploys `docs/`), or serve `docs/` from the `main` branch.

### Live AI mode (local)

```bash
cd ai-viz

# 1. play the bundled test track through the AI + renderer
python3 engine/server.py --audio audio/test_track.wav --loop
#    -> open http://127.0.0.1:8765

# 2. or analyse your own music
python3 engine/server.py --audio /path/to/song.mp3

# 3. or listen to the room (live input)
python3 engine/server.py --mic

# 4. drive TouchDesigner / Resolume / Max instead of the browser
python3 engine/server.py --audio song.mp3 --osc-port 9000
```

Requirements: Python 3.9+, `numpy`, `onnxruntime`, and `ffmpeg` for anything that is not
a 16-bit mono WAV. The MuSTream ONNX models are already in `models/` (26M backbone plus
chord / key / beat probes, about 120 MB).

### Export a timeline for the static player

```bash
.venv/bin/python engine/export_timeline.py \
  --audio /path/to/song.mp3 \
  --out docs/demo/timeline.json
# then copy the audio alongside docs/demo/ and point docs/index.html at it
```

## What you see

- **AI IS LISTENING** panel - chord with confidence, key, tempo, beat and bar counters,
  valence-arousal proxies, a 12-band pitch-class meter and a chord-history ribbon.
- **The image** - 12 rays, one per pitch class, whose length is that note class energy; a
  flow-field nebula whose turbulence follows spectral flux; beat shockwaves; a downbeat
  bloom. The palette rotates with the chord.
- **WHAT DRIVES THE IMAGE** - the live mapping from perception to pixels.

## Endpoints

| URL | Purpose |
| --- | --- |
| `/` | the renderer |
| `/stream` | Server-Sent Events: one JSON control frame per 1/60 s |
| `/api/state` | current perception + recent chord timeline |
| `/api/chords` | full chord timeline for the session |

## OSC out (`--osc-port 9000`)

`/viz/level` `/viz/beat` `/viz/downbeat` `/viz/chord` `/viz/chord_conf` `/viz/key`
`/viz/bpm` `/viz/centroid` `/viz/flux` `/viz/flatness` `/viz/arousal` `/viz/valence`
`/viz/chroma` (12 floats). TouchDesigner: add an **OSC In** DAT on port 9000.

## Verification

```bash
python3 engine/make_test_audio.py   # synthesise a track with known chords / key / beat
python3 engine/evaluate.py          # score accuracy + measure latency
```

Results are written to `bench_report.json`. See `docs/DESIGN.md` for the full write-up,
the model landscape, and what has not been done yet.
