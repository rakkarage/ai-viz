# Real-time AI music visualization - design & findings

## The short answer

**Yes, AI can keep up with music in real time - but not the AI you picture.**

A chat LLM cannot drive a 60 fps canvas: one inference takes 300 ms - 2 s, so it is
~20-100x too slow for per-frame decisions. That is why the intuition "AI is too slow for
realtime visuals" is common and wrong.

The models that *can* run in the loop are different animals: small, causal, streaming and
task-specific. The 25M-parameter backbone in this repo processes 0.2 s of audio in
**60 ms on a CPU** (3.3x faster than realtime, measured below) and returns the chord, the
key and the beat every 200 ms, while the music plays.

The working answer is a **tiered system with two clocks**, not one model in the hot loop:

```
  audio --> FAST CLOCK  60 Hz   DSP frames (energy, flux, centroid, chroma)   ~17 ms
              |                    tight to the beat, drives motion
              |
              +-> SLOW CLOCK   5 Hz   MuSTream (chord / key / beat / tempo)    ~200 ms
                                   drives meaning, colour, structure
                                   |
                                   +-> DIRECTOR  0.2-2 Hz  optional LLM      ~1 s
                                        decides *style*, not pixels
```

The rule that makes it work: **the model that touches pixels is small and fast; the model
that decides *meaning* is large and slow, and it is allowed to be slow.**

## What this repo contains

```
ai-viz/
  engine/mustream.py          streaming wrapper for Yamaha MuSTream ONNX (backbone + probes)
  engine/dsp.py               causal 60 Hz feature extraction (numpy only)
  engine/analyzer.py          fuses both into one control frame per 1/60 s
  engine/server.py            stdlib HTTP + SSE server, optional OSC out
  engine/osc.py               dependency-free OSC encoder
  engine/evaluate.py          scores the stack against ground truth, measures latency
  engine/make_test_audio.py   synthesises a track with known chords / key / beat
  visualizer/index.html       WebGL2 renderer + live "what the AI hears" HUD
  tools/shoot.py              headless-Chromium screenshotter
```

## Measured results (CPU only, no GPU, this machine)

Ground truth: synthetic 120 BPM track in C major, progression C - Am - F - G, 16 bars.

| Metric | Result |
|---|---|
| Chord root accuracy (per 0.2 s frame) | **92.5 %** |
| Beat F1 (+/-70 ms) | **0.952** (precision 0.983 / recall 0.922) |
| Downbeat F1 (bar level) | **0.909** |
| Key detection | **C major** - correct |
| Tempo | 121.6 BPM (error 1.6) |
| Inference per 0.2 s chunk | **60.5 ms mean**, 71.8 ms p95, 108.6 ms max |
| Throughput | **3.3x realtime** on CPU |
| Algorithmic latency | 200 ms (one chunk) + probe lookahead |
| Measured beat lag | ~0 ms median (grid aligned) |

Reproduce with `python3 engine/evaluate.py` (writes `bench_report.json`).

## What AI can hear that an FFT cannot - and what to draw with it

The interesting part of the question is not "can it run", it is "what would you draw".
Each row is a signal a *model* extracts live that a spectrum analyser cannot, paired
with a visual idea that makes that signal legible.

| Perceived by AI | Model / signal | Visual idea |
|---|---|---|
| **Chord identity + quality** | MuSTream, 121 classes (maj/min/7/maj7/min7/sus4/dim/dim7/aug) | Colour family from the chord, but *saturation* from quality: diminished goes desaturated and unstable, dominant 7 leans unresolved. |
| **Harmonic function** (I-V-vi-IV) | chord sequence + key context | Morph the *shape* of the scene between structural archetypes, so a chorus feels physically different from a verse, not just a different colour. |
| **Key, and key changes** | 24-class key probe | Rotate the whole palette along the **circle of fifths**, so a modulation reads as a journey, not a random colour jump. |
| **12 pitch-class energies** | chroma vector | One ray per pitch class, length = that note's energy. The harmony literally becomes a mandala. Implemented in `visualizer/index.html`. |
| **Voicing / register** | chroma + centroid of the harmonic band | The particle field spreads or tightens with the chord's register; high voicings fly apart. |
| **Beat vs downbeat vs bar** | 75 Hz beat + downbeat probe | Three nested time scales: a tick, a breath, a sweep. Gives the image *time structure* instead of a strobe. |
| **Tempo and its drift** | autocorrelation on beat activations | Evolution speed, not scale. A ritardando slows the world down; a double-time passage doubles its detail density. |
| **Metrical level** (which beat we are on) | beat phase | Continuous phase-driven animation (a pendulum, a rotating mandala) instead of discrete triggers. |
| **Section structure** (intro/verse/chorus/bridge) | novelty / self-similarity matrix | The visual has *grammar*: a chorus enters, a bridge deforms the rules, an outro dissolves them. |
| **Instrument activity** | source separation (Demucs / Mel-Band Roformer) | A separate visual layer per instrument - drums become geometry, bass becomes mass, melody becomes line. |
| **Note-level content** | Basic Pitch (Spotify AMT) | The image becomes a live piano-roll / notation. |
| **Mood (valence-arousal)** | MER models (DistilHuBERT fine-tunes) | Symmetry = valence, chaos = arousal. Happy music looks ordered; anxious music looks broken. |
| **Style / genre** | CLAP zero-shot text matching | Match live audio against prompts like "warm analog tape" or "aggressive metal" and blend the matched renderers. |
| **Lyrics and their meaning** | streaming ASR + lyric alignment | Speech-bubble typography, or semantic imagery from the words themselves. |
| **Novelty / "something just happened"** | spectral-embedding distance | Scene breaks triggered by musical surprise, not by a timer. |

Most commercial "AI visualizers" cover the first four rows. Rows 8-15 are where the
unexplored space is: **the AI understands the music as music, and the image behaves like a
consequence of that understanding instead of a reaction to amplitude.**

## The model landscape (verified, with sources)

| Capability | Model | Real-time? | Notes |
|---|---|---|---|
| Chords, key, beat/downbeat | [MuSTream](https://huggingface.co/yamaha-research/MuSTream) (Yamaha Research) | **Yes** - 26M/95M/330M, ONNX + PyTorch, runs on a phone CPU | Causal distillation of MERT; predicts every 0.2 s; chord 121 classes, key 24 classes, beat 75 Hz. This repo uses the 26M ONNX build. |
| Beat + downbeat + structure | Beat This! (Spotify), All-In-One | Yes | All-In-One does beats, downbeats, boundaries and *functional* structure labels in one pass. |
| Note transcription | [Basic Pitch](https://huggingface.co/spotify/basic-pitch) (Spotify) | Yes - "up to 10x faster than real time" | Polyphonic audio to MIDI with pitch bends. |
| Audio-text similarity (style, tags) | LAION-CLAP / M2D-CLAP | Yes (small) | Match live audio to text prompts such as "dark synthwave". |
| Mood | DistilHuBERT / SCHuBERT real-time PMER | Yes | Valence-arousal from raw audio windows, designed for XR latency. |
| Stem separation | Demucs v4, Mel-Band Roformer | GPU yes, CPU marginal | Per-instrument visual layers. |
| Lyrics | Whisper (tiny/base) + lyric alignment | Yes at small sizes | Streaming ASR runs in ~100-300 ms for short windows. |
| *Director* (style decisions) | any small local LLM (Llama 3.2 8B, Qwen) | Yes, at 0.2-2 Hz | 30-120 tok/s on a consumer GPU; enough for one JSON decision every few seconds. |
| Pixel-level generative video | [StreamDiffusion](https://arxiv.org/html/2312.12491), [StreamDiffusionV2](https://arxiv.org/html/2511.07399), SDXL-Turbo/Lightning, Sana | Yes on GPU | StreamDiffusion hits 91 fps at 512x512 on one RTX 4090; V2 reaches 58 fps with a 14B model and 0.5 s time-to-first-frame on 4xH100. |
| Audio to video conditioning | [Network Bending](https://arxiv.org/html/2406.19589v1) | Frame-by-frame | Established academic recipe for driving diffusion with audio features. |
| Historic first | [Riffusion](https://www.edgepedia.org/riffusion) (Dec 2022) | ~Realtime on GPU | SD v1.5 fine-tuned on spectrograms - the original "real-time AI music video". |

## Latency budgets - what each tier costs

| Tier | Latency | Good for | Bad for |
|---|---|---|---|
| DSP frames (this repo) | 17 ms | Beat-tight motion, energy, timbre | Meaning |
| MuSTream probes (this repo) | 200 ms | Harmony, key, metre, tempo | Sub-100 ms reactions |
| Source separation | 200 ms - 1 s | Per-instrument layers | Tight transients |
| LLM director | 0.5-3 s | Style, narrative, "what should happen next" | Anything per-frame |
| Diffusion frames | 100 ms (1.3B on 4xH100) - 1 s | Full generative imagery | Cheap hardware, battery |
| Commercial cloud AI VJ | 3-5 s ([freebeat](https://freebeat.ai/vj-software)) | Zero setup | Sync-critical work |

The 3-5 s latency of current commercial tools is *not* a hardware limit - it is a product
decision to use hosted generative video. Running the model on your own GPU gets you to
roughly 100-200 ms.

## What has not been done yet (the honest gaps)

1. **Musical grammar in the image.** Sections, functional harmony and metric level are
   available in real time, but almost no visualizer uses them to change the *rules* of the
   image. It is still: loud = big, bright = warm.
2. **Per-instrument identity.** Stem separation is realtime-capable, yet few visualizers
   give each instrument its own visual layer with a stable identity across the track.
3. **Counterfactual / creative control.** You can read the music; you cannot yet ask a
   local model "render this as if it were a Bosch painting" and have it re-render
   *continuously, live*, without a multi-second turnaround.
4. **Real-time surprise detection with musical meaning.** Novelty detection is done on raw
   embeddings; nothing robust yet decides whether the surprise was *good*.
5. **Cross-track continuity.** The visual language of one track rarely carries into the
   next, even when the AI understands them as related.

## Extending this repo

* **Add a style model.** Drop a CLAP ONNX into `models/` and add a probe that embeds a
  10 s window; blend its similarity score against a prompt list into `arousal`/`valence`.
  The renderer needs no changes.
* **Add per-instrument layers.** Run Demucs on the same stream and publish one control
  frame per stem; the renderer composites them.
* **Add a director.** Any HTTP endpoint that returns JSON like
  `{"style":"...", "palette":..., "complexity":...}` can be polled at 0.5 Hz and blended
  into the control frame.
* **Add diffusion.** Feed the same control frame into a ComfyUI/A1111 img2img pipeline at
  15-30 fps instead of the procedural shader; the OSC output already carries every
  parameter such a pipeline needs.

## References

* MuSTream - https://huggingface.co/yamaha-research/MuSTream
* StreamDiffusion - https://arxiv.org/html/2312.12491
* StreamDiffusionV2 - https://arxiv.org/html/2511.07399
* All-In-One structure analysis - https://arxiv.org/html/2307.16425v1
* Network Bending of Diffusion Models - https://arxiv.org/html/2406.19589v1
* Basic Pitch - https://huggingface.co/spotify/basic-pitch
* Real-time infrastructure for AI music video - https://www.soundverse.ai/blog/article/what-infrastructure-supports-real-time-ai-video-rendering
* Real-time AI VJ latency (commercial baseline) - https://freebeat.ai/vj-software
* Beat tracking as object detection - https://arxiv.org/pdf/2510.14391
