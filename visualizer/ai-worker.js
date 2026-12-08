/* MuSTream in-browser worker.
 * Loads ONNX Runtime Web + 4 MuSTream ONNX models and runs streaming inference.
 * Protocol:
 *   {type:'init', modelBase, ortBase} -> loads models
 *   {type:'push', audio: Float32Array} -> runs one or more 0.2s chunks, returns AI result
 *   {type:'reset'} -> resets streaming state
 */
let ortRuntime = null;
let sessions = null;
let cfg = null;
let state = null;

const CHUNK = 4800; // 0.2s @ 24kHz
const HOP_FRAMES = CHUNK / 320; // 15

function zeros(shape, type = 'float32') {
  const size = shape.reduce((a, b) => a * b, 1);
  const arr = type === 'int64' ? new BigInt64Array(size) : new Float32Array(size);
  return new ortRuntime.Tensor(type, arr, shape);
}

function tensor(type, data, shape) {
  return new ortRuntime.Tensor(type, data, shape);
}

function softmax(arr) {
  let max = -Infinity;
  for (let i = 0; i < arr.length; i++) if (arr[i] > max) max = arr[i];
  const out = new Float32Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i++) { out[i] = Math.exp(arr[i] - max); sum += out[i]; }
  for (let i = 0; i < arr.length; i++) out[i] /= sum;
  return out;
}

function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function argmax(arr) {
  let bi = 0, bv = arr[0];
  for (let i = 1; i < arr.length; i++) if (arr[i] > bv) { bv = arr[i]; bi = i; }
  return bi;
}

function post(msg) { self.postMessage(msg); }

async function loadModel(url) {
  post({ type: 'progress', msg: 'loading ' + url.split('/').slice(-2).join('/') });
  // fetch as ArrayBuffer for better control / progress visibility
  const res = await fetch(url);
  if (!res.ok) throw new Error('fetch failed ' + res.status + ' ' + url);
  const buf = await res.arrayBuffer();
  post({ type: 'progress', msg: 'initializing ' + url.split('/').pop() + ' (' + (buf.byteLength/1024/1024).toFixed(1) + ' MB)' });
  return await ortRuntime.InferenceSession.create(buf, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });
}

async function init(msg) {
  const modelBase = (msg.modelBase || 'https://huggingface.co/yamaha-research/MuSTream/resolve/main/onnx').replace(/\/$/, '');
  const ortBase = (msg.ortBase || 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/').replace(/\/?$/, '/');

  post({ type: 'progress', msg: 'loading ONNX Runtime...' });
  try {
    importScripts(ortBase + 'ort.min.js');
  } catch (e) {
    // fallback: fetch + blob importScripts (some browsers block cross-origin importScripts)
    post({ type: 'progress', msg: 'loading ONNX Runtime (fallback)...' });
    const code = await fetch(ortBase + 'ort.min.js').then(r => { if(!r.ok) throw new Error('ort fetch ' + r.status); return r.text(); });
    const blobUrl = URL.createObjectURL(new Blob([code], {type: 'application/javascript'}));
    try { importScripts(blobUrl); } finally { URL.revokeObjectURL(blobUrl); }
  }
  ortRuntime = self.ort || (typeof ort !== 'undefined' ? ort : null);
  if (!ortRuntime) throw new Error('onnxruntime-web did not expose ort global');
  ortRuntime.env.wasm.numThreads = 1;
  ortRuntime.env.wasm.simd = true;
  ortRuntime.env.wasm.wasmPaths = ortBase;

  // HF layout: onnx/backbone/streaming_26M_r0.streaming.onnx
  // local layout fallback is handled by caller passing modelBase pointing at local dir
  const isHF = modelBase.includes('huggingface.co');
  const names = isHF ? {
    backbone: modelBase + '/backbone/streaming_26M_r0.streaming.onnx',
    chord:    modelBase + '/chord/streaming_26M_r0.streaming.onnx',
    key:      modelBase + '/key/streaming_26M_r0.streaming.onnx',
    beat:     modelBase + '/beat/streaming_26M_r0.streaming.onnx',
    chordJson:modelBase + '/chord/streaming_26M_r0.streaming.json',
    keyJson:  modelBase + '/key/streaming_26M_r0.streaming.json',
  } : {
    backbone: modelBase + '/backbone_26M_r0.onnx',
    chord:    modelBase + '/chord_26M_r0.onnx',
    key:      modelBase + '/key_26M_r0.onnx',
    beat:     modelBase + '/beat_26M_r0.onnx',
    chordJson:modelBase + '/chord_26M_r0.json',
    keyJson:  modelBase + '/key_26M_r0.json',
  };

  post({ type: 'progress', msg: 'fetching model configs...' });
  const [chordJson, keyJson] = await Promise.all([
    fetch(names.chordJson).then(r => { if(!r.ok) throw new Error('config ' + r.status); return r.json(); }),
    fetch(names.keyJson).then(r => { if(!r.ok) throw new Error('config ' + r.status); return r.json(); }),
  ]);
  cfg = { chordLabels: chordJson.chord_labels, keyLabels: keyJson.key_labels };

  const backbone = await loadModel(names.backbone);
  const chord = await loadModel(names.chord);
  const key = await loadModel(names.key);
  let beat = null;
  try { beat = await loadModel(names.beat); } catch (e) { post({ type: 'progress', msg: 'beat model unavailable, continuing without it' }); }

  sessions = { backbone, chord, key, beat };
  resetState();
  post({ type: 'ready' });
}

function resetState() {
  state = {
    offset: 0n,
    kCache: zeros([12, 1, 8, 750, 54]),
    vCache: zeros([12, 1, 8, 750, 54]),
    conv0: zeros([1, 1, 5]),
    conv1: zeros([1, 256, 1]),
    conv2: zeros([1, 256, 1]),
    conv3: zeros([1, 256, 1]),
    conv4: zeros([1, 256, 1]),
    chordH: zeros([2, 1, 256]),
    chordC: zeros([2, 1, 256]),
    crfScore: zeros([1, 121]),
    crfStarted: zeros([1], 'int64'),
    keyH: zeros([2, 1, 256]),
    keyC: zeros([2, 1, 256]),
    beatH: zeros([2, 1, 256]),
    beatC: zeros([2, 1, 256]),
  };
}

async function pushChunk(audioChunk) {
  // audioChunk: Float32Array of length CHUNK
  const audioT = tensor('float32', audioChunk, [1, CHUNK]);
  const offsetT = new ortRuntime.Tensor('int64', BigInt64Array.from([state.offset]), [1]);
  const feeds = {
    audio: audioT,
    offset: offsetT,
    k_cache: state.kCache,
    v_cache: state.vCache,
    conv_state_0: state.conv0,
    conv_state_1: state.conv1,
    conv_state_2: state.conv2,
    conv_state_3: state.conv3,
    conv_state_4: state.conv4,
  };

  const bbOut = await sessions.backbone.run(feeds);
  const feats = bbOut['hidden_states'];
  // dispose old state tensors, keep new ones
  const old = [state.kCache, state.vCache, state.conv0, state.conv1, state.conv2, state.conv3, state.conv4, audioT, offsetT];
  state.kCache = bbOut['k_cache_out'];
  state.vCache = bbOut['v_cache_out'];
  state.conv0 = bbOut['conv_state_0_out'];
  state.conv1 = bbOut['conv_state_1_out'];
  state.conv2 = bbOut['conv_state_2_out'];
  state.conv3 = bbOut['conv_state_3_out'];
  state.conv4 = bbOut['conv_state_4_out'];
  state.offset += BigInt(HOP_FRAMES);
  for (const t of old) { try { t.dispose(); } catch(_) {} }

  const res = {};

  // chord probe
  const cOut = await sessions.chord.run({
    features: feats,
    h0: state.chordH,
    c0: state.chordC,
    crf_score: state.crfScore,
    crf_started: state.crfStarted,
  });
  const oldC = [state.chordH, state.chordC, state.crfScore, state.crfStarted];
  state.chordH = cOut['h_out'];
  state.chordC = cOut['c_out'];
  state.crfScore = cOut['crf_score_out'];
  state.crfStarted = cOut['crf_started_out'];
  for (const t of oldC) { try { t.dispose(); } catch(_) {} }

  const tags = cOut['tags'].data;       // int64
  const valid = cOut['tags_valid'].data;  // int64
  const logits = cOut['logits'].data;     // float32 [1,3,121]
  // logits shape is [1, T, 121]
  const T = cOut['logits'].dims[1];
  const C = cOut['logits'].dims[2];
  // pick last valid frame
  let vidx = T - 1;
  for (let i = T - 1; i >= 0; i--) { if (Number(valid[i]) > 0) { vidx = i; break; } }
  const frameLogits = logits.slice(vidx * C, (vidx + 1) * C);
  const probs = softmax(frameLogits);
  const idx = Number(valid[vidx]) > 0 ? Number(tags[vidx]) : argmax(probs);
  res.chord = cfg.chordLabels[idx] || 'N';
  res.chord_conf = probs[idx] || 0;

  // key probe
  const kOut = await sessions.key.run({
    features: feats,
    h0: state.keyH,
    c0: state.keyC,
  });
  const oldK = [state.keyH, state.keyC];
  state.keyH = kOut['h_out'];
  state.keyC = kOut['c_out'];
  for (const t of oldK) { try { t.dispose(); } catch(_) {} }
  const klogits = kOut['logits'].data;
  const kT = kOut['logits'].dims[1];
  const kC = kOut['logits'].dims[2];
  const kFrame = klogits.slice((kT - 1) * kC, kT * kC);
  const kprobs = softmax(kFrame);
  const kidx = argmax(kprobs);
  res.key = cfg.keyLabels[kidx] || '?';
  res.key_conf = kprobs[kidx] || 0;

  // beat probe
  if (sessions.beat) {
    const bOut = await sessions.beat.run({
      features: feats,
      h0: state.beatH,
      c0: state.beatC,
    });
    const oldB = [state.beatH, state.beatC];
    state.beatH = bOut['h_out'];
    state.beatC = bOut['c_out'];
    for (const t of oldB) { try { t.dispose(); } catch(_) {} }
    const blogits = bOut['logits'].data;
    const bT = bOut['logits'].dims[1];
    // 2 channels: beat, downbeat
    const beatFrames = [];
    for (let i = 0; i < bT; i++) {
      beatFrames.push([sigmoid(blogits[i * 2]), sigmoid(blogits[i * 2 + 1])]);
    }
    res.beat = beatFrames.length ? beatFrames[beatFrames.length - 1][0] : 0;
    res.downbeat = beatFrames.length ? beatFrames[beatFrames.length - 1][1] : 0;
    res.beat_probs = beatFrames; // length bT (usually 15) at 75Hz
    try { bOut['logits'].dispose(); } catch(_) {}
  } else {
    res.beat = 0; res.downbeat = 0; res.beat_probs = [];
  }

  // dispose intermediates
  try { feats.dispose(); } catch(_) {}
  for (const k of Object.keys(cOut)) { if (!['h_out','c_out','crf_score_out','crf_started_out'].includes(k)) { try { cOut[k].dispose(); } catch(_) {} } }
  for (const k of Object.keys(kOut)) { if (!['h_out','c_out'].includes(k)) { try { kOut[k].dispose(); } catch(_) {} } }

  return res;
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      await init(msg);
      return;
    }
    if (msg.type === 'reset') {
      if (sessions) resetState();
      post({ type: 'reset-done' });
      return;
    }
    if (msg.type === 'push') {
      if (!sessions) { post({ type: 'error', error: 'worker not initialized' }); return; }
      const audio = msg.audio instanceof Float32Array ? msg.audio : new Float32Array(msg.audio);
      let offset = 0;
      let last = null;
      const t0 = performance.now();
      while (offset + CHUNK <= audio.length) {
        const chunk = audio.slice(offset, offset + CHUNK);
        last = await pushChunk(chunk);
        offset += CHUNK;
      }
      const ms = performance.now() - t0;
      post({ type: 'result', result: last, ms, t: msg.t, chunks: Math.floor(audio.length / CHUNK) });
      return;
    }
  } catch (err) {
    post({ type: 'error', error: String(err && err.message || err), stack: String(err && err.stack || '') });
  }
};
