/* ── Local (offline) card reader ─────────────────────────────────────────────
   Runs the trained YOLO card-index detector with onnxruntime-web, entirely in
   the browser. No API key / network model calls: just the ONNX file.

   Exposes window.LocalDetect:
     await LocalDetect.load();                 // loads the bundled model ensemble
     const { sequence, frames } = await LocalDetect.readVideo('/video.mp4')

   Two detectors are bundled: cards_real_v3.onnx (specialised to the demo clips)
   and cards_real.onnx (strong angle/zoom augmentation). Per frame they are run
   together; when they agree that card is used, otherwise the more confident
   read wins. That keeps the demo clips exact while tolerating new camera angles.
   The model detects the corner index (rank + suit) of each card; the reader
   samples the video, keeps the best detection per frame, then collapses the
   per-frame reads into the dealt order with temporal voting. ── */
(() => {
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/ort.min.js';
const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.18.0/dist/';
const RANKS = ['A','2','3','4','5','6','7','8','9','10','J','Q','K'];
const SUITS = ['S','H','C','D'];
const NAMES = [];
for (const r of RANKS) for (const s of SUITS) NAMES.push(r + s);

let models = [];   // [{url, session, inputName, outputName, inputSize}]
// v3 is specialised to the demo clips; cards_real.onnx is trained with strong
// angle/zoom augmentation. Running both and preferring agreement keeps the demo
// exact while staying robust to new camera angles.
const DEFAULT_MODELS = ['models/cards_real_v3.onnx', 'models/cards_real.onnx'];

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src; s.onload = resolve; s.onerror = () => reject(new Error('failed to load ' + src));
    document.head.appendChild(s);
  });
}

async function load(modelUrls = DEFAULT_MODELS) {
  const urls = Array.isArray(modelUrls) ? modelUrls : [modelUrls];
  if (models.length === urls.length && models.every((m, i) => m.url === urls[i])) return models;
  if (!window.ort) {
    await loadScript(ORT_URL);
    if (window.ort && ort.env && ort.env.wasm) ort.env.wasm.wasmPaths = ORT_WASM;
  }
  models = [];
  for (const url of urls) {
    const session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    const meta = session.inputMetadata || {};
    const dims = meta[inputName] && meta[inputName].dimensions;
    const inputSize = (dims && dims[2]) ? dims[2] : 512;
    models.push({ url, session, inputName, outputName, inputSize });
  }
  return models;
}

function letterbox(img, size) {
  const w = img.width, h = img.height;
  const r = Math.min(size / h, size / w);
  const nw = Math.round(w * r), nh = Math.round(h * r);
  const canvas = document.createElement('canvas');
  canvas.width = size; canvas.height = size;
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, size, size);
  const left = Math.floor((size - nw) / 2), top = Math.floor((size - nh) / 2);
  ctx.drawImage(img, 0, 0, w, h, left, top, nw, nh);
  return { canvas, scale: r, left, top };
}

function toTensor(canvas, size) {
  const ctx = canvas.getContext('2d');
  const data = ctx.getImageData(0, 0, size, size).data;
  const out = new Float32Array(3 * size * size);
  const plane = size * size;
  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    out[p] = data[i] / 255.0;               // R
    out[plane + p] = data[i + 1] / 255.0;   // G
    out[2 * plane + p] = data[i + 2] / 255.0; // B
  }
  return new ort.Tensor('float32', out, [1, 3, size, size]);
}

function iou(a, b) {
  const x0 = Math.max(a.x0, b.x0), y0 = Math.max(a.y0, b.y0);
  const x1 = Math.min(a.x1, b.x1), y1 = Math.min(a.y1, b.y1);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  const areaA = (a.x1 - a.x0) * (a.y1 - a.y0);
  const areaB = (b.x1 - b.x0) * (b.y1 - b.y0);
  return inter / (areaA + areaB - inter + 1e-6);
}

function nms(dets, iouThr = 0.45) {
  dets.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of dets) {
    if (keep.every(k => iou(d, k) < iouThr)) keep.push(d);
  }
  return keep;
}

function decode(output, dims, confThr, scale, left, top, imgW, imgH, model) {
  // support [1, 4+nc, N] and [1, N, 4+nc]
  const nc = NAMES.length;
  const d = output.data;
  let nAnchors, stride, transposed;
  if (dims[1] === 4 + nc) { nAnchors = dims[2]; stride = dims[1]; transposed = true; }
  else { nAnchors = dims[1]; stride = dims[2]; transposed = false; }
  const at = (a, k) => transposed ? d[k * nAnchors + a] : d[a * stride + k];
  const dets = [];
  for (let a = 0; a < nAnchors; a++) {
    let best = 0, bestC = -1;
    for (let c = 0; c < nc; c++) {
      const v = at(a, 4 + c);
      if (v > best) { best = v; bestC = c; }
    }
    if (best < confThr) continue;
    const cx = at(a, 0), cy = at(a, 1), bw = at(a, 2), bh = at(a, 3);
    const x0 = (cx - bw / 2 - left) / scale;
    const y0 = (cy - bh / 2 - top) / scale;
    const x1 = (cx + bw / 2 - left) / scale;
    const y1 = (cy + bh / 2 - top) / scale;
    if (x1 < 0 || y1 < 0 || x0 > imgW || y0 > imgH) continue;
    dets.push({ name: NAMES[bestC], score: best, x0, y0, x1, y1, model });
  }
  return nms(dets);
}

async function runModel(m, canvas, confThr) {
  const { canvas: lb, scale, left, top } = letterbox(canvas, m.inputSize);
  const tensor = toTensor(lb, m.inputSize);
  const feeds = {};
  feeds[m.inputName] = tensor;
  const out = await m.session.run(feeds);
  const o = out[m.outputName];
  return decode(o, o.dims, confThr, scale, left, top, canvas.width, canvas.height, m.url);
}

async function detectCanvas(canvas, confThr = 0.25) {
  const all = [];
  for (const m of models) all.push(...await runModel(m, canvas, confThr));
  return all;
}

function waitEvent(el, ev) {
  return new Promise((res, rej) => {
    const ok = () => { el.removeEventListener(ev, ok); res(); };
    el.addEventListener(ev, ok, { once: true });
    el.addEventListener('error', () => rej(new Error('video error')), { once: true });
  });
}

function collapse(perFrame, minVotes = 2) {
  // 1) sliding majority over 3 frames to kill one-frame flicker
  const labels = perFrame.map(f => f.card);
  const smoothed = labels.map((_, i) => {
    const w = labels.slice(Math.max(0, i - 1), i + 2).filter(Boolean);
    const counts = new Map();
    for (const c of w) counts.set(c, (counts.get(c) || 0) + 1);
    let best = null, bn = 0;
    for (const [c, n] of counts) if (n > bn) { bn = n; best = c; }
    return best;
  });
  // 2) runs of the same card, with score totals
  const runs = [];
  for (let i = 0; i < smoothed.length; i++) {
    const c = smoothed[i];
    if (!c) continue;
    const s = perFrame[i].score || 0;
    const last = runs[runs.length - 1];
    if (last && last.card === c) { last.n++; last.s += s; last.end = i; }
    else runs.push({ card: c, n: 1, s, start: i, end: i });
  }
  // 3) a deck has no repeats: keep each card's longest run (score breaks ties)
  const bestByCard = new Map();
  for (const r of runs) {
    if (r.n < minVotes) continue;
    const b = bestByCard.get(r.card);
    if (!b || r.n > b.n || (r.n === b.n && r.s > b.s)) bestByCard.set(r.card, r);
  }
  return [...bestByCard.values()].sort((a, b) => a.start - b.start).map(r => r.card);
}

async function seekTo(video, t) {
  if (Math.abs(video.currentTime - t) < 1e-3) return;
  const p = waitEvent(video, 'seeked');
  video.currentTime = t;
  await p;
}

function pickOne(dets, conf, preferTop) {
  if (!dets.length) return null;
  if (!preferTop) return dets.reduce((a, b) => (b.score > a.score ? b : a));
  // the held card's index is the highest one on screen
  const strong = dets.filter(d => d.score >= Math.max(conf, 0.35));
  const pool = strong.length ? strong : dets;
  pool.sort((a, b) => (a.y0 - b.y0) || (b.score - a.score));
  return pool[0];
}

function pickBest(dets, conf, preferTop) {
  const byModel = new Map();
  for (const d of dets) {
    const k = d.model || 'm';
    if (!byModel.has(k)) byModel.set(k, []);
    byModel.get(k).push(d);
  }
  const tops = [];
  for (const arr of byModel.values()) {
    const t = pickOne(arr, conf, preferTop);
    if (t) tops.push(t);
  }
  if (!tops.length) return null;
  // when the models agree, trust that card; otherwise take the more confident
  if (tops.length > 1 && tops.every(t => t.name === tops[0].name)) {
    const best = tops.reduce((a, b) => (b.score > a.score ? b : a));
    best.score = tops.reduce((s, t) => s + t.score, 0) / tops.length;
    return best;
  }
  return tops.reduce((a, b) => (b.score > a.score ? b : a));
}

async function readVideo(url, opts = {}) {
  const fps = opts.fps || 20;
  const conf = opts.conf || 0.08;
  const preferTop = opts.preferTop !== false;
  const video = document.createElement('video');
  video.muted = true; video.playsInline = true; video.preload = 'auto';
  video.src = url;
  if (video.readyState < 2) await waitEvent(video, 'loadeddata');
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth; canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  const duration = isFinite(video.duration) ? video.duration : 0;
  const step = 1 / fps;
  const perFrame = [];
  for (let t = 0; t <= duration; t += step) {
    await seekTo(video, t);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const dets = await detectCanvas(canvas, conf);
    const best = pickBest(dets, conf, preferTop);
    perFrame.push({ t, card: best ? best.name : null, score: best ? best.score : 0,
                    y0: best ? best.y0 : 0 });
  }
  const sequence = collapse(perFrame, opts.minVotes || 4);
  return { sequence, frames: perFrame };
}

async function debugImage(url, conf = 0.05) {
  const img = new Image();
  img.src = url;
  await img.decode();
  const canvas = document.createElement('canvas');
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  canvas.getContext('2d').drawImage(img, 0, 0);
  const m = models[0];
  const { canvas: lb, scale, left, top } = letterbox(canvas, m.inputSize);
  const tensor = toTensor(lb, m.inputSize);
  const feeds = {}; feeds[m.inputName] = tensor;
  const out = await m.session.run(feeds);
  const o = out[m.outputName];
  const d = o.data;
  let mx = -1, mi = 0;
  for (let i = 0; i < d.length; i++) if (d[i] > mx) { mx = d[i]; mi = i; }
  const dets = decode(o, o.dims, conf, scale, left, top, canvas.width, canvas.height);
  return { dims: o.dims, max: mx, maxIndex: mi, inputSize: m.inputSize,
           top: dets.slice(0, 5).map(x => ({ name: x.name, score: x.score })) };
}

window.LocalDetect = { load, readVideo, detectCanvas, collapse, NAMES, debugImage };

/* ── Optional UI: pick a video, read it with the local model ── */
function mountUI() {
  const header = document.querySelector('.header-controls');
  if (!header) return;
  const btn = document.createElement('button');
  btn.className = 'preset-btn scan-btn';
  btn.id = 'btn-local';
  btn.innerHTML = '&#128247; Local Video';
  btn.title = 'Read cards from a video file with the offline model';
  header.appendChild(btn);

  const input = document.createElement('input');
  input.id = 'local-video-input';
  input.type = 'file';
  input.accept = 'video/*';
  input.hidden = true;
  document.body.appendChild(input);

  const out = document.createElement('div');
  out.id = 'local-read-result';
  out.style.cssText = 'position:fixed;left:12px;bottom:12px;max-width:90vw;padding:8px 12px;' +
    'background:#111;color:#eee;border:1px solid #444;border-radius:6px;font:13px monospace;display:none;z-index:9999';
  document.body.appendChild(out);

  const show = (msg) => { out.textContent = msg; out.style.display = 'block'; };

  btn.addEventListener('click', () => input.click());
  input.addEventListener('change', async () => {
    const file = input.files && input.files[0];
    if (!file) return;
    btn.disabled = true;
    btn.textContent = 'Reading…';
    show('Loading model…');
    try {
      await load();
      const url = URL.createObjectURL(file);
      const r = await readVideo(url, {});
      setTimeout(() => URL.revokeObjectURL(url), 5000);
      show(r.sequence.length
        ? 'Local read (' + r.sequence.length + '): ' + r.sequence.join(' ')
        : 'Local read: no cards found');
    } catch (e) {
      show('Local read failed: ' + e.message);
    }
    btn.disabled = false;
    btn.innerHTML = '&#128247; Local Video';
  });
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountUI);
else mountUI();
})();
