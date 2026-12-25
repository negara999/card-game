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
// The webgpu bundle also contains the wasm (CPU) backend. 1.18 cannot use WebGPU in
// current Chrome (it calls the removed adapter.requestAdapterInfo).
const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.webgpu.min.js';
const ORT_WASM = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const RANKS = ['A','2','3','4','5','6','7','8','9','10','J','Q','K'];
const SUITS = ['S','H','C','D'];
const NAMES = [];
for (const r of RANKS) for (const s of SUITS) NAMES.push(r + s);

let models = [];   // [{url, session, inputName, outputName, inputSize}]
// v3 is specialised to the demo clips; cards_real.onnx is trained with strong
// angle/zoom augmentation. Running both and preferring agreement keeps the demo
// exact while staying robust to new camera angles.
const DEFAULT_MODELS = ['models/cards_real_v3.onnx', 'models/cards_real.onnx'];
const RIFFLE_MODELS = ['models/cards_riffle.onnx'];   // trained by ml/riffle/train.py
// onnxruntime-web 1.18 does not report input dimensions, so non-512 models are listed here
const INPUT_SIZE = { 'models/cards_riffle.onnx': 640 };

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
    // GPU when the browser has WebGPU (about 6x faster per frame, same scores), else CPU
    let session = null;
    if (navigator.gpu) {
      try { session = await ort.InferenceSession.create(url, { executionProviders: ['webgpu'] }); }
      catch (e) { console.warn('WebGPU unavailable, using CPU:', e.message || e); }
    }
    if (!session) session = await ort.InferenceSession.create(url, { executionProviders: ['wasm'] });
    const inputName = session.inputNames[0];
    const outputName = session.outputNames[0];
    // ort 1.22 lists inputs as [{name, shape}]; older versions keyed them by name
    const meta = session.inputMetadata || {};
    const info = Array.isArray(meta) ? meta.find(i => i.name === inputName) : meta[inputName];
    const dims = info && (info.shape || info.dimensions);
    const inputSize = (dims && dims[2]) ? dims[2] : (INPUT_SIZE[url] || 512);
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

function nms(dets, iouThr = 0.45, perClass = false) {
  dets.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const d of dets) {
    if (keep.every(k => (perClass && k.name !== d.name) || iou(d, k) < iouThr)) keep.push(d);
  }
  return keep;
}

function decode(output, dims, confThr, scale, left, top, imgW, imgH, model, perClass) {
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
  return nms(dets, 0.45, perClass);
}

async function runModel(m, canvas, confThr, perClass) {
  const { canvas: lb, scale, left, top } = letterbox(canvas, m.inputSize);
  const tensor = toTensor(lb, m.inputSize);
  const feeds = {};
  feeds[m.inputName] = tensor;
  const out = await m.session.run(feeds);
  const o = out[m.outputName];
  return decode(o, o.dims, confThr, scale, left, top, canvas.width, canvas.height, m.url, perClass);
}

async function detectCanvas(canvas, confThr = 0.25) {
  const all = [];
  for (const m of models) all.push(...await runModel(m, canvas, confThr));
  return all;
}

/* ── Riffle reader (same logic as ml/riffle/reader.py) ── */
const TARGET = 140;  // index size (px, long side) the detector reads best; smaller or larger both hurt
const TILE = 320;
const SECOND_PASS_MIN = 0.03;    // each spot is cropped tight to a TILE square: two fit in one 640 model input

// One frame -> {card: confidence}. Find the two likeliest index spots in the full frame,
// then read both again in one pass, each cropped tight and resized so the index is TARGET px.
// sink, if given, sees each spot's crop (TILE square k of the mosaic): sink.offer(mosaic, k,
// name, conf) for every card read there (or sink itself, if it is a function), and
// sink.spot(mosaic, k, name, conf, spot) once per spot with its best read ('none', 0 if
// nothing) and where it is in the frame (spot.x, spot.y, spot.size).
// photoKeeper is such a sink: it keeps the clearest photo of each card and all crops.
// SPOTS: how many index spots per frame are re-read. The 640 mosaic holds 2x2 tiles, so
// up to 4 cost the same single model pass; tile k sits at column k % 2, row k / 2.
const tileX = k => (k % 2) * TILE, tileY = k => Math.floor(k / 2) * TILE;
async function mosaicRead(canvas, sink) {
  const onTile = typeof sink === 'function' ? sink : sink && sink.offer;
  const onSpot = sink && sink.spot;
  const m = models[0];
  const found = (await runModel(m, canvas, 0.02, true)).sort((p, q) => q.score - p.score);
  // nothing card-like in the frame: skip the second pass (17% of frames on the test
  // videos, identical decoded output; 0.05 already changes it)
  if (!found.length || found[0].score < SECOND_PASS_MIN) return {};
  const W = canvas.width, spots = [];
  for (const d of found) {
    const x = (d.x0 + d.x1) / 2, y = (d.y0 + d.y1) / 2;
    if (spots.length < LocalDetect.SPOTS && spots.every(p => Math.abs(x - p.x) > W / 24 || Math.abs(y - p.y) > W / 24))
      spots.push({ x, y, size: Math.max(d.x1 - d.x0, d.y1 - d.y0) });
  }
  const scores = {};
  if (!spots.length) return scores;
  const mosaic = document.createElement('canvas');
  mosaic.width = mosaic.height = 2 * TILE;
  const ctx = mosaic.getContext('2d');
  ctx.fillStyle = 'rgb(114,114,114)';
  ctx.fillRect(0, 0, 2 * TILE, 2 * TILE);
  spots.forEach((p, k) => {
    const side = Math.max(8, Math.floor(TILE * p.size / TARGET));
    const sx = Math.floor(p.x) - side + Math.floor(side / 2), sy = Math.floor(p.y) - side + Math.floor(side / 2);
    // clip by hand: browsers disagree on source rectangles that leave the image
    const x0 = Math.max(sx, 0), y0 = Math.max(sy, 0);
    const x1 = Math.min(sx + side, canvas.width), y1 = Math.min(sy + side, canvas.height);
    if (x1 <= x0 || y1 <= y0) return;
    const z = TILE / side;
    ctx.drawImage(canvas, x0, y0, x1 - x0, y1 - y0, tileX(k) + (x0 - sx) * z, tileY(k) + (y0 - sy) * z, (x1 - x0) * z, (y1 - y0) * z);
  });
  const best = new Map();
  for (const d of await runModel(m, mosaic, 0.02, true)) {
    const key = (Math.floor((d.x0 + d.x1) / 2 / TILE) + 2 * Math.floor((d.y0 + d.y1) / 2 / TILE)) + ' ' + d.name;
    if (d.score > (best.get(key) || 0)) best.set(key, d.score);
  }
  const tops = [];                 // per spot: its best read
  for (const [key, c] of best) {   // a card seen at several spots counts once per spot
    const [k, name] = key.split(' ');
    scores[name] = (scores[name] || 0) + c;
    if (onTile) onTile(mosaic, +k, name, c);
    if (!tops[k] || c > tops[k].conf) tops[k] = { name, conf: c };
  }
  if (onSpot) spots.forEach((p, k) => onSpot(mosaic, k, tops[k] ? tops[k].name : 'none', tops[k] ? tops[k].conf : 0, p));
  return scores;
}

// Keeps, for every card, the clearest photo of its index seen while reading a video:
// among crops read as that card with confidence >= MIN_CONF, the one with the highest
// confidence x sharpness (variance of the Laplacian). Set photos.at to the frame's time
// before each read; photos.get('AS') -> {canvas, conf, t}. Given the frame range of a
// decoded card ({first, last}), photos.get(name, first, last) returns the crop from that
// card's own sighting instead of the best crop read as name anywhere in the video (a
// misread elsewhere must not stand in for the real card).
// MIN_CONF is below the decoder's floor (0.25) so every card it names has a photo, and
// cards it only glimpsed can be shown too
const PHOTO = 160, MIN_CONF = 0.1;
function photoKeeper() {
  const best = new Map();
  const probe = document.createElement('canvas');
  probe.width = probe.height = 64;
  const pctx = probe.getContext('2d', { willReadFrequently: true });
  function sharpness(mosaic, k) {
    pctx.drawImage(mosaic, tileX(k), tileY(k), TILE, TILE, 0, 0, 64, 64);
    const d = pctx.getImageData(0, 0, 64, 64).data, g = new Float32Array(64 * 64);
    for (let i = 0; i < g.length; i++) g[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
    let n = 0, sum = 0, sq = 0;
    for (let y = 1; y < 63; y++) for (let x = 1; x < 63; x++) {
      const i = y * 64 + x, l = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - 64] - g[i + 64];
      n++; sum += l; sq += l * l;
    }
    return sq / n - (sum / n) ** 2;
  }
  // the index sits at the spot's centre, TARGET px wide: keep the middle half
  const cut = (ctx, mosaic, k) => ctx.drawImage(mosaic, tileX(k) + TILE / 4, tileY(k) + TILE / 4, TILE / 2, TILE / 2, 0, 0, PHOTO, PHOTO);
  // Sightings: the same read at the same place in consecutive frames is one sighting
  // (a card resting in view, like the packet's bottom card, would otherwise give a photo
  // per frame). Each keeps its sharpest crop. Gaps of up to GAP frames are bridged.
  const GAP = 2;
  const keeper = {
    at: 0,
    frame: 0,
    all: [],      // sightings, in order of first frame: {first, last, frame, t, k, name, conf, score, blob}
    spot(mosaic, k, name, conf, p) {
      const near = r => r.name === name && keeper.frame - r.last <= GAP && r.last < keeper.frame &&
        Math.hypot(r.x - p.x, r.y - p.y) < Math.max(r.size, p.size);
      let r = null;
      for (let i = keeper.all.length - 1; i >= 0 && keeper.frame - keeper.all[i].last <= GAP + 1; i--)
        if (near(keeper.all[i])) { r = keeper.all[i]; break; }
      const score = (conf || 0.01) * sharpness(mosaic, k);
      if (!r) {
        r = { first: keeper.frame, last: keeper.frame, name, x: p.x, y: p.y, size: p.size, score: -1 };
        keeper.all.push(r);
      }
      r.last = keeper.frame; r.x = p.x; r.y = p.y; r.size = p.size;
      if (score > r.score) {
        const cv = document.createElement('canvas');
        cv.width = cv.height = PHOTO;
        cut(cv.getContext('2d'), mosaic, k);
        Object.assign(r, { score, conf, frame: keeper.frame, t: keeper.at, k, canvas: cv,
                           blob: new Promise(res => cv.toBlob(res, 'image/jpeg', 0.85)) });
      }
    },
    offer(mosaic, k, name, conf) {
      if (conf < MIN_CONF) return;
      const have = best.get(name);
      if (have && conf < 0.7 * have.conf) return;      // clearly worse read: skip the work
      const score = conf * sharpness(mosaic, k);
      if (have && score <= have.score) return;
      const c = have ? have.canvas : document.createElement('canvas');
      c.width = c.height = PHOTO;
      cut(c.getContext('2d'), mosaic, k);
      best.set(name, { canvas: c, conf, score, t: keeper.at, frame: keeper.frame, k });
    },
    // no frame range: the best crop read as name anywhere; with one, the best crop of
    // that name inside the decoded card's frames, else the best crop of whatever was
    // read at that spot during them (e.g. a fallback card the model never named itself)
    get(name, first, last) {
      if (first !== undefined && last !== undefined) {
        let own = null, near = null;
        for (const r of keeper.all) {
          if (r.last < first || r.first > last) continue;
          if (r.name === name) { if (!own || r.score > own.score) own = r; }
          else if (!near || r.score > near.score) near = r;
        }
        if (own || near) return own || near;
      }
      return best.get(name);
    },
    names: () => [...best.keys()],
  };
  return keeper;
}

// One-to-one rows -> columns with the highest total score (Hungarian). Column per row, -1 if none.
function assign(M) {
  const n = M.length, m = M[0].length, w = Math.max(n, m);
  let top = 0;
  for (const r of M) for (const x of r) if (x > top) top = x;
  const cost = (i, j) => top - (j < m ? M[i][j] : 0);
  const u = new Array(n + 1).fill(0), v = new Array(w + 1).fill(0);
  const p = new Array(w + 1).fill(0), way = new Array(w + 1).fill(0);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Array(w + 1).fill(Infinity), used = new Array(w + 1).fill(false);
    do {
      used[j0] = true;
      const i0 = p[j0];
      let delta = Infinity, j1 = 0;
      for (let j = 1; j <= w; j++) {
        if (used[j]) continue;
        const cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (let j = 0; j <= w; j++) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] !== 0);
    while (j0) { p[j0] = p[way[j0]]; j0 = way[j0]; }
  }
  const col = new Array(n).fill(-1);
  for (let j = 1; j <= m; j++) if (p[j]) col[p[j] - 1] = j - 1;
  return col;
}

// Per-frame scores (in time order) -> the cards shown, in order, each at most once.
// Consecutive frames whose scores point the same way form one card event; then every
// event gets a different card: a deck has no repeats, so a misread that collides with
// a surer read elsewhere falls back to its next best guess. Last, add cards glimpsed in
// a single frame (two cards falling together leave only a blurred frame) when no event
// claimed them.
const SURE = 0.5;   // a frame read at least this confident is never taken for a blur of its neighbours
const SOLID = 3;
const EVENT_PEAK = 0.3;  // an event read below this in every frame is background (the model's 3S guess), not a card    // a card that tops this many frames is in view, not a blur
const topRead = f => Object.keys(f).reduce((p, q) => (p === null || f[q] > f[p] ? q : p), null);
function decodeRiffle(frames, sim, floor, gap) {
  return decodeRiffleTimed(frames, sim, floor, gap).map(o => o.card);
}

// Same, with each card's position ({t, card, first, last}: t is the frame index used for
// ordering, first..last the frames of the event or glimpse it came from), for placing
// empty slots and picking the card's own photo.
function decodeRiffleTimed(frames, sim = 0.3, floor = 0.25, gap = 3) {
  // After the riffle's last sure read, nothing but fingers and the deck's edge is in view:
  // weak reads there are noise (imp.mp4 added 4S 2C 3S from such frames), so drop them.
  let lastSure = -1;
  frames.forEach((f, t) => { const c = topRead(f); if (c !== null && f[c] >= SURE) lastSure = t; });
  if (lastSure >= 0) frames = frames.map((f, t) => (t > lastSure + gap ? {} : f));
  // a weak frame (top read under SURE) between two frames that read the same other card
  // is that card blurring mid-fall, not a new card: drop it
  const top = frames.map(f => { const c = topRead(f); return c !== null && f[c] >= floor ? c : null; });
  frames = frames.map((f, t) => (top[t] && f[top[t]] < SURE && t > 0 && t < frames.length - 1 &&
    top[t - 1] !== null && top[t - 1] === top[t + 1] && top[t - 1] !== top[t]) ? {} : f);
  const names = [...new Set(frames.flatMap(f => Object.keys(f)))].sort();
  const events = [], starts = [], ends = [], peaks = [];
  let cur = null, quiet = 0;
  for (let t = 0; t < frames.length; t++) {
    const f = frames[t];
    const v = names.map(n => f[n] || 0);
    if (!(Math.max(0, ...v) >= floor)) {
      if (++quiet >= gap) cur = null;
      continue;
    }
    quiet = 0;
    let dot = 0, nv = 0, nc = 0;
    if (cur) for (let i = 0; i < v.length; i++) { dot += v[i] * cur[i]; nv += v[i] * v[i]; nc += cur[i] * cur[i]; }
    if (cur && dot / Math.sqrt(nv * nc) >= sim) for (let i = 0; i < v.length; i++) cur[i] += v[i];
    else { cur = v; events.push(cur); starts.push(t); ends.push(t); peaks.push(0); }
    ends[ends.length - 1] = t;
    peaks[peaks.length - 1] = Math.max(peaks[peaks.length - 1], ...v);
  }
  if (!events.length) return [];
  const col = assign(events);
  const out = [], kept = [];   // kept: {first, last, card} of every event that named a card
  // a fallback card needs real support in its event (>= 20% of the event's best score):
  // otherwise a stray repeat of one card would claim another card on next to no evidence
  events.forEach((e, i) => {
    const s = col[i] >= 0 ? e[col[i]] : 0;
    // and the event must be read with some confidence somewhere (EVENT_PEAK): two frames at
    // 0.25-0.27 are the model's background guess (3S), not a card
    if (s > 0 && s >= 0.2 * Math.max(...e) && peaks[i] >= EVENT_PEAK) {
      out.push({ t: starts[i], card: names[col[i]], first: starts[i], last: ends[i] });
      kept.push({ first: starts[i], last: ends[i], card: names[col[i]] });
    }
  });
  const taken = new Set(out.map(o => o.card)), glimpse = new Map();
  const tops = new Map();   // frames in which each card is the top read
  for (const f of frames) {
    const c = topRead(f);
    if (c !== null && f[c] >= floor) tops.set(c, (tops.get(c) || 0) + 1);
  }
  frames.forEach((f, t) => {
    const c = topRead(f);   // only a frame's top read: a runner-up is mostly its shadow (6/9)
    if (c === null) return;
    // a weak read of another card inside a card's event is that card's shadow (9H read as
    // 8H for two frames); a real second card held during an event is read at SURE or more
    if (f[c] < SURE && kept.some(k => k.first <= t && t <= k.last && k.card !== c)) return;
    // a frame that also reads another suit of the same rank is a blur of two
    // same-rank cards passing each other: the rank is sure, the suit is a guess.
    // Not when the card tops several frames: then two cards of that rank are both in view
    // (9H read for 7 frames next to a 4C misread as 9S was dropped by this rule).
    if ((tops.get(c) || 0) < SOLID && Object.keys(f).some(o => o !== c && o.slice(0, -1) === c.slice(0, -1) && f[o] >= 0.1)) return;
    if (!taken.has(c) && f[c] >= floor && f[c] > (glimpse.has(c) ? glimpse.get(c).conf : 0)) glimpse.set(c, { conf: f[c], t });
  });
  // the blurred card is the one leaving, so it goes before the card arriving in that frame
  for (const [card, g] of glimpse) out.push({ t: g.t - 0.5, card, first: g.t, last: g.t });
  return out.sort((p, q) => p.t - q.t || (p.card < q.card ? -1 : 1));
}

// Riffle over? Feed it each frame's scores and time; true once the riffle has clearly
// happened (MIN_FRAMES confident frames covering MIN_CARDS different cards) and nothing
// has been read confidently for QUIET seconds. The rest of the video is then skipped:
// on the six test videos this skips ~20% of frames, loses no card, and drops some
// background misreads after the riffle.
function riffleEnd(strong = 0.8, quiet = 0.6, minFrames = 10, minCards = 8) {
  let last = null, n = 0;
  const cards = new Set();
  return (scores, t) => {
    const c = topRead(scores);
    if (c !== null && scores[c] >= strong) { last = t; n++; cards.add(c); }
    // abs: the video can be read backwards (from its end), then t goes down
    return n >= minFrames && cards.size >= minCards && Math.abs(t - last) >= quiet;
  };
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

// Visit every frame of a video once: fn(canvas, t), return false to stop. A riffled card
// can live in a single frame, so no frame may be skipped.
// Frames are read at most READ_WIDTH wide: the riffle model was trained on 960x540 frames,
// and reading 720p at full size adds suit misreads on blurred frames.
const READ_WIDTH = 960;

// Task 3: video settings picked with the header buttons (0 = Auto).
//   fps: frames per second to analyse; lower than the file's own rate skips frames (faster,
//        can miss cards), higher cannot add frames the file does not have.
//   res: short side, in pixels, frames are read at (no upscaling); Auto = READ_WIDTH wide,
//        the size the riffle model was trained on.
const videoSettings = { fps: 0, res: 0 };
try { Object.assign(videoSettings, JSON.parse(localStorage.getItem('videoSettings') || '{}')); } catch {}
function saveVideoSettings() {
  try { localStorage.setItem('videoSettings', JSON.stringify(videoSettings)); } catch {}
}
function readScale(w, h) {
  return videoSettings.res ? Math.min(1, videoSettings.res / Math.min(w, h)) : Math.min(1, READ_WIDTH / w);
}
// Seeking to each frame makes the browser decode from the last keyframe: cheap for 720p
// (~30 ms) but slow for 4K (~125 ms). Above PLAY_PIXELS, play the video at PLAY_RATE
// instead, pausing on every frame (requestVideoFrameCallback) while it is grabbed: frames
// then decode in order. The model reads frame N while playback fetches N+1; at 0.25x
// that race occasionally hid a frame (pause landing after the next one was shown), at
// 0.125x none in repeated runs. Frames playback still skips are filled in by seeking.
// For 720p, playback is slower than seeking. (Timing the first seeks does not work as a
// probe: they sit next to the first keyframe and are always cheap.)
const PLAY_RATE = 0.125, PLAY_PIXELS = 1920 * 1080;
// Two canvases used in turn: the next frame is drawn into one while the previous one is
// still being read from the other (eachFrame keeps at most one read in flight).
function frameReader(video) {
  const z = readScale(video.videoWidth, video.videoHeight);
  const canvases = [0, 1].map(() => {
    const c = document.createElement('canvas');
    c.width = Math.round(video.videoWidth * z); c.height = Math.round(video.videoHeight * z);
    return c;
  });
  const ctxs = canvases.map(c => c.getContext('2d', { willReadFrequently: true }));
  let flip = 0;
  const small = document.createElement('canvas');
  small.width = 64; small.height = 36;
  const sctx = small.getContext('2d', { willReadFrequently: true });
  let last = null;
  // draw the shown frame; null if it repeats the previous one (identical pixels)
  return () => {
    sctx.drawImage(video, 0, 0, 64, 36);
    const sig = sctx.getImageData(0, 0, 64, 36).data;
    if (last && sig.every((v, i) => v === last[i])) return null;
    last = sig;
    flip ^= 1;
    ctxs[flip].drawImage(video, 0, 0, canvases[flip].width, canvases[flip].height);
    return canvases[flip];
  };
}

// ── Frame-exact decoding with WebCodecs ───────────────────────────────────────
// The fastest and most exact way to visit every frame: demux the file with mp4box.js
// and decode it with the browser's VideoDecoder (hardware), in order, a few frames
// ahead. No seeking or playback timing, so nothing can be skipped, and 4K costs about
// what 720p does. Returns false (nothing read yet) when this is not possible here,
// so the caller falls back to the <video>-based readers below.
const MP4BOX_URL = 'https://cdn.jsdelivr.net/npm/mp4box@0.5.2/dist/mp4box.all.min.js';
async function eachFrameDecoded(video, duration, fn) {
  if (!('VideoDecoder' in window) || !('EncodedVideoChunk' in window)) return false;
  const url = video.currentSrc || video.src;
  if (!url) return false;
  let file, track, samples = [], config;
  try {
    if (!window.MP4Box) await loadScript(MP4BOX_URL);
    const buf = await (await fetch(url)).arrayBuffer();
    file = MP4Box.createFile();
    const info = await new Promise((resolve, reject) => {
      file.onReady = resolve;
      file.onError = reject;
      buf.fileStart = 0;
      file.appendBuffer(buf);
      file.flush();
    });
    track = info.videoTracks && info.videoTracks[0];
    if (!track) return false;
    config = { codec: track.codec, codedWidth: track.video.width, codedHeight: track.video.height };
    const trak = file.getTrackById(track.id);
    for (const entry of trak.mdia.minf.stbl.stsd.entries) {
      const box = entry.avcC || entry.hvcC || entry.vpcC || entry.av1C;
      if (box) {
        const stream = new DataStream(undefined, 0, DataStream.BIG_ENDIAN);
        box.write(stream);
        config.description = new Uint8Array(stream.buffer, 8);   // skip the box header
        break;
      }
    }
    if (!(await VideoDecoder.isConfigSupported(config)).supported) return false;
    file.onSamples = (id, user, list) => { samples.push(...list); };
    file.setExtractionOptions(track.id, null, { nbSamples: Infinity });
    file.start();
    file.flush();
    if (!samples.length) return false;
  } catch (e) {
    console.warn('WebCodecs reader unavailable, using the video element:', e.message || e);
    return false;
  }

  // the browser shows the video rotated by the track matrix (phones store 180°, ±90°)
  const m = track.matrix || [65536, 0, 0, 0, 65536, 0];
  const rot = (Math.round(Math.atan2(m[1], m[0]) * 180 / Math.PI) + 360) % 360;
  const W = track.video.width, H = track.video.height;
  const dispW = rot % 180 ? H : W, dispH = rot % 180 ? W : H;
  const z = readScale(dispW, dispH);
  const canvases = [0, 1].map(() => {
    const c = document.createElement('canvas');
    c.width = Math.round(dispW * z); c.height = Math.round(dispH * z);
    return c;
  });
  const ctxs = canvases.map(c => c.getContext('2d', { willReadFrequently: true }));
  const small = document.createElement('canvas');
  small.width = 64; small.height = 36;
  const sctx = small.getContext('2d', { willReadFrequently: true });
  let flip = 0, lastSig = null;
  const draw = vf => {                      // -> canvas, or null if it repeats the last frame
    const c = canvases[flip ^ 1], ctx = ctxs[flip ^ 1];
    ctx.save();
    ctx.translate(c.width / 2, c.height / 2);
    ctx.rotate(rot * Math.PI / 180);
    const w = rot % 180 ? c.height : c.width, h = rot % 180 ? c.width : c.height;
    ctx.drawImage(vf, -w / 2, -h / 2, w, h);
    ctx.restore();
    sctx.drawImage(c, 0, 0, 64, 36);
    const sig = sctx.getImageData(0, 0, 64, 36).data;
    if (lastSig && sig.every((v, i) => v === lastSig[i])) return null;
    lastSig = sig;
    flip ^= 1;
    return c;
  };

  const queue = [];
  let wake = null, error = null, flushed = false, next = 0, stopped = false, inflight = null;
  const ping = () => { if (wake) { const w = wake; wake = null; w(); } };
  const decoder = new VideoDecoder({
    output: f => { queue.push(f); ping(); },
    error: e => { error = e; ping(); },
  });
  decoder.configure(config);
  const feed = () => {
    while (next < samples.length && decoder.decodeQueueSize < 6 && queue.length < 6) {
      const smp = samples[next++];
      decoder.decode(new EncodedVideoChunk({
        type: smp.is_sync ? 'key' : 'delta',
        timestamp: Math.round(1e6 * smp.cts / smp.timescale),
        duration: Math.round(1e6 * smp.duration / smp.timescale),
        data: smp.data,
      }));
    }
    if (next >= samples.length && flushed === false) {
      flushed = decoder.flush().then(() => { flushed = true; ping(); }, e => { error = e; ping(); });
    }
  };
  try {
    while (!stopped) {
      feed();
      if (error) throw error;
      if (!queue.length) {
        if (flushed === true) break;
        await new Promise(r => { wake = r; });
        continue;
      }
      const vf = queue.shift();
      const t = vf.timestamp / 1e6;
      let canvas = null;
      if (t < duration + 1e-3) canvas = draw(vf);
      vf.close();
      if (!canvas) continue;
      await inflight;                       // read frame N while frame N+1 decodes
      if (stopped) break;
      inflight = Promise.resolve(fn(canvas, t)).then(r => { if (r === false) stopped = true; });
    }
    await inflight;
  } finally {
    queue.forEach(f => f.close());
    if (decoder.state !== 'closed') decoder.close();
  }
  return true;
}

// Every frame's start time, in seconds from the first frame, read from the file's sample
// table (mp4/mov, no decoding); null when the file cannot be parsed. Phones record
// variable frame rate, so the frames are not evenly spaced.
const frameTimesCache = new Map();
function frameTimes(video) {
  const url = video.currentSrc || video.src;
  if (!url) return Promise.resolve(null);
  if (!frameTimesCache.has(url)) frameTimesCache.set(url, readFrameTimes(url));
  return frameTimesCache.get(url);
}
async function readFrameTimes(url) {
  try {
    if (!window.MP4Box) await loadScript(MP4BOX_URL);
    const buf = await (await fetch(url)).arrayBuffer();
    const file = MP4Box.createFile();
    const info = await new Promise((resolve, reject) => {
      file.onReady = resolve;
      file.onError = reject;
      buf.fileStart = 0;
      file.appendBuffer(buf);
      file.flush();
    });
    const track = info.videoTracks && info.videoTracks[0];
    if (!track) return null;
    const samples = file.getTrackById(track.id).samples || [];
    const times = samples.map(s => s.cts / s.timescale).sort((a, b) => a - b);
    if (times.length < 2) return null;
    return times.map(x => x - times[0]);
  } catch (e) {
    console.warn('Could not read frame timing, seeking in 1/480 s steps:', e.message || e);
    return null;
  }
}

// opts.reverse: visit the frames from the last to the first (by seeking; playback cannot
// run backwards). fn still gets each frame's own time, so t goes down.
async function eachFrame(video, duration, fnAll, opts = {}) {
  const reverse = !!opts.reverse;
  // Task 3: with a chosen fps, analyse only frames at least 1/fps apart (others are skipped).
  // At or above the file's own rate nothing is skipped; the tolerance is half a file frame,
  // so phone timestamp jitter does not drop or double frames.
  let fn = fnAll;
  if (videoSettings.fps > 0) {
    const times = await frameTimes(video);
    const fileFps = times && times.length > 1 ? (times.length - 1) / times[times.length - 1] : 0;
    if (!fileFps || videoSettings.fps < fileFps * 0.9) {
      const gap = 1 / videoSettings.fps, tol = fileFps ? 0.5 / fileFps : gap / 10;
      let next = reverse ? Infinity : -Infinity;
      fn = (canvas, t) => {
        if (reverse ? t > next + tol : t < next - tol) return undefined;
        next = reverse ? t - gap : t + gap;
        return fnAll(canvas, t);
      };
    }
  }
  // Off by default: about 2x faster on 4K, but its pixels differ from the <video> element's
  // by 1 brightness step, which reorders borderline reads (14.mp4: 36 right instead of 38).
  if (!reverse && LocalDetect.FAST_DECODE && await eachFrameDecoded(video, duration, fn)) return;
  const draw = frameReader(video);
  let stopped = false, t = 0, inflight = null;
  // Read frame N while the browser fetches frame N+1: fn runs in order, one at a time,
  // but is not awaited before the next frame is grabbed.
  const visit = async at => {
    const canvas = draw();
    if (!canvas) return false;
    await inflight;
    if (stopped) return true;
    inflight = Promise.resolve(fn(canvas, at)).then(r => { if (r === false) stopped = true; });
    return true;
  };
  // Without playback, seek to every frame. With the file's frame times, aim at the middle of
  // each frame (one seek per frame, any frame rate); a seek that still shows the previous
  // frame is retried further in. Without them, seek in 1/480 s steps. (A fixed 1/120 s step
  // read only half of a 240 fps clip.) Repeats are dropped by frameReader.
  const play = !reverse && 'requestVideoFrameCallback' in HTMLVideoElement.prototype &&
    video.videoWidth * video.videoHeight > PLAY_PIXELS;
  if (!play) {
    const times = await frameTimes(video);
    if (times && reverse) {
      for (let i = times.length - 1; i >= 0 && !stopped; i--) {
        const start = times[i], end = i + 1 < times.length ? times[i + 1] : start + (start - times[i - 1]);
        if (start >= duration) continue;
        await seekTo(video, (start + end) / 2);
        if (!await visit(start) && !stopped) {
          await seekTo(video, start + (end - start) * 0.85);
          await visit(start);
        }
      }
    } else if (reverse) {
      for (t = duration - 1 / 960; t >= 0 && !stopped; t -= 1 / 480) {
        await seekTo(video, t);
        await visit(t);
      }
    } else if (times) {
      for (let i = 0; i < times.length && !stopped; i++) {
        const start = times[i], end = i + 1 < times.length ? times[i + 1] : start + (start - times[i - 1]);
        if (start >= duration) break;
        await seekTo(video, (start + end) / 2);
        if (!await visit(start) && !stopped) {
          await seekTo(video, start + (end - start) * 0.85);
          await visit(start);
        }
      }
    } else {
      for (; t < duration && !stopped; t += 1 / 480) {
        await seekTo(video, t);
        await visit(t);
      }
    }
    await inflight;
    return;
  }
  await seekTo(video, 0);
  await visit(0);
  if (stopped) return inflight;
  let last = video.currentTime, step = Infinity;
  video.muted = true;
  video.playbackRate = PLAY_RATE;
  try {
    await new Promise((resolve, reject) => {
      const done = () => { video.removeEventListener('ended', done); resolve(); };
      video.addEventListener('ended', done);
      const onFrame = async (now, md) => {
        video.pause();
        try {
          const at = md.mediaTime, d = at - last;
          if (d > 1e-3) {
            step = Math.min(step, d);
            // frames that playback skipped: seek to each one, then back to this frame
            if (d > 1.5 * step) {
              // frame times are not evenly spaced: aim inside the skipped frame, not at its start
              for (let s = last + step; !stopped && s < at - step / 2; s += step) {
                await seekTo(video, s + step / 4);
                if (!await visit(s)) {
                  await seekTo(video, s + step / 2);
                  await visit(s);
                }
              }
              await seekTo(video, at + step / 4);
            }
            // the element can still show the previous frame when the callback for a new one
            // fires: the grab then repeats it and is dropped. Seek to the frame and grab again.
            if (!stopped && !await visit(at)) {
              await seekTo(video, at + Math.min(step, 1 / 120) / 4);
              if (!await visit(at)) {
                await seekTo(video, at + Math.min(step, 1 / 120) / 2);
                await visit(at);
              }
            }
            last = at;
          }
          if (stopped || at >= duration - 1e-3) return done();
          video.requestVideoFrameCallback(onFrame);
          await video.play();
        } catch (e) { reject(e); }
      };
      video.requestVideoFrameCallback(onFrame);
      video.play().catch(reject);
    });
    // 'ended' can fire before the callbacks for the last frames: seek through the rest
    if (isFinite(step)) {
      for (let s = last + step; !stopped && s < duration; s += step) {
        await seekTo(video, s);
        await visit(s);
      }
    }
    await inflight;
  } finally {
    video.pause();
    video.playbackRate = 1;
  }
}

// Fallback without requestVideoFrameCallback: seek in half-frame steps (fixed 1/60 s steps
// skip or repeat frames when the clip is not exactly 60 fps) and drop repeats.
async function eachFrameBySeek(video, duration, fn) {
  const draw = frameReader(video);
  for (let t = 0; t < duration; t += 1 / 120) {
    await seekTo(video, t);
    const canvas = draw();
    if (canvas && await fn(canvas, t) === false) return;
  }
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
  if (opts.riffle) {
    // shortcut: two detections per frame in wasm, so minutes per clip; use WebGPU if that matters
    const over = opts.wholeVideo ? () => false : riffleEnd();
    await eachFrame(video, duration, async (frame, t) => {
      const scores = await mosaicRead(frame);
      const name = Object.keys(scores).reduce((p, q) => (p && scores[p] >= scores[q] ? p : q), null);
      const hit = name && scores[name] >= 0.25;
      perFrame.push({ t, card: hit ? name : null, score: hit ? scores[name] : 0, scores });
      if (over(scores, t)) return false;   // riffle done: skip the rest
    });
    const info = await videoInfo(video);
    return { sequence: decodeRiffle(perFrame.map(f => f.scores)), frames: perFrame, info, about: describeVideo(info) };
  }
  for (let t = 0; t <= duration; t += step) {
    await seekTo(video, t);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const best = pickBest(await detectCanvas(canvas, conf), conf, preferTop);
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

// Task 3: the file's real properties, and a one-line summary against the chosen settings.
async function videoInfo(video) {
  const times = await frameTimes(video);
  const w = video.videoWidth, h = video.videoHeight;
  const info = { width: w, height: h, short: Math.min(w, h), frames: null, fps: null };
  if (times && times.length > 1) {
    info.frames = times.length;
    info.fps = (times.length - 1) / times[times.length - 1];
  }
  return info;
}
function describeVideo(info) {
  const parts = [`File: ${info.short}p` + (info.fps ? ` · ${Math.round(info.fps)} fps · ${info.frames} frames` : '')];
  const fps = videoSettings.fps, res = videoSettings.res;
  const readFps = fps && info.fps ? Math.min(fps, info.fps) : (fps || info.fps);
  const readRes = res ? Math.min(res, info.short) : Math.round(info.short * readScale(info.width, info.height));
  parts.push(`Reading: ${readFps ? Math.round(readFps) + ' fps' : 'every frame'}, ${readRes}p`);
  if (fps && info.fps && fps > info.fps * 1.1) {
    parts.push(`⚠ the file is only ${Math.round(info.fps)} fps, so ${fps} fps is not possible: record at ${fps} fps and send the original file (cable, Quick Share), not through WhatsApp/Messenger`);
  }
  if (res && res > info.short) parts.push(`⚠ the file is only ${info.short}p`);
  return parts.join('  ·  ');
}

window.LocalDetect = { SPOTS: 2, videoSettings, saveVideoSettings, videoInfo, describeVideo, FAST_DECODE: false, load, readVideo, detectCanvas, collapse, NAMES, debugImage, RIFFLE_MODELS,
                       mosaicRead, decodeRiffle, decodeRiffleTimed, assign, eachFrame, eachFrameBySeek, photoKeeper, riffleEnd, eachFrameDecoded };

/* ── Optional UI: pick a video, read it with the local model ── */
function mountUI() {
  const header = document.querySelector('.header-controls');
  if (!header) return;
  const out = document.createElement('div');
  out.id = 'local-read-result';
  out.style.cssText = 'position:fixed;left:12px;bottom:12px;max-width:90vw;padding:8px 12px;' +
    'background:#111;color:#eee;border:1px solid #444;border-radius:6px;font:13px monospace;display:none;z-index:9999';
  document.body.appendChild(out);
  const show = (msg) => { out.textContent = msg; out.style.display = 'block'; };

  // Task 3: FPS / resolution buttons used by both video uploads (Video and Riffle Video).
  const bar = document.createElement('div');
  bar.className = 'video-settings';
  const groups = [
    { key: 'fps', label: 'FPS', options: [[0, 'Auto'], [240, '240'], [120, '120'], [60, '60']],
      tip: 'Frames per second to analyse. Auto = every frame in the file. Lower = faster but can miss cards; higher than the file has cannot add frames.' },
    { key: 'res', label: 'Res', options: [[0, 'Auto'], [1080, '1080p'], [720, '720p']],
      tip: 'Size each frame is read at. Auto = 960 px wide, what the card model was trained on (recommended). Never upscales.' },
  ];
  for (const g of groups) {
    const wrap = document.createElement('div');
    wrap.className = 'video-settings-group';
    wrap.title = g.tip;
    wrap.innerHTML = `<span>${g.label}:</span>`;
    for (const [value, text] of g.options) {
      const b = document.createElement('button');
      b.className = 'vs-btn' + (videoSettings[g.key] === value ? ' active' : '');
      b.textContent = text;
      b.addEventListener('click', () => {
        videoSettings[g.key] = value;
        saveVideoSettings();
        wrap.querySelectorAll('button').forEach(x => x.classList.toggle('active', x === b));
      });
      wrap.appendChild(b);
    }
    bar.appendChild(wrap);
  }
  header.appendChild(bar);

  const readers = [
    { id: 'riffle', label: '&#128247; Riffle Video', title: 'Read cards from a riffle video with the offline riffle model.\nFilming tips: 1080p or 720p at 120 fps reads 4-8x faster than 4K; keep every card corner (rank + suit) in view, not under the thumb; good light; keep this tab open while it reads.',
      models: RIFFLE_MODELS, opts: { riffle: true } },
  ];
  for (const r of readers) {
    const btn = document.createElement('button');
    btn.className = 'preset-btn scan-btn';
    btn.id = 'btn-' + r.id;
    btn.innerHTML = r.label;
    btn.title = r.title;
    header.appendChild(btn);

    const input = document.createElement('input');
    input.id = r.id + '-video-input';
    input.type = 'file';
    input.accept = 'video/*';
    input.hidden = true;
    document.body.appendChild(input);

    btn.addEventListener('click', () => input.click());
    input.addEventListener('change', async () => {
      const file = input.files && input.files[0];
      if (!file) return;
      btn.disabled = true;
      btn.textContent = 'Reading…';
      show('Loading model…');
      try {
        await load(r.models);
        const url = URL.createObjectURL(file);
        const res = await readVideo(url, r.opts);
        setTimeout(() => URL.revokeObjectURL(url), 5000);
        show((res.sequence.length
          ? 'Local read, top to bottom (' + res.sequence.length + '): ' + res.sequence.slice().reverse().join(' ')
          : 'Local read: no cards found') + (res.about ? '\n' + res.about : ''));
      } catch (e) {
        show('Local read failed: ' + e.message);
      }
      btn.disabled = false;
      btn.innerHTML = r.label;
    });
  }
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mountUI);
else mountUI();
})();
