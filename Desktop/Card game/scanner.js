/* ── Camera card scanner ─────────────────────────────────────────────────────
   Uses Roboflow's inferencejs to run a public 52-card detection model in the
   browser, on the phone's camera feed. Every card it confidently recognises is
   fed into the game exactly as if it had been tapped in the deck (onCardClick),
   so players / Blank / Table targets and Undo/Redo all behave the same.

   Loaded as a plain script after main.js (works from file:// too); it uses main.js's globals (onCardClick,
   isPlaced, cid, DECK_PRESETS, activeDeckPreset). ── */

(() => {
const SCANNER_CONFIG = {
  // Your Roboflow *publishable* key (Settings → API Keys → Publishable). It is
  // meant to be public. Leave empty to be asked for it in the browser instead.
  publishableKey: '',
  model: 'playing-cards-ow27d',   // Roboflow Universe: augmented-startups/playing-cards
  version: 4,                     // v4 = YOLOv8; v1 is an old format inferencejs can’t load
  scoreThreshold: 0.25,           // lower = finds more cards (a bit more noise)
  confirmFrames: 3,               // card must be seen in this many of …
  windowFrames: 5,                // … the last N frames before it's added
};

const INFERENCEJS_URL = 'https://unpkg.com/inferencejs@1.3.0/dist/inference.es.js';
const KEY_STORAGE = 'roboflowPublishableKey';

const SUIT_LETTERS = { S: '♠', H: '♥', C: '♣', D: '♦' };

let engine = null;
let workerId = null;
let stream = null;
let running = false;
let recentFrames = [];        // array of Set(cardId) for the last few frames
let addedThisSession = new Set();

/* ── Key handling ── */
function readStoredKey() {
  try { return localStorage.getItem(KEY_STORAGE) || ''; } catch { return ''; }
}
function storeKey(key) {
  try { localStorage.setItem(KEY_STORAGE, key); } catch { /* private mode */ }
}
function getKey(forceAsk = false) {
  if (SCANNER_CONFIG.publishableKey && !forceAsk) return SCANNER_CONFIG.publishableKey;
  let key = forceAsk ? '' : readStoredKey();
  if (!key) {
    key = (prompt('Paste your Roboflow publishable key (starts with "rf_"):', readStoredKey()) || '').trim();
    if (key) storeKey(key);
  }
  return key;
}

/* ── Model class label → game card id "10|♥".
      Tolerant of the many formats detectors use: "10H", "10h", "10 of Hearts",
      "ten_hearts", "AS", "ace of spades", "QS", "♠A", etc. ── */
const SUIT_WORDS = {
  s: 'S', spade: 'S', spades: 'S',
  h: 'H', heart: 'H', hearts: 'H',
  c: 'C', club: 'C', clubs: 'C',
  d: 'D', diamond: 'D', diamonds: 'D',
};
const RANK_WORDS = {
  a: 'A', ace: 'A', k: 'K', king: 'K', q: 'Q', queen: 'Q', j: 'J', jack: 'J',
  t: '10', ten: '10', '10': '10', two: '2', three: '3', four: '4', five: '5',
  six: '6', seven: '7', eight: '8', nine: '9',
};

function classToCardId(cls) {
  let s = String(cls).toLowerCase()
    .replace(/♠/g, ' s ').replace(/♥/g, ' h ')
    .replace(/♣/g, ' c ').replace(/♦/g, ' d ');
  const tokens = s.split(/[^a-z0-9]+/).filter(Boolean);

  let rank = null, suit = null;
  for (const t of tokens) {
    if (!suit && SUIT_WORDS[t]) suit = SUIT_WORDS[t];
    if (!rank) {
      if (RANK_WORDS[t]) rank = RANK_WORDS[t];
      else if (/^(10|[2-9])$/.test(t)) rank = t;
      else {
        const m = /^(10|[2-9tajqk])([shcd])$/.exec(t);   // compact "10h", "as"
        if (m) { rank = m[1] === 't' ? '10' : m[1].toUpperCase(); if (!suit) suit = m[2].toUpperCase(); }
      }
    }
  }
  if (!rank || !suit) return null;
  return cid(SUIT_LETTERS[suit], rank);
}

function allowedByPreset(cardId) {
  const filter = DECK_PRESETS[activeDeckPreset];
  return !filter || filter.has(parseId(cardId).rank);
}

/* ── Local YOLO reader (onnxruntime-web) ──────────────────────────────────
   Runs the detector trained on the deck against sampled video frames. This
   is what actually reads uploaded videos — no cloud/Roboflow needed. */
let _ortPromise = null;
function loadOrt() {
  if (_ortPromise) return _ortPromise;
  _ortPromise = new Promise((resolve, reject) => {
    if (window.ort) { resolve(window.ort); return; }
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/ort.min.js';
    s.onload = () => resolve(window.ort);
    s.onerror = () => reject(new Error('Could not load onnxruntime-web (check internet)'));
    document.head.appendChild(s);
  });
  return _ortPromise;
}
let _yoloSession = null, _yoloLabels = null;
let _yCanvas = null, _yctx = null;
async function ensureYolo() {
  if (_yoloSession) return _yoloSession;
  const ort = await loadOrt();
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/';
  if (!_yoloLabels) {
    const r = await fetch('models/cards_yolo_labels.json');
    if (!r.ok) throw new Error('Could not load card model labels');
    _yoloLabels = await r.json();
  }
  setMsg('Loading card model…');
  _yoloSession = await ort.InferenceSession.create(
    'models/cards_yolo.onnx', { executionProviders: ['wasm'] });
  return _yoloSession;
}
function _iou(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const ua = (a.x2-a.x1)*(a.y2-a.y1) + (b.x2-b.x1)*(b.y2-b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}
async function yoloInfer(video, confThr) {
  confThr = confThr || 0.45;
  const sess = await ensureYolo();
  const ort = window.ort;
  const VW = video.videoWidth || 720, VH = video.videoHeight || 1280, S = 640;
  if (!_yCanvas) {
    _yCanvas = document.createElement('canvas'); _yCanvas.width = S; _yCanvas.height = S;
    _yctx = _yCanvas.getContext('2d', { willReadFrequently: true });
  }
  const scale = Math.min(S / VW, S / VH), dw = VW * scale, dh = VH * scale;
  _yctx.fillStyle = 'rgb(114,114,114)'; _yctx.fillRect(0, 0, S, S);
  _yctx.drawImage(video, (S - dw) / 2, (S - dh) / 2, dw, dh);
  const img = _yctx.getImageData(0, 0, S, S).data;
  const area = S * S, data = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    data[i] = img[i*4] / 255;
    data[area + i] = img[i*4+1] / 255;
    data[2*area + i] = img[i*4+2] / 255;
  }
  const input = new ort.Tensor('float32', data, [1, 3, S, S]);
  const feeds = {}; feeds[sess.inputNames[0]] = input;
  const outMap = await sess.run(feeds);
  const out = outMap[sess.outputNames[0]];
  const o = out.data, C = _yoloLabels.length, A = out.dims[2];
  const dets = [];
  for (let a = 0; a < A; a++) {
    let best = 0, ci = -1;
    for (let c = 0; c < C; c++) { const s = o[(4 + c) * A + a]; if (s > best) { best = s; ci = c; } }
    if (ci < 0 || best < confThr) continue;
    const cx = o[a], cy = o[A + a], w = o[2*A + a], h = o[3*A + a];
    dets.push({ ci, score: best, x1: cx-w/2, y1: cy-h/2, x2: cx+w/2, y2: cy+h/2 });
  }
  dets.sort((p, q) => q.score - p.score);
  const keep = [];
  for (const d of dets) {
    let ok = true;
    for (const k of keep) { if (_iou(d, k) > 0.45) { ok = false; break; } }
    if (ok) keep.push(d);
    if (keep.length >= 10) break;
  }
  return keep.map(d => ({ class: _yoloLabels[d.ci], confidence: d.score }));
}

/* ── UI ── */
const overlay = document.createElement('div');
overlay.id = 'scanner-overlay';
overlay.hidden = true;
overlay.innerHTML = `
  <div class="scanner-box">
    <div class="scanner-view">
      <video id="scanner-video" playsinline muted></video>
      <canvas id="scanner-canvas"></canvas>
    </div>
    <div class="scanner-info">
      <div id="scanner-msg">Starting camera…</div>
      <div id="scanner-added"></div>
    </div>
    <div class="scanner-actions">
      <button class="preset-btn" id="scanner-key">Change key</button>
      <button class="preset-btn" id="scanner-undo">Undo</button>
      <button class="preset-btn active" id="scanner-close">Done</button>
    </div>
  </div>`;
document.body.appendChild(overlay);

const video  = overlay.querySelector('#scanner-video');
const canvas = overlay.querySelector('#scanner-canvas');
const ctx    = canvas.getContext('2d');
const msg    = overlay.querySelector('#scanner-msg');
const added  = overlay.querySelector('#scanner-added');

const scanBtn = document.createElement('button');
scanBtn.className = 'preset-btn scan-btn';
scanBtn.id = 'btn-scan';
scanBtn.innerHTML = '&#128247; Scan';
document.querySelector('.header-controls').appendChild(scanBtn);

scanBtn.addEventListener('click', openScanner);
overlay.querySelector('#scanner-close').addEventListener('click', closeScanner);
overlay.querySelector('#scanner-undo').addEventListener('click', () => {
  undoLastChange();
  const chips = added.querySelectorAll('.scan-chip:not(.skipped)');
  chips[chips.length - 1]?.classList.add('undone');
});
overlay.querySelector('#scanner-key').addEventListener('click', async () => {
  const key = getKey(true);
  if (!key) return;
  await stopModel();
  startModel(key);
});

function setMsg(text) { msg.textContent = text; }

function addChip(cardId, note) {
  const { rank, suit } = parseId(cardId);
  const chip = document.createElement('span');
  chip.className = `scan-chip ${clr(suit)}${note ? ' skipped' : ''}`;
  chip.textContent = `${rank}${suit}${note ? ' · ' + note : ''}`;
  added.appendChild(chip);
  added.scrollLeft = added.scrollWidth;
}

/* ── Open / close ── */
async function openScanner() {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    alert('The camera needs the site to be opened over https:// (or on localhost).');
    return;
  }
  const key = getKey();
  if (!key) return;

  overlay.hidden = false;
  added.innerHTML = '';
  recentFrames = [];
  addedThisSession = new Set();

  try {
    setMsg('Starting camera…');
    stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    setMsg('Could not open the camera: ' + (err.message || err.name));
    return;
  }

  running = true;
  if (!workerId) await startModel(key);
  else { setMsg('Point the camera at the cards'); loop(); }
}

function closeScanner() {
  running = false;
  videoJob++;                       // cancels a video that's still being read
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); video.load(); }
  overlay.hidden = true;
}

/* ── Video upload: read every card in a recorded video, deal them in the order
     they first appear (players in rotation up to the Cards limit, then the
     Blank Cards = board), and let Winner Order show who wins. ── */
const VIDEO_SAMPLE_FPS = 10;  // matches card dwell (~0.5s/card → several frames each)
const VIDEO_CONFIRM    = 2;   // require the card to appear on 2 nearby samples
const VIDEO_WINDOW     = 3;   // … over the last few checked frames
let videoJob = 0;

const fileInput = document.createElement('input');
fileInput.type = 'file';
fileInput.accept = 'video/*';
fileInput.hidden = true;
document.body.appendChild(fileInput);

const videoBtn = document.createElement('button');
videoBtn.className = 'preset-btn scan-btn';
videoBtn.id = 'btn-video';
videoBtn.innerHTML = '&#127902; Video';
videoBtn.title = 'Upload a video of the deal: cards are split between players and the board, then the winner is shown';
document.querySelector('.header-controls').appendChild(videoBtn);

videoBtn.addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });
fileInput.addEventListener('change', () => { if (fileInput.files[0]) processVideo(fileInput.files[0]); });

/* ── Manual deal entry: type the cards in deal order and run the same
   Hold'em deal + winner logic. Handy when a video can't be recognised. ── */
const entryBtn = document.createElement('button');
entryBtn.className = 'preset-btn scan-btn';
entryBtn.id = 'btn-entry';
entryBtn.innerHTML = '&#9000; Enter';
entryBtn.title = 'Type the cards in deal order (e.g. AS KH 10D 7C)';
document.querySelector('.header-controls').appendChild(entryBtn);

entryBtn.addEventListener('click', () => {
  const txt = prompt('Cards in deal order (rank + suit, e.g. AS KH 10D 7C):', '');
  if (!txt) return;
  const ids = txt.trim().split(/[\s,]+/).map(classToCardId).filter(Boolean);
  if (!ids.length) { alert('No valid cards. Use forms like AS, KH, 10D, 7C.'); return; }

  const playable = ids.filter(allowedByPreset);
  const dealt = dealHoldem(playable);
  let msg = `Hold'em: ${dealt.players} players × 2 hole cards, ${dealt.board} on the board`;
  if (dealt.have < dealt.need) msg += ` (only ${dealt.have}/${dealt.need} cards given)`;
  const results = computeWinners();
  if (results.length) {
    const w = results[0];
    const name = (labelNames[w.index] !== undefined && labelNames[w.index] !== '')
      ? labelNames[w.index] : `Player ${w.index + 1}`;
    msg += `. Winner: ${name} — ${HAND_NAMES[w.best.category]}`;
  }
  alert(msg + '.');
});

function waitFor(el, event) {
  return new Promise((resolve, reject) => {
    const ok  = () => { el.removeEventListener('error', bad); resolve(); };
    const bad = () => { el.removeEventListener(event, ok); reject(new Error('This video format can’t be read by the browser')); };
    el.addEventListener(event, ok, { once: true });
    el.addEventListener('error', bad, { once: true });
  });
}

/* Some recordings (especially MediaRecorder webm) report duration as Infinity
   or NaN. Seeking far ahead forces the browser to compute the real length. */
function getVideoDuration(el) {
  if (isFinite(el.duration) && el.duration > 0) return Promise.resolve(el.duration);
  return new Promise(resolve => {
    let timer = null;
    const cleanup = () => { el.removeEventListener('durationchange', on); clearTimeout(timer); };
    const on = () => { if (isFinite(el.duration) && el.duration > 0) { cleanup(); resolve(el.duration); } };
    el.addEventListener('durationchange', on);
    timer = setTimeout(() => { cleanup(); resolve(el.duration); }, 3000);
    try { el.currentTime = 1e7; } catch { /* ignore */ }
  });
}

/* ── Frame prep for video inference: find the bright card, crop to it and
   letterbox into a 640×640 bitmap. A small card in a wide frame becomes a
   large card for the model, which greatly improves detection. ── */
const _work = document.createElement('canvas');
const _workCtx = _work.getContext('2d', { willReadFrequently: true });
const _out = document.createElement('canvas');
_out.width = 640; _out.height = 640;
const _outCtx = _out.getContext('2d');

function detectCardBox(video) {
  const W = 240;
  const H = Math.max(1, Math.round(video.videoHeight * W / video.videoWidth));
  if (!H || !W) return null;
  _work.width = W; _work.height = H;
  _workCtx.drawImage(video, 0, 0, W, H);
  const data = _workCtx.getImageData(0, 0, W, H).data;
  let minX = W, minY = H, maxX = -1, maxY = -1, count = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const mx = Math.max(r, g, b), mn = Math.min(r, g, b);
      const sat = mx > 0 ? (mx - mn) / mx : 0;
      if (mx > 170 && sat < 0.28) {          // bright, low-saturation = white card
        count++;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
  }
  if (count < W * H * 0.01 || maxX <= minX || maxY <= minY) return null;
  const sx = video.videoWidth / W, sy = video.videoHeight / H;
  const padX = (maxX - minX) * 0.28, padY = (maxY - minY) * 0.28;
  const x0 = Math.max(0, (minX - padX) * sx);
  const y0 = Math.max(0, (minY - padY) * sy);
  const x1 = Math.min(video.videoWidth, (maxX + padX) * sx);
  const y1 = Math.min(video.videoHeight, (maxY + padY) * sy);
  return { x0, y0, w: x1 - x0, h: y1 - y0 };
}

function drawFullFrame(video) {
  _outCtx.fillStyle = '#000';
  _outCtx.fillRect(0, 0, 640, 640);
  const s = Math.min(640 / video.videoWidth, 640 / video.videoHeight);
  const dw = video.videoWidth * s, dh = video.videoHeight * s;
  _outCtx.drawImage(video, 0, 0, video.videoWidth, video.videoHeight,
    (640 - dw) / 2, (640 - dh) / 2, dw, dh);
}

/* Build the 640×640 card crop (or the full frame if no card is found). */
function prepareFrame(video) {
  const box = detectCardBox(video);
  _outCtx.fillStyle = '#000';
  _outCtx.fillRect(0, 0, 640, 640);
  if (box && box.w > 12 && box.h > 12) {
    const scale = Math.min(640 / box.w, 640 / box.h);
    const dw = box.w * scale, dh = box.h * scale;
    _outCtx.filter = 'contrast(1.12)';
    _outCtx.drawImage(video, box.x0, box.y0, box.w, box.h,
      (640 - dw) / 2, (640 - dh) / 2, dw, dh);
    _outCtx.filter = 'none';
  } else {
    drawFullFrame(video);
  }
}

const _rot = document.createElement('canvas');
_rot.width = 640; _rot.height = 640;
const _rotCtx = _rot.getContext('2d');

function rotatedBitmap(deg) {
  if (!deg) return createImageBitmap(_out);
  _rotCtx.setTransform(1, 0, 0, 1, 0, 0);
  _rotCtx.fillStyle = '#000';
  _rotCtx.fillRect(0, 0, 640, 640);
  _rotCtx.translate(320, 320);
  _rotCtx.rotate(deg * Math.PI / 180);
  _rotCtx.drawImage(_out, -320, -320);
  _rotCtx.setTransform(1, 0, 0, 1, 0, 0);
  return createImageBitmap(_rot);
}

/* Run the model on the card crop at several rotations (cards are often
   sideways), and fall back to the full frame. Returns unioned predictions. */
async function inferFrame(video) {
  prepareFrame(video);
  const collected = [];
  for (const deg of [0, 90]) {
    const preds = await engine.infer(workerId, await rotatedBitmap(deg)) || [];
    collected.push(...preds);
  }
  if (collected.length === 0) {
    for (const deg of [180, 270]) {
      const preds = await engine.infer(workerId, await rotatedBitmap(deg)) || [];
      if (preds.length) { collected.push(...preds); break; }
    }
  }
  if (collected.length === 0) {
    drawFullFrame(video);
    const preds = await engine.infer(workerId, await rotatedBitmap(0)) || [];
    collected.push(...preds);
  }
  return collected;
}

/* ── Learned deck templates ────────────────────────────────────────────────
   A reference video shows each card clearly; we store a small grayscale
   template of the card's corner (rank + suit). In a game video, frames the
   model can't read are matched against these templates instead. ──────────── */
const TEMPLATE_KEY = 'deckTemplatesV1';
const TPL = 32;
let deckTemplates = (() => { try { return JSON.parse(localStorage.getItem(TEMPLATE_KEY)) || {}; } catch { return {}; } })();
let tplCache = null;

function saveDeckTemplates() {
  try { localStorage.setItem(TEMPLATE_KEY, JSON.stringify(deckTemplates)); }
  catch (e) { console.warn('Could not save deck templates', e); }
}

function cornerPatch(video, x, y, size) {
  const c = document.createElement('canvas'); c.width = TPL; c.height = TPL;
  const g = c.getContext('2d');
  g.drawImage(video, x, y, size, size, 0, 0, TPL, TPL);
  const d = g.getImageData(0, 0, TPL, TPL).data;
  const gray = new Array(TPL * TPL);
  for (let i = 0; i < gray.length; i++) {
    gray[i] = Math.round(0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]);
  }
  const t = document.createElement('canvas'); t.width = 64; t.height = 64;
  t.getContext('2d').drawImage(c, 0, 0, 64, 64);
  return { gray, thumb: t.toDataURL('image/png') };
}

function normArr(a) {
  let m = 0; for (let i = 0; i < a.length; i++) m += a[i]; m /= a.length;
  let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - m) * (a[i] - m);
  s = Math.sqrt(s / a.length) || 1;
  const o = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) o[i] = (a[i] - m) / s;
  return o;
}

function rotSquare(a, deg) {
  const n = TPL, out = new Array(n * n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let sx = x, sy = y;
    if (deg === 1) { sx = y; sy = n - 1 - x; }
    else if (deg === 2) { sx = n - 1 - x; sy = n - 1 - y; }
    else if (deg === 3) { sx = n - 1 - y; sy = x; }
    out[y * n + x] = a[sy * n + sx];
  }
  return out;
}

function buildTplCache() {
  tplCache = {};
  for (const id in deckTemplates) {
    const raw = deckTemplates[id].data;
    tplCache[id] = [0, 1, 2, 3].map(r => normArr(r === 0 ? raw : rotSquare(raw, r)));
  }
  return tplCache;
}

function ncc(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s / a.length; }

function matchPatch(gray) {
  if (!Object.keys(deckTemplates).length) return null;
  const cache = tplCache || buildTplCache();
  const pn = normArr(gray);
  let best = { score: -1, id: null };
  for (const id in cache) {
    const arrs = cache[id];
    for (let r = 0; r < 4; r++) {
      const s = ncc(pn, arrs[r]);
      if (s > best.score) best = { score: s, id };
    }
  }
  return best;
}

function templateIdsForFrame(video) {
  const ids = new Set();
  if (!Object.keys(deckTemplates).length) return ids;
  const box = detectCardBox(video);
  if (!box || box.w < 24 || box.h < 24) return ids;
  const size = Math.max(16, Math.round(Math.min(box.w, box.h) * 0.6));
  const cands = [
    [box.x0, box.y0],
    [box.x0 + box.w - size, box.y0],
    [box.x0, box.y0 + box.h - size],
    [box.x0 + box.w - size, box.y0 + box.h - size],
    [box.x0 + (box.w - size) / 2, box.y0],
    [box.x0, box.y0 + (box.h - size) / 2],
  ];
  let best = null;
  for (const [sx, sy] of cands) {
    const x = Math.max(0, Math.min(video.videoWidth - size, sx));
    const y = Math.max(0, Math.min(video.videoHeight - size, sy));
    const { gray } = cornerPatch(video, x, y, size);
    const m = matchPatch(gray);
    if (m && (!best || m.score > best.score)) best = m;
  }
  if (best && best.id && best.score >= 0.55) ids.add(best.id);
  return ids;
}

/* ── Learn: register every card from a clear reference video ── */
const learnInput = document.createElement('input');
learnInput.type = 'file'; learnInput.accept = 'video/*'; learnInput.hidden = true;
document.body.appendChild(learnInput);

const learnBtn = document.createElement('button');
learnBtn.className = 'preset-btn scan-btn';
learnBtn.id = 'btn-learn';
learnBtn.innerHTML = '&#127891; Learn';
learnBtn.title = 'Upload a video that shows every card clearly; the app memorises their corners';
document.querySelector('.header-controls').appendChild(learnBtn);

learnBtn.addEventListener('click', () => { learnInput.value = ''; learnInput.click(); });
learnInput.addEventListener('change', () => { if (learnInput.files[0]) learnDeck(learnInput.files[0]); });

async function learnDeck(file) {
  const job = ++videoJob;

  overlay.hidden = false;
  added.innerHTML = '';
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;

  try { await ensureYolo(); } catch (err) { setMsg(err.message); return; }
  if (job !== videoJob) return;

  try {
    video.src = URL.createObjectURL(file);
    video.load();
    await waitFor(video, 'loadeddata');
  } catch (err) { setMsg(err.message); return; }

  const duration = await getVideoDuration(video);
  if (!(duration > 0)) { setMsg('Could not read this video’s length.'); return; }
  try { video.currentTime = 0; await waitFor(video, 'seeked'); } catch { /* ignore */ }

  const learned = new Map();               // id -> {gray, thumb, conf}
  const step = Math.max(1 / 4, duration / 600); // ~4 fps, capped at 600 frames (slower = more cards)

  for (let t = 0; t < duration; t += step) {
    if (job !== videoJob) return;
    video.currentTime = t;
    try { await waitFor(video, 'seeked'); } catch { break; }

    let preds = [];
    try { preds = await yoloInfer(video, 0.30) || []; } catch (e) { /* ignore */ }

    let top = null;
    for (const p of preds) {
      const id = classToCardId(p.class);
      if (!id) continue;
      const conf = p.confidence || 0;
      if (!top || conf > top.conf) top = { id, conf };
    }
    setMsg(`Learning cards… ${Math.round(t / duration * 100)}% · ${learned.size} registered`);

    if (!top || top.conf < 0.2) continue;
    if (learned.has(top.id) && learned.get(top.id).conf >= top.conf) continue;

    const box = detectCardBox(video);
    if (!box) continue;
    const size = Math.max(16, Math.round(Math.min(box.w, box.h) * 0.6));
    const { gray, thumb } = cornerPatch(video, box.x0, box.y0, size);
    learned.set(top.id, { gray, thumb, conf: top.conf });
  }

  deckTemplates = {};
  for (const [id, v] of learned) deckTemplates[id] = { data: v.gray, thumb: v.thumb };
  tplCache = null;
  saveDeckTemplates();

  added.innerHTML = '';
  [...learned.keys()].forEach(id => addChip(id));

  const all = [];
  SUITS.forEach(s => RANKS.forEach(r => all.push(cid(s, r))));
  const missing = all.filter(id => !(id in deckTemplates))
    .map(id => { const { rank, suit } = parseId(id); return rank + suit; });

  setMsg(`Registered ${learned.size}/52 cards.` +
         (missing.length ? ` Missing ${missing.length}: ${missing.join(' ')}.` : ' All 52 registered!') +
         ` Now open a game video — corners are matched against these.`);
}

/* Lighter inference for the Learn pass: the reference cards are upright, so
   try the upright crop first, then the full frame. */
async function learnInfer(video) {
  prepareFrame(video);
  let preds = await engine.infer(workerId, await rotatedBitmap(0)) || [];
  if (preds.length === 0) {
    drawFullFrame(video);
    preds = await engine.infer(workerId, await rotatedBitmap(0)) || [];
  }
  return preds;
}

async function processVideo(file) {
  const job = ++videoJob;

  overlay.hidden = false;
  added.innerHTML = '';
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;

  try { await ensureYolo(); } catch (err) { setMsg(err.message); return; }
  if (job !== videoJob) return;

  try {
    video.src = URL.createObjectURL(file);
    video.load();
    await waitFor(video, 'loadeddata');
  } catch (err) {
    setMsg(err.message);
    return;
  }

  // Force the real duration for recordings that report Infinity/NaN, then rewind.
  const duration = await getVideoDuration(video);
  if (!(duration > 0)) {
    setMsg('Could not read this video’s length. Try re-exporting it as MP4 (H.264).');
    return;
  }
  try { video.currentTime = 0; await waitFor(video, 'seeked'); } catch { /* ignore */ }

  const step = Math.max(1 / VIDEO_SAMPLE_FPS, duration / 600);
  const recent = [];                 // last few frames' Set(cardId)
  const order = [];                  // cards in order of first confirmed sighting
  const known = new Set();
  const labelHits = new Map();       // raw model label → count, for diagnostics
  let inferErrors = 0, lastError = '';

  for (let t = 0; t < duration; t += step) {
    if (job !== videoJob) return;    // closed or replaced
    video.currentTime = t;
    try { await waitFor(video, 'seeked'); } catch { break; }

    let predictions = [];
    try {
      predictions = await yoloInfer(video, 0.45) || [];
    } catch (err) {
      inferErrors++;
      lastError = (err && (err.message || err)) + '';
      console.error('inference failed:', err);
    }
    if (job !== videoJob) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    for (const p of predictions) {
      const c = String(p.class);
      labelHits.set(c, (labelHits.get(c) || 0) + 1);
    }

    // One card per frame during a deal: keep only the most confident read.
    let topId = null, topConf = 0;
    for (const p of predictions) {
      const id = classToCardId(p.class);
      const conf = p.confidence || 0;
      if (id && conf > topConf) { topId = id; topConf = conf; }
    }
    const seen = new Set(topId ? [topId] : []);
    recent.push(seen);
    if (recent.length > VIDEO_WINDOW) recent.shift();
    for (const id of seen) {
      if (known.has(id)) continue;
      if (recent.filter(f => f.has(id)).length >= VIDEO_CONFIRM) {
        known.add(id);
        order.push(id);
        addChip(id);
      }
    }
    setMsg(`Reading video… ${Math.min(100, Math.round((t / duration) * 100))}%  ·  ${order.length} cards found`);
  }

  const playable = order.filter(allowedByPreset);
  if (playable.length === 0) {
    const rawLabels = [...labelHits.entries()]
      .sort((a, b) => b[1] - a[1]).slice(0, 8)
      .map(([c, n]) => `${c}×${n}`).join(', ');
    const matched = [...labelHits.keys()].map(classToCardId).filter(Boolean);
    let why;
    if (inferErrors)                why = `the model failed ${inferErrors}× (${lastError || 'unknown error'})`;
    else if (labelHits.size === 0)  why = `the model detected nothing across ${Math.round(duration)}s of video`;
    else if (matched.length)        why = `it recognised ${matched.length} card(s) (${rawLabels}) but none survived the current deck filter`;
    else                            why = `it saw these labels but none map to a card: ${rawLabels}`;
    setMsg(`No cards recognised — ${why}. Try closer cards, brighter light, or a slower deal.`);
    return;
  }
  const dealt = dealHoldem(playable);

  // Same winner logic as the site: computeWinners() evaluates each player's
  // hole cards + the board (Blank Cards) with Texas Hold'em rules.
  let winnerText = '';
  try {
    const results = computeWinners();
    if (results.length) {
      const w = results[0];
      const name = (labelNames[w.index] !== undefined && labelNames[w.index] !== '')
        ? labelNames[w.index] : `Player ${w.index + 1}`;
      winnerText = ` Winner: ${name} — ${HAND_NAMES[w.best.category]}.`;
    }
  } catch (err) { console.error(err); }

  const short = dealt.have < dealt.need ? ` (only ${dealt.have}/${dealt.need} cards found)` : '';
  setMsg(`Hold'em: ${dealt.players} players × 2 hole cards, ${dealt.board} on the board${short}.`
         + winnerText + ` Winner Order is updated — tap Done to see it.`);
}

/* Start a fresh hand (one Undo restores the previous table) and deal `ids` in
   order: players in rotation up to the Cards limit, then Blank Cards. */
function dealHand(ids) {
  pushHistory();
  Object.keys(assignments).forEach(k => delete assignments[k]);
  Object.keys(splitContents).forEach(k => delete splitContents[k]);
  Object.keys(splitSlots).forEach(k => delete splitSlots[k]);
  headSlots.fill(null);
  rowSlots.fill(null);
  foldedLabels.clear();
  nextLabel = 0;
  activeSplitTarget = null;
  activeHeadTarget  = null;
  activeRowTarget   = null;

  let players = 0, board = 0, unused = 0;
  for (const id of ids) {
    let target = null;
    for (let checked = 0; checked < labelCount; checked++) {
      const candidate = (nextLabel + checked) % labelCount;
      if (countAssigned(candidate) < cardLimit) { target = candidate; break; }
    }
    if (target !== null) {
      assignments[id] = target;
      nextLabel = (target + 1) % labelCount;
      players++;
      continue;
    }
    const blankIdx = headSlots.indexOf(null);
    if (blankIdx === -1) { unused++; continue; }
    headSlots[blankIdx] = id;
    board++;
  }

  renderLabels();
  renderCards();
  updateStatus();
  return { players, board, unused };
}

/* ── Texas Hold'em deal from the ordered card list (the split order).
   Deal 2 hole cards to each player (round-robin), then:
     burn 1 · flop 3 · burn 1 · turn 1 · burn 1 · river 1.
   Burn cards are discarded; the board goes to the Blank Cards slots.
   Total cards needed = players×2 + 8 (5 board + 3 burns). ── */
function dealHoldem(ids) {
  pushHistory();
  Object.keys(assignments).forEach(k => delete assignments[k]);
  Object.keys(splitContents).forEach(k => delete splitContents[k]);
  Object.keys(splitSlots).forEach(k => delete splitSlots[k]);
  headSlots.fill(null);
  rowSlots.fill(null);
  foldedLabels.clear();
  nextLabel = 0;
  activeSplitTarget = null;
  activeHeadTarget  = null;
  activeRowTarget   = null;

  const players = Math.max(2, Math.min(MAX, labelCount));
  let i = 0;

  // 2 hole cards, one round-robin pass per card
  for (let round = 0; round < 2; round++) {
    for (let p = 0; p < players; p++) {
      if (i >= ids.length) continue;
      assignments[ids[i++]] = p;
    }
  }

  const take = () => (i < ids.length ? ids[i++] : null);
  take();                                                    // burn
  for (let b = 0; b < 3; b++) { const c = take(); if (c) headSlots[b] = c; } // flop
  take();                                                    // burn
  { const c = take(); if (c) headSlots[3] = c; }             // turn
  take();                                                    // burn
  { const c = take(); if (c) headSlots[4] = c; }             // river

  cardLimit = 2;          // Hold'em = 2 hole cards per player
  syncCardButtons();
  renderLabels();
  renderCards();
  updateStatus();

  return {
    players,
    need: players * 2 + 8,
    have: ids.length,
    board: headSlots.filter(Boolean).length,
  };
}

/* Load the model once; returns true when it's ready. */
async function ensureModel(key) {
  if (workerId) return true;
  try {
    setMsg('Loading card model… (first time can take ~10 s)');
    if (!engine) {
      const { InferenceEngine } = await import(INFERENCEJS_URL);
      engine = new InferenceEngine();
    }
    workerId = await engine.startWorker(
      SCANNER_CONFIG.model, SCANNER_CONFIG.version, key,
      [{ scoreThreshold: SCANNER_CONFIG.scoreThreshold, iouThreshold: 0.5, maxNumBoxes: 40 }],
    );
    return true;
  } catch (err) {
    console.error(err);
    workerId = null;
    setMsg('Could not load the model. Check your Roboflow key (tap "Change key"). ' + (err.message || ''));
    return false;
  }
}

async function startModel(key) {
  if (!(await ensureModel(key))) return;
  setMsg('Point the camera at the cards');
  loop();
}

async function stopModel() {
  if (engine && workerId) { try { await engine.stopWorker(workerId); } catch {} }
  workerId = null;
}

/* ── Detection loop ── */
async function loop() {
  while (running && workerId) {
    if (video.readyState < 2) { await new Promise(r => setTimeout(r, 100)); continue; }
    let predictions = [];
    try {
      const frame = await createImageBitmap(video);
      predictions = await engine.infer(workerId, frame) || [];
    } catch (err) {
      console.error(err);
      setMsg('Detection error: ' + (err.message || err));
      await new Promise(r => setTimeout(r, 500));
      continue;
    }
    if (!running) break;
    drawBoxes(predictions);
    handlePredictions(predictions);
  }
}

function drawBoxes(predictions) {
  canvas.width  = video.videoWidth;
  canvas.height = video.videoHeight;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.lineWidth = Math.max(2, canvas.width / 300);
  ctx.font = `bold ${Math.max(14, canvas.width / 40)}px Georgia, serif`;
  for (const p of predictions) {
    const { x, y, width, height } = p.bbox;
    ctx.strokeStyle = 'gold';
    ctx.strokeRect(x - width / 2, y - height / 2, width, height);
    const label = `${p.class} ${Math.round(p.confidence * 100)}%`;
    const tw = ctx.measureText(label).width;
    const th = parseInt(ctx.font.match(/\d+/)[0], 10);
    ctx.fillStyle = 'gold';
    ctx.fillRect(x - width / 2, y - height / 2 - th - 4, tw + 8, th + 4);
    ctx.fillStyle = '#000';
    ctx.fillText(label, x - width / 2 + 4, y - height / 2 - 4);
  }
}

function handlePredictions(predictions) {
  // The model often boxes both corners of one card, so de-dupe by class.
  const seen = new Set();
  for (const p of predictions) {
    const id = classToCardId(p.class);
    if (id) seen.add(id);
  }
  recentFrames.push(seen);
  if (recentFrames.length > SCANNER_CONFIG.windowFrames) recentFrames.shift();

  const inView = [...seen].map(id => { const { rank, suit } = parseId(id); return rank + suit; });
  setMsg(inView.length ? 'Seeing: ' + inView.join('  ') : 'Point the camera at the cards');

  for (const id of seen) {
    if (addedThisSession.has(id)) continue;
    const hits = recentFrames.filter(f => f.has(id)).length;
    if (hits < SCANNER_CONFIG.confirmFrames) continue;

    addedThisSession.add(id);
    if (isPlaced(id))          { addChip(id, 'already placed'); continue; }
    if (!allowedByPreset(id))  { addChip(id, 'not in deck');    continue; }

    onCardClick(id);
    if (isPlaced(id)) {
      addChip(id);
      if (navigator.vibrate) navigator.vibrate(60);
    } else {
      addChip(id, 'players full');   // onCardClick had nowhere to put it
    }
  }
}
})();
