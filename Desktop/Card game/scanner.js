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
    <div id="scanner-photos" hidden></div>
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
const photosEl = overlay.querySelector('#scanner-photos');

/* Under the video: the clearest photo of each card read, in deal order, labelled with
   what the app read, so every read can be checked by eye. Click a photo to jump the
   video to that moment (paused) and check it there. */
function photoFigure(name, p, label) {
  const id = classToCardId(name);
  const fig = document.createElement('figure');
  fig.className = 'scan-photo';
  if (p) {
    fig.title = `Show this moment in the video (${p.t.toFixed(2)} s)`;
    fig.addEventListener('click', () => {
      video.pause();
      video.controls = true;               // step around the moment with the video controls
      video.currentTime = p.t;
      photosEl.querySelectorAll('.scan-photo.selected').forEach(f => f.classList.remove('selected'));
      fig.classList.add('selected');
      video.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    });
    const img = document.createElement('img');
    img.src = p.canvas.toDataURL('image/jpeg', 0.85);
    img.alt = name;
    fig.appendChild(img);
  }
  const cap = document.createElement('figcaption');
  const { rank, suit } = id ? parseId(id) : { rank: name, suit: '' };
  cap.className = clr(suit);
  cap.textContent = `${label}${rank}${suit}` + (p ? ` · ${Math.round(p.conf * 100)}% · ${p.t.toFixed(2)}s` : ' · no photo');
  fig.appendChild(cap);
  if (p && p.conf < 0.5) fig.classList.add('unsure');   // weak read: worth a look
  return fig;
}

function showPhotos(names, photos) {
  photosEl.innerHTML = '';
  photosEl.hidden = !names.length;
  names.forEach((name, i) => photosEl.appendChild(photoFigure(name, photos.get(name), `${i + 1}. `)));
  // every other card the model glimpsed, however weakly, in time order
  const counted = new Set(names);
  const others = photos.names().filter(n => !counted.has(n)).sort((a, b) => photos.get(a).t - photos.get(b).t);
  if (!others.length) return;
  const head = document.createElement('div');
  head.className = 'scan-photos-head';
  head.textContent = `Also seen, not counted (${others.length})`;
  photosEl.appendChild(head);
  others.forEach(name => photosEl.appendChild(photoFigure(name, photos.get(name), '')));
}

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
  photosEl.hidden = true;            // the photo strip is for uploaded videos only
  video.controls = false;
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
videoBtn.title = 'Upload a video of the deal: cards are split between players and the board, then the winner is shown.\n' +
  'Filming tips: 1080p or 720p at 120 fps reads 4-8x faster than 4K; keep every card corner (rank + suit) in view, not under the thumb; good light; keep this tab open while it reads.';
document.querySelector('.header-controls').appendChild(videoBtn);

videoBtn.addEventListener('click', () => { fileInput.value = ''; fileInput.click(); });
fileInput.addEventListener('change', () => { if (fileInput.files[0]) processVideo(fileInput.files[0]); });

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

async function processVideo(file) {
  const job = ++videoJob;

  overlay.hidden = false;
  added.innerHTML = '';
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  video.srcObject = null;

  // Uploaded videos are read with the riffle reader in localdetect.js (offline, no key).
  setMsg('Loading card model…');
  try { await LocalDetect.load(LocalDetect.RIFFLE_MODELS); }
  catch (err) { setMsg('Could not load the card model: ' + (err.message || err)); return; }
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

  // A riffled card can show in a single frame, so every frame is read.
  // shortcut: ~0.7 s per frame in wasm, so minutes per clip; use WebGPU if that matters
  const frames = [];                 // per-frame {card: confidence}
  const photos = LocalDetect.photoKeeper();   // clearest index photo per card
  showPhotos([], photos);
  video.controls = false;            // controls come back when a photo is clicked
  let order = [];                    // card ids in the order shown
  let inferErrors = 0, lastError = '';
  const decodeNow = () => {
    order = LocalDetect.decodeRiffle(frames).map(classToCardId).filter(Boolean);
    added.innerHTML = '';
    order.forEach(id => addChip(id));
  };

  await LocalDetect.eachFrame(video, duration, async (frame, t) => {
    if (job !== videoJob) return false;    // closed or replaced
    try {
      photos.at = t;
      frames.push(await LocalDetect.mosaicRead(frame, photos.offer));
    } catch (err) {
      frames.push({});
      inferErrors++;
      lastError = (err && (err.message || err)) + '';
      console.error('inference failed:', err);
    }
    if (job !== videoJob) return false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (frames.length % 15 === 0) decodeNow();
    setMsg(`Reading video… ${Math.min(100, Math.round((t / duration) * 100))}%  ·  ${order.length} cards found` +
           (video.videoWidth > 1920 ? '  ·  4K video: 1080p would read faster' : ''));
  });
  if (job !== videoJob) return;
  decodeNow();
  showPhotos(LocalDetect.decodeRiffle(frames), photos);

  const playable = order.filter(allowedByPreset);
  if (playable.length === 0) {
    let why;
    if (inferErrors)        why = `the model failed ${inferErrors}× (${lastError || 'unknown error'})`;
    else if (order.length)  why = `it recognised ${order.length} card(s) but none survived the current deck filter`;
    else                    why = `the model detected nothing across ${Math.round(duration)}s of video`;
    setMsg(`No cards recognised — ${why}. Keep every card corner (rank + suit) in view, use brighter light, or riffle slower.`);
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
