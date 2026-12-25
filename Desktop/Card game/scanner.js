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
    <div class="scanner-drag" title="Drag the window from anywhere · double-click here to put it back in the middle · drop a video file on it to read it">⠿ drag anywhere to move · drop a video here<button class="scanner-x scanner-pop" id="scanner-pop" title="Pop out into its own window (move it to another monitor)">⧉</button><button class="scanner-x" id="scanner-x" title="Close this window">✕</button></div>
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
      <button class="preset-btn scanner-stop" id="scanner-stop" hidden title="Stop reading the video: the cards read so far are shown and go into the Custom Table">STOP</button>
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

/* The window can be dragged from anywhere on it (the page behind stays usable): press and
   move more than a few pixels. A press without moving is still a normal click (photos,
   buttons). Buttons and the video's controls bar are not drag handles. Double-click the
   top bar to put the window back in the middle; the position is kept between opens. */
(() => {
  const box = overlay.querySelector('.scanner-box'), bar = overlay.querySelector('.scanner-drag');
  let x = 0, y = 0, start = null, dragging = false, noClickUntil = 0;
  // the click that ends a drag must not click the photo / video under the pointer
  box.addEventListener('click', ev => {
    if (performance.now() < noClickUntil) { ev.stopPropagation(); ev.preventDefault(); }
  }, { capture: true });
  box.addEventListener('dragstart', e => e.preventDefault());   // no native image drag
  const place = () => { box.style.transform = `translate(${x}px, ${y}px)`; };
  const handle = e => {
    if (e.button !== 0 || e.target.closest('button, input, select, textarea, a')) return false;
    if (box.classList.contains('popped')) return false;     // in its own window: move that window instead
    if (e.target === video && video.controls) {
      // keep the bottom strip of the video for its controls (play, seek bar)
      const r = video.getBoundingClientRect();
      if (e.clientY > r.bottom - 48) return false;
    }
    return true;
  };
  box.addEventListener('pointerdown', e => {
    if (!handle(e)) return;
    start = { px: e.clientX, py: e.clientY, x, y, id: e.pointerId };
    dragging = false;
  });
  box.addEventListener('pointermove', e => {
    if (!start || e.pointerId !== start.id) return;
    const dx = e.clientX - start.px, dy = e.clientY - start.py;
    if (!dragging) {
      if (Math.hypot(dx, dy) < 6) return;          // still a click
      dragging = true;
      box.setPointerCapture(e.pointerId);
      box.classList.add('dragging');
    }
    x = start.x + dx;
    y = start.y + dy;
    // keep the top bar on screen so the window can always be grabbed again
    const r = bar.getBoundingClientRect();
    if (r.top < 0) y -= r.top;
    if (r.bottom > innerHeight) y -= r.bottom - innerHeight;
    if (r.right < 60) x += 60 - r.right;
    if (r.left > innerWidth - 60) x -= r.left - (innerWidth - 60);
    place();
  });
  const end = () => {
    if (dragging) {
      noClickUntil = performance.now() + 40;   // the click that ends a drag comes at once
      box.classList.remove('dragging');
    }
    start = null; dragging = false;
  };
  box.addEventListener('pointerup', end);
  box.addEventListener('pointercancel', end);
  bar.addEventListener('dblclick', () => { x = 0; y = 0; place(); });
})();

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
    img.draggable = false;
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

/* Save every photo the app made while reading the video into a folder the user picks
   (Chrome/Edge: File System Access API), next to the shown ones and an index.csv:
     <video> photos <date>/all/f0491_1.892s_s0_9H_91.jpg   every sighting read as a card (>= SEEN_CONF)
                          /shown/05_KS_94_1.05s.jpg       the strip, in deal order
                          /also_seen/9H_90_4.13s.jpg      the 'Also seen, not counted' ones
                          /index.csv                      one row per photo in all/ */
async function savePhotos(names, photos, note, btn) {
  const win = btn.ownerDocument.defaultView || window;   // the popped-out window, if it is there
  if (!win.showDirectoryPicker) {
    note.textContent = ' Saving to a folder needs Chrome or Edge on a computer.';
    return;
  }
  let root;
  try { root = await win.showDirectoryPicker({ id: 'card-photos', mode: 'readwrite' }); }
  catch { return; }                    // picker closed
  btn.disabled = true;
  try {
    const stamp = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
    const dir = await root.getDirectoryHandle(`${videoName.replace(/[\\/:*?"<>|]/g, '_')} photos ${stamp}`, { create: true });
    const write = async (folder, name, blob) => {
      const w = await (await folder.getFileHandle(name, { create: true })).createWritable();
      await w.write(blob);
      await w.close();
    };
    const pct = c => Math.round(c * 100);
    const counted = new Set(names.map(photoKey));
    // the website's photo of this card was taken from this sighting (or this sighting's moment)
    const shownPhotos = names.map(n => photoOf(photos, n)).filter(Boolean);
    const isShown = e => shownPhotos.some(p => p === e || (p.frame === e.frame && p.t === e.t && p.conf === e.conf));
    const all = await dir.getDirectoryHandle('all', { create: true });
    const rows = ['file,first_frame,last_frame,frames,photo_frame,time_s,spot,read,confidence,counted,shown_photo'];
    // only sightings that look like a card: a crop the model read as nothing, or as a card
    // under SEEN_CONF, is fingers / table / the deck's edge (its background guess, 3C 3S 5S)
    const seen = [...photos.all].filter(e => isShown(e) || (e.name !== 'none' && e.conf >= SEEN_CONF))
      .sort((a, b) => a.first - b.first);
    for (let i = 0; i < seen.length; i++) {
      const e = seen[i];
      const file = `f${String(e.first).padStart(4, '0')}-${String(e.last).padStart(4, '0')}_${e.t.toFixed(3)}s_${e.name}_${pct(e.conf)}.jpg`;
      await write(all, file, await e.blob);
      rows.push([file, e.first, e.last, e.last - e.first + 1, e.frame, e.t.toFixed(3), e.k, e.name, e.conf.toFixed(3),
                 counted.has(e.name) ? 'yes' : 'no', isShown(e) ? 'yes' : 'no'].join(','));
      if (i % 50 === 0) note.textContent = ` Saving… ${i}/${seen.length}`;
    }
    const jpeg = c => new Promise(res => c.toBlob(res, 'image/jpeg', 0.9));
    const shown = await dir.getDirectoryHandle('shown', { create: true });
    for (const [i, item] of names.entries()) {
      const n = photoKey(item), p = photoOf(photos, item);
      if (p) await write(shown, `${String(i + 1).padStart(2, '0')}_${n}_${pct(p.conf)}_${p.t.toFixed(2)}s.jpg`, await jpeg(p.canvas));
    }
    const others = alsoSeen(photos, counted);
    if (others.length) {
      const also = await dir.getDirectoryHandle('also_seen', { create: true });
      for (const n of others) {
        const p = photos.get(n);
        await write(also, `${n}_${pct(p.conf)}_${p.t.toFixed(2)}s.jpg`, await jpeg(p.canvas));
      }
    }
    await write(dir, 'index.csv', new Blob([rows.join('\n') + '\n'], { type: 'text/csv' }));
    note.textContent = ` Saved ${seen.length} sightings (+${names.length} shown) to "${dir.name}".`;
  } catch (err) {
    note.textContent = ' Could not save: ' + (err.message || err);
  } finally {
    btn.disabled = false;
  }
}

// An item is a card name, or a decoded card {card, first, last}: the photo then comes
// from the frames that card was actually read in, not from anywhere else it was misread.
// A read under this is the model's guess on background (fingers, table, the deck's edge
// read as 3C/3S/5S at 0.2-0.45 in imp.mp4), not a card: such crops are not saved in /all
// and do not appear under 'Also seen'.
const SEEN_CONF = 0.5;
const alsoSeen = (photos, counted) => photos.names().filter(n => !counted.has(n) && photos.get(n).conf >= SEEN_CONF);
const photoKey = x => (typeof x === 'string' ? x : x.card);
const photoOf = (photos, x) => (typeof x === 'string' ? photos.get(x) : photos.get(x.card, x.first, x.last));
function showPhotos(names, photos) {
  photosEl.innerHTML = '';
  photosEl.hidden = !names.length;
  if (names.length) {
    const bar = document.createElement('div');
    bar.className = 'scan-photos-head';
    const btn = document.createElement('button');
    btn.className = 'preset-btn';
    btn.textContent = '📁 Save photos to folder';
    btn.title = 'Choose a folder: every photo the app made of the cards is saved there, ' +
                'with the shown ones and a list (index.csv) to compare with this page';
    const note = document.createElement('span');
    note.className = 'scan-save-note';
    btn.addEventListener('click', () => savePhotos(names, photos, note, btn));
    bar.append(btn, note);
    photosEl.appendChild(bar);
  }
  names.forEach((item, i) => photosEl.appendChild(photoFigure(photoKey(item), photoOf(photos, item), `${i + 1}. `)));
  // every other card the model glimpsed, however weakly, in time order
  const counted = new Set(names.map(photoKey));
  const others = alsoSeen(photos, counted).sort((a, b) => photos.get(a).t - photos.get(b).t);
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
// Done keeps the window (video, photos) on screen so it can be moved aside and reused;
// only the live camera stops. ✕ on the bar closes it.
overlay.querySelector('#scanner-close').addEventListener('click', () => {
  running = false;
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; }
  setMsg('Drop another video here, or press 🎞 Video. ✕ (top right) closes this window.');
});
overlay.querySelector('#scanner-x').addEventListener('click', () => { popIn(); closeScanner(); });
overlay.querySelector('#scanner-x').addEventListener('pointerdown', e => e.stopPropagation());   // not a drag

// Drop a video file anywhere on the window to read it.
(() => {
  const box = overlay.querySelector('.scanner-box');
  const isFileDrag = e => [...(e.dataTransfer && e.dataTransfer.types || [])].includes('Files');
  box.addEventListener('dragover', e => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
    box.classList.add('drop-ready');
  });
  box.addEventListener('dragleave', e => { if (!box.contains(e.relatedTarget)) box.classList.remove('drop-ready'); });
  box.addEventListener('drop', e => {
    if (!isFileDrag(e)) return;
    e.preventDefault();
    box.classList.remove('drop-ready');
    const file = [...e.dataTransfer.files].find(f => f.type.startsWith('video/') || /\.(mp4|mov|m4v|webm)$/i.test(f.name));
    if (file) processVideo(file);
    else setMsg('That is not a video file. Drop an .mp4 / .mov video.');
  });
})();
/* ⧉ Pop out: move the whole window (video, photos, buttons, drop zone) into a separate
   always-on-top window (Document Picture-in-Picture, Chrome/Edge) that can sit on another
   monitor; elsewhere a normal pop-up window. Everything keeps working there because it is
   the same elements. Closing that window, or ⧉ again, puts it back into the page. */
let popWin = null;
function popIn() { if (popWin) popWin.close(); }
(() => {
  const box = overlay.querySelector('.scanner-box');
  const btn = overlay.querySelector('#scanner-pop');
  btn.addEventListener('pointerdown', e => e.stopPropagation());   // not a drag
  const back = () => {
    overlay.appendChild(box);
    box.classList.remove('popped');
    btn.textContent = '⧉';
    btn.title = 'Pop out into its own window (move it to another monitor)';
    popWin = null;
  };
  btn.addEventListener('click', async () => {
    if (popWin) { popIn(); return; }
    let win = null;
    try {
      win = 'documentPictureInPicture' in window
        ? await documentPictureInPicture.requestWindow({ width: 760, height: 900 })
        : window.open('', 'card-video-window', 'popup,width=760,height=900');
    } catch (e) {
      setMsg('Could not open a separate window: ' + (e.message || e));
      return;
    }
    if (!win) { setMsg('The browser blocked the new window: allow pop-ups for this site.'); return; }
    const doc = win.document;
    doc.title = 'Card video';
    for (const el of document.querySelectorAll('link[rel="stylesheet"], style')) {
      if (el.href) {
        const link = doc.createElement('link');
        link.rel = 'stylesheet'; link.href = el.href;
        doc.head.appendChild(link);
      } else doc.head.appendChild(el.cloneNode(true));
    }
    doc.body.style.cssText = 'margin:0;background:#1a1a2e;';
    box.querySelector('.scanner-drag').dispatchEvent(new Event('dblclick'));   // drop any drag offset
    box.classList.add('popped');
    doc.body.appendChild(box);
    popWin = win;
    btn.textContent = '⇲';
    btn.title = 'Put it back into the page';
    win.addEventListener('pagehide', back, { once: true });
  });
})();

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

function addChip(cardId, note, num) {
  const { rank, suit } = parseId(cardId);
  const chip = document.createElement('span');
  chip.className = `scan-chip ${clr(suit)}${note ? ' skipped' : ''}`;
  chip.textContent = `${num ? num + '. ' : ''}${rank}${suit}${note ? ' · ' + note : ''}`;
  added.appendChild(chip);
  added.scrollLeft = num ? 0 : added.scrollWidth;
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
  stopBtn.hidden = true;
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
let stopRequested = false;          // STOP pressed: finish with the cards read so far
const stopBtn = overlay.querySelector('#scanner-stop');
stopBtn.addEventListener('click', () => {
  stopRequested = true;
  stopBtn.disabled = true;
  stopBtn.textContent = 'Stopping…';
});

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

let videoName = 'video';            // for the saved-photos folder name
async function processVideo(file) {
  videoName = (file && file.name) || 'video';
  const job = ++videoJob;
  stopRequested = false;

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

  // Task 3: the file's real fps/resolution against the FPS/Res buttons
  let about = '';
  try { about = LocalDetect.describeVideo(await LocalDetect.videoInfo(video)); } catch { /* ignore */ }
  if (about) setMsg(about);

  // A riffled card can show in a single frame, so every frame is read.
  // The video is read backwards, from its end: the Custom Table lists the riffle top to
  // bottom, which is the reverse of the filmed order, so the cards come in table order and
  // STOP keeps the top of the table. frames[] is in reading order (time going down);
  // the decoder wants time order, so it gets the reversed copy, and its frame ranges are
  // turned back into reading indices (the photos are kept by reading index).
  // shortcut: ~0.7 s per frame in wasm, so minutes per clip; use WebGPU if that matters
  const frames = [];                 // per-frame {card: confidence}
  const photos = LocalDetect.photoKeeper();   // clearest index photo per card
  const over = LocalDetect.riffleEnd();       // stop reading once the riffle is over
  let stoppedAt = null;
  showPhotos([], photos);
  video.controls = false;            // controls come back when a photo is clicked
  let order = [];                    // card ids in the order shown
  let inferErrors = 0, lastError = '';
  const forward = () => frames.slice().reverse();
  const timed = () => {
    const n = frames.length;
    return LocalDetect.decodeRiffleTimed(forward())
      .map(o => ({ ...o, first: n - 1 - o.last, last: n - 1 - o.first }));
  };
  const decodeNow = () => {
    order = LocalDetect.decodeRiffle(forward()).map(classToCardId).filter(Boolean);
    // Shown top-to-bottom like the Custom Table (the reader sees the riffle bottom-to-top,
    // so each newly read card goes first and the rest move one place along).
    added.innerHTML = '';
    order.slice().reverse().forEach((id, i) => addChip(id, '', i + 1));
  };

  stopBtn.hidden = false;
  stopBtn.disabled = false;
  stopBtn.textContent = 'STOP';
  let stoppedByUser = null;
  await LocalDetect.eachFrame(video, duration, async (frame, t) => {
    if (job !== videoJob) return false;    // closed or replaced
    if (stopRequested) { stoppedByUser = t; return false; }
    try {
      photos.at = t;
      photos.frame = frames.length;
      frames.push(await LocalDetect.mosaicRead(frame, photos));
      if (over(frames[frames.length - 1], t)) { stoppedAt = t; return false; }   // riffle done
    } catch (err) {
      frames.push({});
      inferErrors++;
      lastError = (err && (err.message || err)) + '';
      console.error('inference failed:', err);
    }
    if (job !== videoJob) return false;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (frames.length % 15 === 0) decodeNow();
    setMsg(`Reading video from the end… ${Math.min(100, Math.round(((duration - t) / duration) * 100))}%  ·  ${order.length} cards found  ·  STOP keeps these` +
           (video.videoWidth > 1920 ? '  ·  4K video: 1080p would read faster' : '') +
           (about ? '\n' + about : ''));
  }, { reverse: true });
  if (job === videoJob) stopBtn.hidden = true;
  if (job !== videoJob) return;
  decodeNow();
  // top-to-bottom, like the table; the timed cards pick each photo from its own frames
  showPhotos(timed().reverse(), photos);

  // The reader sees the riffle bottom-to-top; the Custom Table shows it
  // top-to-bottom, so reverse the read order.
  const playable = order.filter(allowedByPreset).reverse();
  if (playable.length === 0) {
    let why;
    if (inferErrors)        why = `the model failed ${inferErrors}× (${lastError || 'unknown error'})`;
    else if (order.length)  why = `it recognised ${order.length} card(s) but none survived the current deck filter`;
    else                    why = `the model detected nothing across ${Math.round(duration)}s of video`;
    setMsg(`No cards recognised — ${why}. Keep every card corner (rank + suit) in view, use brighter light, or riffle slower.`);
    return;
  }
  // Only as many as this hand needs: players × cards-per-player, plus 8 for
  // the board (5 shown, 3 burned). Surplus reads are ignored.
  const needed = labelCount * cardLimit + 8;
  const toTable = playable.slice(0, needed);
  loadTableFromOrder(toTable);
  setMsg((stoppedByUser !== null ? `Stopped at ${stoppedByUser.toFixed(1)} s (read from the end, ${duration.toFixed(1)} s): only the cards read so far. ` :
          stoppedAt !== null ? `Riffle start reached at ${stoppedAt.toFixed(1)} s, rest skipped. ` : '') +
         `Read ${toTable.length} card(s) into the Custom Table (need ${needed} = ` +
         `${labelCount} players × ${cardLimit} + 8). Click a card to cut (it becomes first), ` +
         `then press Start under the table to deal and show the winner.` + (about ? '\n' + about : ''));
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
