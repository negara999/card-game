const SUITS      = ['♠','♥','♣','♦'];
const SUIT_NAMES = ['Spades','Hearts','Clubs','Diamonds'];
const RANKS      = ['A','2','3','4','5','6','7','8','9','10','J','Q','K'];
const RED_SUITS  = new Set(['♥','♦']);
const FACE_RANKS = new Set(['J','Q','K']);
const FACE_ICONS = { 'J': '♞', 'Q': '♛', 'K': '♚' };

// Pip layout: [left%, top%, flipped]
const PIP_LAYOUTS = {
  'A':  [[50,50,false]],
  '2':  [[50,22,false],[50,78,true]],
  '3':  [[50,19,false],[50,50,false],[50,81,true]],
  '4':  [[27,22,false],[73,22,false],[27,78,true],[73,78,true]],
  '5':  [[27,22,false],[73,22,false],[50,50,false],[27,78,true],[73,78,true]],
  '6':  [[27,22,false],[73,22,false],[27,50,false],[73,50,false],[27,78,true],[73,78,true]],
  '7':  [[27,20,false],[73,20,false],[50,36,false],[27,53,false],[73,53,false],[27,78,true],[73,78,true]],
  '8':  [[27,20,false],[73,20,false],[50,35,false],[27,52,false],[73,52,false],[50,65,true],[27,80,true],[73,80,true]],
  '9':  [[27,20,false],[73,20,false],[27,39,false],[73,39,false],[50,50,false],[27,61,true],[73,61,true],[27,80,true],[73,80,true]],
  '10': [[27,18,false],[73,18,false],[50,31,false],[27,44,false],[73,44,false],[27,58,true],[73,58,true],[50,69,true],[27,82,true],[73,82,true]],
};

const MIN = 2, MAX = 13;
let labelCount   = 5;
let nextLabel    = 0;
let blankCounter = 0;

const assignments   = {};        // cardId → slotIndex
const labelNames    = {};        // slotIndex → string
const foldedLabels  = new Set();

const CARD_MIN = 2, CARD_MAX = 5;
let cardLimit = 5;

const DECK_PRESETS = [
  new Set(['A','6','7','8','9','10','J','Q','K']),
  new Set(['A','7','8','9','10','J','Q','K']),
  new Set(['A','8','9','10','J','Q','K']),
  new Set(['A','9','10','J','Q','K']),
  new Set(['A','10','J','Q','K']),
  null,
];
let activeDeckPreset = 5;

// Split card sub-slot state
const splitContents = {};  // splitId → [cardId|null, cardId|null]
const splitSlots    = {};  // cardId  → { splitId, half }
let activeSplitTarget = null; // { splitId, half } | null  — which half is waiting for a card

// Shared "head" row: 8 independent blank cards, each can hold any playing card
const HEAD_COUNT = 8;
const headSlots = new Array(HEAD_COUNT).fill(null); // index → cardId | null
// Blank Cards: the first row (slots 0-4) is the board (flop, flop, flop, turn, river);
// the second row (slots 5-7) holds the burn cards, shown but never part of a hand.
const BOARD_SLOTS = 5;
const isBurnSlot = i => i >= BOARD_SLOTS;
let activeHeadTarget = null; // index | null — which head slot is waiting for a card

// Custom Table: numbered slots (count selectable 1–52), each can hold any
// playing card. Clicking a filled slot rotates the row so that slot (and
// everything after it) leads.
const ROW_MIN = 1, ROW_MAX = 52;
let rowCount = 12;
const rowSlots = new Array(rowCount).fill(null); // index → cardId | null
let activeRowTarget = null; // index | null — which row slot is waiting for a card

/* ── Resize the Custom Table. Shrinking drops the trailing slots (any cards
     in them simply become unplaced again); growing appends empty slots. ── */
function setRowCount(n) {
  n = Math.max(ROW_MIN, Math.min(ROW_MAX, n));
  if (n === rowSlots.length) return;
  pushHistory();
  if (n < rowSlots.length) {
    rowSlots.length = n;
  } else {
    while (rowSlots.length < n) rowSlots.push(null);
  }
  rowCount = n;
  if (activeRowTarget !== null && activeRowTarget >= rowCount) activeRowTarget = null;
  renderCards();
  updateStatus();
}

/* ── Undo/Redo: snapshot every card-placement mutation before it happens so
     it can be reverted, and the reverted state can be re-applied (redo). ── */
const HISTORY_LIMIT = 50;
let undoStack = [];
let redoStack = [];

function snapshotState() {
  return {
    assignments: { ...assignments },
    splitContents: JSON.parse(JSON.stringify(splitContents)),
    splitSlots: JSON.parse(JSON.stringify(splitSlots)),
    headSlots: [...headSlots],
    rowSlots: [...rowSlots],
    rowCount,
    nextLabel,
    activeSplitTarget: activeSplitTarget ? { ...activeSplitTarget } : null,
    activeHeadTarget,
    activeRowTarget,
  };
}

function restoreState(snap) {
  Object.keys(assignments).forEach(k => delete assignments[k]);
  Object.assign(assignments, snap.assignments);

  Object.keys(splitContents).forEach(k => delete splitContents[k]);
  Object.assign(splitContents, snap.splitContents);

  Object.keys(splitSlots).forEach(k => delete splitSlots[k]);
  Object.assign(splitSlots, snap.splitSlots);

  headSlots.splice(0, headSlots.length, ...snap.headSlots);
  rowSlots.splice(0, rowSlots.length, ...snap.rowSlots);
  rowCount = snap.rowCount;

  nextLabel        = snap.nextLabel;
  activeSplitTarget = snap.activeSplitTarget;
  activeHeadTarget  = snap.activeHeadTarget;
  activeRowTarget   = snap.activeRowTarget;

  renderLabels();
  renderCards();
  updateStatus();
}

function pushHistory() {
  undoStack.push(snapshotState());
  if (undoStack.length > HISTORY_LIMIT) undoStack.shift();
  redoStack = [];
}

function undoLastChange() {
  if (undoStack.length === 0) return;
  redoStack.push(snapshotState());
  restoreState(undoStack.pop());
}

function redoLastChange() {
  if (redoStack.length === 0) return;
  undoStack.push(snapshotState());
  restoreState(redoStack.pop());
}

function isInSplit(id) { return id in splitSlots; }
function isInHead(id)  { return headSlots.includes(id); }
function isInRow(id)   { return rowSlots.includes(id); }
function isPlaced(id)  { return (id in assignments) || isInSplit(id) || isInHead(id) || isInRow(id); }

function countAssigned(i) { return Object.values(assignments).filter(x => x === i).length; }

function isRed(suit)     { return RED_SUITS.has(suit); }
function clr(suit)       {
  if (suit === '♠') return 'suit-spade';
  if (suit === '♥') return 'suit-heart';
  if (suit === '♣') return 'suit-club';
  if (suit === '♦') return 'suit-diamond';
  return 'suit-spade';
}
function cid(suit, rank) { return `${rank}|${suit}`; }
function parseId(id)     { const [rank, suit] = id.split('|'); return { rank, suit }; }

// Fixed per-suit display order — never reordered by picking a card, so the
// deck line always stays in its original A→K order (same slots throughout).
const suitOrder = {};
SUITS.forEach(suit => { suitOrder[suit] = RANKS.map(rank => cid(suit, rank)); });

/* ── Build a deck-line card (overlapping, interactive) ── */
const DECK_STEP_X = 16;

function buildCard(suit, rank, index, total, onClick = onCardClick) {
  const id     = cid(suit, rank);
  const c      = clr(suit);
  const placed = isPlaced(id);

  const div = document.createElement('div');
  div.className = `deck-card ${c}${placed ? ' placed' : ''}`;
  div.dataset.cardId = id;
  div.style.left   = `${index * DECK_STEP_X}px`;
  div.style.zIndex = total - index;

  div.innerHTML = `
    <div class="deck-corner">
      <span class="dr">${rank}</span>
      <span class="ds">${suit}</span>
    </div>`;

  div.addEventListener('click', () => onClick(id));

  if (index === 0 && onClick === onCardClick) {
    div.title = 'Double-click to deal this suit to players, then Blank Cards';
    div.addEventListener('dblclick', () => autoDealRow(suit));
  }

  return div;
}

/* ── Auto-assign on click ── */
function onCardClick(id) {
  // Card already in a player slot → unassign
  if (id in assignments) { unassignCard(id); return; }

  // Card already in a split sub-slot → remove from split
  if (isInSplit(id)) { removeSplitSubCard(id); return; }

  // Card already in a head slot → remove from head
  if (isInHead(id)) { removeCardFromHeadById(id); return; }

  // Card already in the Custom Table → remove from it
  if (isInRow(id)) { removeCardFromRowById(id); return; }

  // Split target active → fill that specific half
  if (activeSplitTarget) {
    assignToSplit(id, activeSplitTarget.splitId, activeSplitTarget.half);
    return;
  }

  // Head target active → fill that specific blank slot
  if (activeHeadTarget !== null) {
    assignToHead(id);
    return;
  }

  // Row target active → fill that specific numbered slot
  if (activeRowTarget !== null) {
    assignToRow(id);
    return;
  }

  // Normal assign to next available player
  let target = null;
  for (let checked = 0; checked < labelCount; checked++) {
    const candidate = (nextLabel + checked) % labelCount;
    if (countAssigned(candidate) < cardLimit) { target = candidate; break; }
  }
  if (target === null) return;
  assignCard(id, target);
  nextLabel = (target + 1) % labelCount;
  updateStatus();
}

/* ── Double-click the first (fully shown) card in a Full Deck row: deal every
     not-yet-placed card in that suit, in order — filling players in rotation
     first, then once players are full, filling Blank Card slots in order. ── */
function autoDealRow(suit) {
  const cards = suitOrder[suit].filter(id => !isPlaced(id));
  if (cards.length === 0) return;
  pushHistory();

  for (const id of cards) {
    let target = null;
    for (let checked = 0; checked < labelCount; checked++) {
      const candidate = (nextLabel + checked) % labelCount;
      if (countAssigned(candidate) < cardLimit) { target = candidate; break; }
    }
    if (target !== null) {
      assignments[id] = target;
      nextLabel = (target + 1) % labelCount;
      continue;
    }
    const blankIdx = headSlots.indexOf(null);
    if (blankIdx === -1) break; // players and blanks both full
    headSlots[blankIdx] = id;
  }

  renderLabels();
  renderCards();
  updateStatus();
}

/* ── Split sub-slot assignment ── */
function assignToSplit(cardId, splitId, half) {
  pushHistory();
  splitContents[splitId][half] = cardId;
  splitSlots[cardId] = { splitId, half };
  activeSplitTarget = null;
  renderLabels();
  renderCards();
  updateStatus();
}

function removeSplitSubCard(cardId) {
  pushHistory();
  const { splitId, half } = splitSlots[cardId];
  splitContents[splitId][half] = null;
  delete splitSlots[cardId];
  renderLabels();
  renderCards();
  updateStatus();
}

/* ── Head row assignment (8 shared blank slots) ── */
function assignToHead(cardId) {
  pushHistory();
  headSlots[activeHeadTarget] = cardId;
  let next = null;
  for (let i = activeHeadTarget + 1; i < HEAD_COUNT; i++) {
    if (headSlots[i] === null) { next = i; break; }
  }
  activeHeadTarget = next;
  renderLabels();
  renderCards();
  updateStatus();
}

function removeFromHead(index) {
  pushHistory();
  headSlots[index] = null;
  renderLabels();
  renderCards();
  updateStatus();
}

function removeCardFromHeadById(cardId) {
  const index = headSlots.indexOf(cardId);
  if (index !== -1) removeFromHead(index);
}

function toggleHeadTarget(i) {
  if (activeHeadTarget === i) {
    activeHeadTarget = null;
  } else {
    activeHeadTarget = i;
    activeSplitTarget = null;
    activeRowTarget = null;
  }
  renderLabels();
  renderCards();
  updateStatus();
}

/* ── Custom Table (selectable slot count) ── */
function assignToRow(cardId) {
  pushHistory();
  rowSlots[activeRowTarget] = cardId;
  activeRowTarget = null;
  renderLabels();
  renderCards();
  updateStatus();
}

function removeFromRow(index) {
  pushHistory();
  rowSlots[index] = null;
  renderLabels();
  renderCards();
  updateStatus();
}

function removeCardFromRowById(cardId) {
  const index = rowSlots.indexOf(cardId);
  if (index !== -1) removeFromRow(index);
}

function toggleRowTarget(i) {
  if (activeRowTarget === i) {
    activeRowTarget = null;
  } else {
    activeRowTarget = i;
    activeSplitTarget = null;
    activeHeadTarget = null;
  }
  renderCards();
  updateStatus();
}

/* ── Load an ordered card list into the Custom Table (used after reading a
     video). The user can then cut at any card and press Start. ── */
function loadTableFromOrder(ids) {
  if (!ids || !ids.length) return;
  pushHistory();
  const n = Math.min(ROW_MAX, Math.max(ROW_MIN, Math.max(rowSlots.length, ids.length)));
  rowSlots.length = n;
  rowCount = n;
  rowSlots.fill(null);
  ids.forEach((id, i) => { if (i < n) rowSlots[i] = id; });
  activeRowTarget = null;
  renderCards();
  updateStatus();
}

/* ── Start: deal the Custom Table order to the players + board (standard
     Hold'em: 2 hole cards each, burn/flop/burn/turn/burn/river) and show the
     winner. ── */
function startDealFromTable() {
  const ids = rowSlots.filter(Boolean);
  if (!ids.length) {
    setStatusHTML('Custom Table is empty — read a video or place cards first.');
    return;
  }
  const info = dealHoldem(ids);
  const results = computeWinners();
  if (!results.length) { updateStatus(); return; }
  const w = results[0];
  const name = (labelNames[w.index] !== undefined && labelNames[w.index] !== '')
    ? labelNames[w.index]
    : `Player ${w.index + 1}`;
  const short = info.have < info.need ? ` (only ${info.have}/${info.need} cards found)` : '';
  setStatusHTML(`Dealt ${info.players} players × 2 + ${info.board} board (${info.burned} burned)${short}. ` +
                `Winner: <span>${name}</span> — ${HAND_NAMES[w.best.category]}.`);
}

/* ── Texas Hold'em deal from the ordered card list (the Custom Table order).
   Deal 2 hole cards to each player (round-robin), then, as at a real table:
     burn 1 · flop 3 · burn 1 · turn 1 · burn 1 · river 1.
   Board cards fill the first row of Blank Cards (flop, flop, flop, turn, river); the
   3 burn cards go to the second row, marked BURN, and are not part of any hand.
   Total = players×2 + 8. ── */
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

  for (let round = 0; round < 2; round++) {
    for (let p = 0; p < players; p++) {
      if (i >= ids.length) continue;
      assignments[ids[i++]] = p;
    }
  }

  const take = () => (i < ids.length ? ids[i++] : null);
  // dealing order → Blank Cards slot: burn · flop ×3 · burn · turn · burn · river
  // (row 1 = board 0-4, row 2 = burns 5-7)
  for (const slot of [5, 0, 1, 2, 6, 3, 7, 4]) {
    const c = take();
    if (!c) break;
    headSlots[slot] = c;
  }

  cardLimit = 2;          // Hold'em = 2 hole cards per player
  syncCardButtons();
  renderLabels();
  renderCards();
  updateStatus();

  return {
    players,
    need: players * 2 + 8,
    have: ids.length,
    board: headSlots.filter((id, k) => id && !isBurnSlot(k)).length,
    burned: headSlots.filter((id, k) => id && isBurnSlot(k)).length,
  };
}

function setStatusHTML(html) {
  const bar = document.getElementById('status-bar');
  if (bar) bar.innerHTML = html;
}

/* ── Single-click on a filled Custom Table slot: cut the table there, that
     card and everything after it move to the start, restoring the order. ── */
function cutRowAt(index) {
  if (index === 0 || !rowSlots[index]) return; // already at the front / empty slot
  pushHistory();
  const rotated = [...rowSlots.slice(index), ...rowSlots.slice(0, index)];
  rowSlots.splice(0, rowSlots.length, ...rotated);
  renderCards();
  updateStatus();
}

/* ── Table Deck: a second full deck placed beside the Full Deck. Clicking a
     card here (instead of assigning it to a player) drops it straight into
     the next empty Custom Table slot. ── */
function onTableDeckCardClick(id) {
  if (id in assignments) { unassignCard(id); return; }
  if (isInSplit(id)) { removeSplitSubCard(id); return; }
  if (isInHead(id)) { removeCardFromHeadById(id); return; }
  if (isInRow(id)) { removeCardFromRowById(id); return; }

  const idx = rowSlots.indexOf(null);
  if (idx === -1) { updateStatus(); return; } // Custom Table is full
  pushHistory();
  rowSlots[idx] = id;
  activeRowTarget = null;
  renderCards();
  updateStatus();
}

/* ── Status bar ── */
function updateStatus() {
  const bar = document.getElementById('status-bar');

  if (activeSplitTarget) {
    bar.innerHTML = `Click any card to fill <span>Split slot</span> &nbsp;·&nbsp; Click the slot again to cancel`;
    return;
  }

  if (activeHeadTarget !== null) {
    bar.innerHTML = `Click any card to fill <span>Blank slot ${activeHeadTarget + 1}</span> &nbsp;·&nbsp; Click the slot again to cancel`;
    return;
  }

  if (activeRowTarget !== null) {
    bar.innerHTML = `Click any card to fill <span>Table slot ${activeRowTarget + 1}</span> &nbsp;·&nbsp; Click the slot again to cancel`;
    return;
  }

  let display = null;
  for (let checked = 0; checked < labelCount; checked++) {
    const candidate = (nextLabel + checked) % labelCount;
    if (countAssigned(candidate) < cardLimit) { display = candidate; break; }
  }
  if (display === null) {
    bar.innerHTML = `All players are full &nbsp;·&nbsp; Click an assigned card to remove it`;
    return;
  }
  const name = (labelNames[display] !== undefined && labelNames[display] !== '')
    ? labelNames[display]
    : `Player ${display + 1}`;
  bar.innerHTML = `Next card &rarr; <span>${name}</span> &nbsp;·&nbsp; Click an assigned card to remove it`;
}

/* ── Render label slots ── */
function renderLabels() {
  const panel = document.getElementById('labels-panel');

  panel.querySelectorAll('.label-slot').forEach(s => {
    const i   = +s.dataset.index;
    const inp = s.querySelector('.slot-name');
    if (inp) labelNames[i] = inp.value;
  });

  Object.keys(assignments).forEach(id => {
    if (assignments[id] >= labelCount) delete assignments[id];
  });
  foldedLabels.forEach(i => { if (i >= labelCount) foldedLabels.delete(i); });
  if (nextLabel >= labelCount) { nextLabel = 0; updateStatus(); }

  const title = panel.querySelector('.panel-title');
  panel.innerHTML = '';
  panel.appendChild(title);

  for (let i = 0; i < labelCount; i++) {
    const folded = foldedLabels.has(i);

    const slot = document.createElement('div');
    slot.className = `label-slot${folded ? ' folded' : ''}`;
    slot.dataset.index = i;

    const assigned = Object.entries(assignments)
      .filter(([, idx]) => idx === i)
      .map(([id]) => id);

    const name = labelNames[i] ?? `Player ${i + 1}`;

    slot.innerHTML = `
      <div class="slot-header">
        <input class="slot-name" type="text" placeholder="Player ${i + 1}" value="${name}">
        <button class="fold-btn${folded ? ' is-folded' : ''}" data-index="${i}" title="${folded ? 'Unfold' : 'Fold'}">
          ${folded ? '&#8617; Unfold' : '&#10006; Fold'}
        </button>
      </div>
      <div class="slot-cards">
        ${assigned.map(miniCardHTML).join('')}
      </div>`;

    slot.querySelector('.slot-name').addEventListener('input', e => {
      labelNames[i] = e.target.value;
      updateStatus();
    });

    slot.querySelector('.fold-btn').addEventListener('click', () => {
      if (foldedLabels.has(i)) foldedLabels.delete(i);
      else foldedLabels.add(i);
      renderLabels();
    });

    panel.appendChild(slot);
  }

  panel.appendChild(buildHeadSection());

  // × remove buttons (player-level)
  panel.querySelectorAll('.rm').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      unassignCard(btn.dataset.cardId);
    });
  });

  // "+" button in split → activate fill mode; stopPropagation so card body click doesn't also fire
  panel.querySelectorAll('.split-plus-btn').forEach(btn => {
    btn.addEventListener('click', e => {
      e.stopPropagation();
      const splitId = btn.dataset.splitId;
      const half    = +btn.dataset.half;
      activeSplitTarget = (activeSplitTarget && activeSplitTarget.splitId === splitId && activeSplitTarget.half === half)
        ? null : { splitId, half };
      if (activeSplitTarget) { activeHeadTarget = null; activeRowTarget = null; }
      renderLabels();
      renderCards();
      updateStatus();
    });
  });

  // Filled sub-card → remove it; stopPropagation so card body click doesn't also fire
  panel.querySelectorAll('.split-sub-filled').forEach(filled => {
    filled.addEventListener('click', e => {
      e.stopPropagation();
      removeSplitSubCard(filled.dataset.subCardId);
    });
  });

  // All mini-cards: click anywhere → unassign (children use stopPropagation so they won't trigger this)
  panel.querySelectorAll('.mini-card').forEach(mc => {
    mc.addEventListener('click', e => {
      if (!e.target.closest('.rm')) unassignCard(mc.dataset.cardId);
    });
  });

  // Clear All button
  const clearBtn = document.createElement('button');
  clearBtn.className = 'clear-all-btn';
  clearBtn.textContent = 'Clear All';
  clearBtn.addEventListener('click', () => {
    pushHistory();
    Object.keys(assignments).forEach(id => delete assignments[id]);
    Object.keys(splitContents).forEach(id => delete splitContents[id]);
    Object.keys(splitSlots).forEach(id => delete splitSlots[id]);
    headSlots.fill(null);
    rowSlots.fill(null);
    activeSplitTarget = null;
    activeHeadTarget = null;
    activeRowTarget = null;
    nextLabel = 0;
    renderLabels();
    renderCards();
    updateStatus();
  });
  panel.appendChild(clearBtn);
}

function miniCardHTML(id) {
  if (id.startsWith('SPLIT|')) {
    const [c0, c1] = splitContents[id] || [null, null];
    const isAct0 = activeSplitTarget && activeSplitTarget.splitId === id && activeSplitTarget.half === 0;
    const isAct1 = activeSplitTarget && activeSplitTarget.splitId === id && activeSplitTarget.half === 1;
    const half0 = c0
      ? `<div class="split-sub-filled" data-sub-card-id="${c0}">${splitSubLabel(c0)}</div>`
      : `<div class="split-sub-slot"><button class="split-plus-btn${isAct0 ? ' active' : ''}" data-split-id="${id}" data-half="0">+</button></div>`;
    const half1 = c1
      ? `<div class="split-sub-filled" data-sub-card-id="${c1}">${splitSubLabel(c1)}</div>`
      : `<div class="split-sub-slot"><button class="split-plus-btn${isAct1 ? ' active' : ''}" data-split-id="${id}" data-half="1">+</button></div>`;
    return `<div class="mini-card split-mini" data-card-id="${id}">
      <div class="split-mini-header">SPLIT<i class="rm" data-card-id="${id}">&#215;</i></div>
      <div class="split-sub-halves" style="display:flex;flex-direction:row;flex-wrap:nowrap;flex:1;">${half0}${half1}</div>
    </div>`;
  }
  if (id.startsWith('BLACK|')) {
    return `<div class="mini-card black-mini" data-card-id="${id}" title="Click to remove">
      <span class="black-mini-label">BLACK</span>
      <i class="rm" data-card-id="${id}">&#215;</i>
    </div>`;
  }
  if (id.startsWith('BLANK|')) {
    return `<div class="mini-card blank-mini" data-card-id="${id}">
      <span class="blank-text">BLANK</span>
      <i class="rm" data-card-id="${id}">&#215;</i>
    </div>`;
  }
  if (id.startsWith('JOKER|')) {
    return `<div class="mini-card joker-mini" data-card-id="${id}">
      <span class="mini-joker-icon">★</span>
      <i class="rm" data-card-id="${id}">&#215;</i>
    </div>`;
  }
  const { rank, suit } = parseId(id);
  const c = clr(suit);
  return `<div class="mini-card ${c}" data-card-id="${id}">
    <span class="mr">${rank}</span>
    <span class="ms">${suit}</span>
    <i class="rm" data-card-id="${id}">&#215;</i>
  </div>`;
}

function splitSubLabel(cardId) {
  const { rank, suit } = parseId(cardId);
  return `<span class="${clr(suit)}">${rank}${suit}</span>`;
}

/* ── Build the shared head section (8 blank cards), placed under the player slots ── */
function buildHeadSection() {
  const wrap = document.createElement('div');
  wrap.className = 'head-section';

  const title = document.createElement('div');
  title.className = 'panel-title head-section-title';
  title.textContent = 'Blank Cards';
  wrap.appendChild(title);

  // row 1: the board · row 2: the burn cards
  const row = document.createElement('div');
  row.className = 'head-row';
  const burnRow = document.createElement('div');
  burnRow.className = 'head-row burn-row';
  const burnTitle = document.createElement('div');
  burnTitle.className = 'burn-row-title';
  burnTitle.textContent = 'Burned';

  headSlots.forEach((cardId, i) => {
    const burnSlot = isBurnSlot(i);
    const box = document.createElement('div');

    if (cardId) {
      const { rank, suit } = parseId(cardId);
      const c = clr(suit);
      box.className = `head-slot filled ${c}${burnSlot ? ' burned' : ''}`;
      box.title = burnSlot ? 'Burn card (not part of the board) · click to clear' : 'Click to clear';
      box.innerHTML = `<span class="hr">${rank}</span><span class="hs">${suit}</span>` +
                      (burnSlot ? '<span class="burn-tag">BURN</span>' : '');
      box.addEventListener('click', () => removeFromHead(i));
    } else {
      const active = activeHeadTarget === i;
      box.className = `head-slot empty${active ? ' active' : ''}`;
      box.title = active ? 'Click to cancel' : 'Click, then pick a card';
      box.innerHTML = `<span class="head-label">${burnSlot ? 'BURN' : 'BLANK'}</span>`;
      box.addEventListener('click', () => toggleHeadTarget(i));
    }

    (burnSlot ? burnRow : row).appendChild(box);
  });

  wrap.appendChild(row);
  wrap.appendChild(burnTitle);
  wrap.appendChild(burnRow);
  wrap.appendChild(buildWinnersSection());
  return wrap;
}

/* ── Poker hand evaluation: rank each player's hole cards + the Blank Cards
     (treated as the shared board) to find the best hand and order winners. ── */
const RANK_VALUE = {};
RANKS.forEach(r => { RANK_VALUE[r] = r === 'A' ? 14 : (r === 'J' ? 11 : r === 'Q' ? 12 : r === 'K' ? 13 : parseInt(r, 10)); });

const HAND_NAMES = [
  'High Card', 'Pair', 'Two Pair', 'Three of a Kind', 'Straight',
  'Flush', 'Full House', 'Four of a Kind', 'Straight Flush',
];

function isRealCardId(id) {
  return !id.startsWith('BLANK|') && !id.startsWith('JOKER|') && !id.startsWith('SPLIT|') && !id.startsWith('BLACK|');
}

function getPlayerHoleCards(i) {
  return Object.entries(assignments)
    .filter(([id, idx]) => idx === i && isRealCardId(id))
    .map(([id]) => parseId(id));
}

function getBoardCards() {
  return headSlots.slice(0, BOARD_SLOTS).filter(Boolean).map(parseId);   // the burn row doesn't play
}

/* Evaluate one hand of up to 5 cards; returns { category, tiebreakers }. */
function evaluateCombo(cards) {
  const values = cards.map(c => RANK_VALUE[c.rank]);
  const suits  = cards.map(c => c.suit);

  const countMap = new Map();
  values.forEach(v => countMap.set(v, (countMap.get(v) || 0) + 1));
  const countsArr = [...countMap.entries()].sort((a, b) => b[1] - a[1] || b[0] - a[0]);

  const isFlush = cards.length === 5 && suits.every(s => s === suits[0]);

  const uniqueVals = [...new Set(values)].sort((a, b) => b - a);
  let isStraight = false, straightHigh = null;
  if (cards.length === 5 && uniqueVals.length === 5) {
    if (uniqueVals[0] - uniqueVals[4] === 4) {
      isStraight = true; straightHigh = uniqueVals[0];
    } else if (uniqueVals[0] === 14 && uniqueVals[1] === 5 && uniqueVals[2] === 4 && uniqueVals[3] === 3 && uniqueVals[4] === 2) {
      isStraight = true; straightHigh = 5; // wheel: A-2-3-4-5
    }
  }

  const descValues = [...values].sort((a, b) => b - a);
  const kickersFor = excluded => descValues.filter(v => !excluded.includes(v));

  if (isStraight && isFlush) return { category: 8, tiebreakers: [straightHigh] };
  if (countsArr[0][1] === 4) return { category: 7, tiebreakers: [countsArr[0][0], ...kickersFor([countsArr[0][0]])] };
  if (countsArr[0][1] === 3 && countsArr[1] && countsArr[1][1] >= 2) return { category: 6, tiebreakers: [countsArr[0][0], countsArr[1][0]] };
  if (isFlush) return { category: 5, tiebreakers: descValues };
  if (isStraight) return { category: 4, tiebreakers: [straightHigh] };
  if (countsArr[0][1] === 3) return { category: 3, tiebreakers: [countsArr[0][0], ...kickersFor([countsArr[0][0]])] };
  if (countsArr[0][1] === 2 && countsArr[1] && countsArr[1][1] === 2) {
    const pairVals = [countsArr[0][0], countsArr[1][0]].sort((a, b) => b - a);
    return { category: 2, tiebreakers: [...pairVals, ...kickersFor(pairVals)] };
  }
  if (countsArr[0][1] === 2) return { category: 1, tiebreakers: [countsArr[0][0], ...kickersFor([countsArr[0][0]])] };
  return { category: 0, tiebreakers: descValues };
}

function compareHands(a, b) {
  if (a.category !== b.category) return a.category - b.category;
  for (let i = 0; i < Math.max(a.tiebreakers.length, b.tiebreakers.length); i++) {
    const diff = (a.tiebreakers[i] || 0) - (b.tiebreakers[i] || 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

function combinations(arr, k) {
  const results = [];
  const combo = [];
  (function pick(start) {
    if (combo.length === k) { results.push([...combo]); return; }
    for (let i = start; i < arr.length; i++) {
      combo.push(arr[i]);
      pick(i + 1);
      combo.pop();
    }
  })(0);
  return results;
}

function bestHandForCards(cards) {
  if (cards.length === 0) return null;
  if (cards.length <= 5) return evaluateCombo(cards);
  let best = null;
  combinations(cards, 5).forEach(combo => {
    const hand = evaluateCombo(combo);
    if (!best || compareHands(hand, best) > 0) best = hand;
  });
  return best;
}

function computeWinners() {
  const board = getBoardCards();
  const results = [];
  for (let i = 0; i < labelCount; i++) {
    if (foldedLabels.has(i)) continue;
    const hole = getPlayerHoleCards(i);
    if (hole.length === 0) continue;
    const best = bestHandForCards([...hole, ...board]);
    if (best) results.push({ index: i, best });
  }
  results.sort((a, b) => compareHands(b.best, a.best));
  return results;
}

function buildWinnersSection() {
  const wrap = document.createElement('div');
  wrap.className = 'winners-section';

  const title = document.createElement('div');
  title.className = 'panel-title winners-title';
  title.textContent = 'Winner Order';
  wrap.appendChild(title);

  const results = computeWinners();
  if (results.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'winners-empty';
    empty.textContent = 'Assign at least one player a card to see results';
    wrap.appendChild(empty);
    return wrap;
  }

  const list = document.createElement('ol');
  list.className = 'winners-list';

  let rank = 1;
  results.forEach((entry, i) => {
    if (i > 0 && compareHands(entry.best, results[i - 1].best) !== 0) rank = i + 1;
    const name = (labelNames[entry.index] !== undefined && labelNames[entry.index] !== '')
      ? labelNames[entry.index]
      : `Player ${entry.index + 1}`;
    const li = document.createElement('li');
    li.className = `winner-item${rank === 1 ? ' winner-top' : ''}`;
    li.innerHTML = `<span class="winner-rank">${rank}.</span> <span class="winner-name">${name}</span> <span class="winner-hand">${HAND_NAMES[entry.best.category]}</span>`;
    list.appendChild(li);
  });

  wrap.appendChild(list);
  return wrap;
}

/* ── Build the Custom Table section: a selectable number of numbered slots
     (1–52). Clicking a filled slot cuts the row at that point instead of
     removing the card. ── */
function buildRowSection() {
  const wrap = document.createElement('div');
  wrap.className = 'suit-section';

  const headerRow = document.createElement('div');
  headerRow.className = 'suit-label-row';

  const lbl = document.createElement('div');
  lbl.className = 'suit-label';
  lbl.textContent = 'Custom Table';
  headerRow.appendChild(lbl);

  const controls = document.createElement('div');
  controls.className = 'row-count-controls';
  controls.innerHTML = `
    <span>Slots:</span>
    <button class="ctrl-btn" id="btn-row-dec"${rowCount <= ROW_MIN ? ' disabled' : ''}>&#8722;</button>
    <span id="row-count">${rowCount}</span>
    <button class="ctrl-btn" id="btn-row-inc"${rowCount >= ROW_MAX ? ' disabled' : ''}>&#43;</button>
  `;
  controls.querySelector('#btn-row-dec').addEventListener('click', () => setRowCount(rowCount - 1));
  controls.querySelector('#btn-row-inc').addEventListener('click', () => setRowCount(rowCount + 1));
  headerRow.appendChild(controls);

  wrap.appendChild(headerRow);

  const row = document.createElement('div');
  row.className = 'row-row';

  rowSlots.forEach((cardId, i) => {
    const cell = document.createElement('div');
    cell.className = 'row-slot-cell';

    const box = document.createElement('div');

    if (cardId) {
      const { rank, suit } = parseId(cardId);
      const c = clr(suit);
      box.className = `row-slot filled ${c}`;
      box.title = 'Click to cut: this card (and everything after it) moves to the front';
      box.innerHTML = `
        <span class="hr">${rank}</span><span class="hs">${suit}</span>
        <i class="rm" title="Remove">&#215;</i>`;
      box.addEventListener('click', () => cutRowAt(i));
      box.querySelector('.rm').addEventListener('click', e => {
        e.stopPropagation();
        removeFromRow(i);
      });
      cell.appendChild(box);
      const numLbl = document.createElement('span');
      numLbl.className = 'row-slot-num';
      numLbl.textContent = i + 1;
      cell.appendChild(numLbl);
    } else {
      const active = activeRowTarget === i;
      box.className = `row-slot empty${active ? ' active' : ''}`;
      box.title = active ? 'Click to cancel' : 'Click, then pick a card';
      box.innerHTML = `<span class="row-label">${i + 1}</span>`;
      box.addEventListener('click', () => toggleRowTarget(i));
      cell.appendChild(box);
    }

    row.appendChild(cell);
  });

  wrap.appendChild(row);

  const actions = document.createElement('div');
  actions.className = 'row-actions';

  const startBtn = document.createElement('button');
  startBtn.className = 'start-deal-btn';
  startBtn.id = 'btn-start-deal';
  startBtn.textContent = 'Start';
  startBtn.title = 'Deal the Custom Table order to the players and board, then show the winner';
  startBtn.addEventListener('click', startDealFromTable);

  const undoBtn = document.createElement('button');
  undoBtn.className = 'row-action-btn';
  undoBtn.id = 'btn-row-undo';
  undoBtn.textContent = 'Undo';
  undoBtn.title = 'Undo the last Custom Table change';
  undoBtn.disabled = undoStack.length === 0;
  undoBtn.addEventListener('click', undoLastChange);

  const redoBtn = document.createElement('button');
  redoBtn.className = 'row-action-btn';
  redoBtn.id = 'btn-row-redo';
  redoBtn.textContent = 'Redo';
  redoBtn.title = 'Redo the last undone Custom Table change';
  redoBtn.disabled = redoStack.length === 0;
  redoBtn.addEventListener('click', redoLastChange);

  actions.append(startBtn, undoBtn, redoBtn);
  wrap.appendChild(actions);

  return wrap;
}

/* ── Blank card ── */
function buildBlankCard() {
  const div = document.createElement('div');
  div.className = 'card blank-card';
  div.title = 'Blank card';
  div.innerHTML = `<div class="blank-inner"><span class="blank-label">BLANK</span></div>`;
  div.addEventListener('click', () => {
    const id = `BLANK|${blankCounter++}`;
    assignCard(id, nextLabel);
    nextLabel = (nextLabel + 1) % labelCount;
    updateStatus();
  });
  return div;
}

/* ── Joker card ── */
function buildJokerCard() {
  const div = document.createElement('div');
  div.className = 'card joker-card';
  div.title = 'Joker';
  div.innerHTML = `
    <div class="joker-inner">
      <span class="joker-icon">★</span>
      <span class="joker-label">JOKER</span>
    </div>`;
  div.addEventListener('click', () => {
    const id = `JOKER|${blankCounter++}`;
    assignCard(id, nextLabel);
    nextLabel = (nextLabel + 1) % labelCount;
    updateStatus();
  });
  return div;
}

/* ── Split card ── */
function buildSplitCard() {
  const div = document.createElement('div');
  div.className = 'card split-card';
  div.title = 'Split';
  div.innerHTML = `
    <div class="split-inner">
      <div class="split-half split-left"><span class="split-sub-label">A</span></div>
      <div class="split-half split-right"><span class="split-sub-label">B</span></div>
    </div>
    <div class="split-label">SPLIT</div>`;
  div.addEventListener('click', () => {
    const id = `SPLIT|${blankCounter++}`;
    assignCard(id, nextLabel);
    nextLabel = (nextLabel + 1) % labelCount;
    updateStatus();
  });
  return div;
}

/* ── Black card ── */
function buildBlackCard() {
  const div = document.createElement('div');
  div.className = 'card black-card';
  div.title = 'Black card';
  div.innerHTML = `<div class="black-inner"><span class="black-label">BLACK</span></div>`;
  div.addEventListener('click', () => {
    const id = `BLACK|${blankCounter++}`;
    assignCard(id, nextLabel);
    nextLabel = (nextLabel + 1) % labelCount;
    updateStatus();
  });
  return div;
}

/* ── Render the card deck ── */
function renderCards() {
  const panel = document.getElementById('cards-panel');
  const title = panel.querySelector('.panel-title');
  panel.innerHTML = '';
  panel.appendChild(title);

  // Special cards first
  const extraSection = document.createElement('div');
  extraSection.className = 'suit-section';
  const extraLbl = document.createElement('div');
  extraLbl.className = 'suit-label';
  extraLbl.textContent = 'Special';
  extraSection.appendChild(extraLbl);
  const extraRow = document.createElement('div');
  extraRow.className = 'suit-row';
  extraRow.appendChild(buildBlankCard());
  extraRow.appendChild(buildJokerCard());
  extraRow.appendChild(buildSplitCard());
  extraRow.appendChild(buildBlackCard());
  const historyControls = document.createElement('div');
  historyControls.className = 'history-controls';
  historyControls.innerHTML = `
    <button class="history-btn" id="btn-undo" title="Undo the last change"${undoStack.length === 0 ? ' disabled' : ''}>&#8630; Undo</button>
    <button class="history-btn" id="btn-redo" title="Redo the last undone change"${redoStack.length === 0 ? ' disabled' : ''}>&#8631; Redo</button>
  `;
  historyControls.querySelector('#btn-undo').addEventListener('click', undoLastChange);
  historyControls.querySelector('#btn-redo').addEventListener('click', redoLastChange);
  extraRow.appendChild(historyControls);
  extraSection.appendChild(extraRow);
  panel.appendChild(extraSection);

  // Full deck: all cards in one overlapping horizontal line, click to assign/remove
  const deckSection = document.createElement('div');
  deckSection.className = 'suit-section';
  const deckLbl = document.createElement('div');
  deckLbl.className = 'suit-label';
  deckLbl.textContent = 'Full Deck';
  deckSection.appendChild(deckLbl);

  const filter = DECK_PRESETS[activeDeckPreset];
  const deckRows = document.createElement('div');
  deckRows.className = 'deck-rows';
  deckRows.appendChild(buildDeckRow(['♠'], filter));
  deckRows.appendChild(buildDeckRow(['♥'], filter));
  deckRows.appendChild(buildDeckRow(['♣'], filter));
  deckRows.appendChild(buildDeckRow(['♦'], filter));

  deckSection.appendChild(deckRows);

  // Table Deck: same 52 cards, but clicking one deals it straight into the
  // next empty Custom Table slot instead of assigning it to a player.
  const tableDeckSection = document.createElement('div');
  tableDeckSection.className = 'suit-section';
  const tableDeckLbl = document.createElement('div');
  tableDeckLbl.className = 'suit-label';
  tableDeckLbl.textContent = 'Table Deck';
  tableDeckSection.appendChild(tableDeckLbl);

  const tableDeckRows = document.createElement('div');
  tableDeckRows.className = 'deck-rows';
  tableDeckRows.appendChild(buildDeckRow(['♠'], filter, onTableDeckCardClick));
  tableDeckRows.appendChild(buildDeckRow(['♥'], filter, onTableDeckCardClick));
  tableDeckRows.appendChild(buildDeckRow(['♣'], filter, onTableDeckCardClick));
  tableDeckRows.appendChild(buildDeckRow(['♦'], filter, onTableDeckCardClick));
  tableDeckSection.appendChild(tableDeckRows);

  const deckPair = document.createElement('div');
  deckPair.className = 'deck-pair';
  deckPair.appendChild(deckSection);
  deckPair.appendChild(tableDeckSection);
  panel.appendChild(deckPair);

  panel.appendChild(buildRowSection());
}

/* ── Build one row of a deck line: each suit's cards stay grouped together
     and in the given suit order, never interleaved ── */
function buildDeckRow(suits, filter, onClick = onCardClick) {
  const deckScroll = document.createElement('div');
  deckScroll.className = 'deck-line-scroll';
  const deckLine = document.createElement('div');
  deckLine.className = 'deck-line';

  const cards = [];
  suits.forEach(suit => {
    suitOrder[suit].forEach(cardId => {
      const { rank } = parseId(cardId);
      if (!filter || filter.has(rank)) cards.push({ suit, rank });
    });
  });

  const total = cards.length;
  cards.forEach(({ suit, rank }, i) => {
    deckLine.appendChild(buildCard(suit, rank, i, total, onClick));
  });

  deckLine.style.width  = `${52 + Math.max(0, total - 1) * DECK_STEP_X}px`;
  deckLine.style.height = '74px';

  deckScroll.appendChild(deckLine);
  return deckScroll;
}

function assignCard(id, slotIndex) {
  pushHistory();
  if (id.startsWith('SPLIT|')) splitContents[id] = [null, null];
  assignments[id] = slotIndex;
  renderLabels();
  renderCards();
}

function unassignCard(id) {
  pushHistory();
  if (id.startsWith('SPLIT|')) {
    const contents = splitContents[id] || [];
    contents.forEach(subId => { if (subId) delete splitSlots[subId]; });
    delete splitContents[id];
    if (activeSplitTarget && activeSplitTarget.splitId === id) activeSplitTarget = null;

  }
  const wasAt = assignments[id];
  delete assignments[id];
  nextLabel = wasAt;
  renderLabels();
  renderCards();
  updateStatus();
}

/* ── Label count controls ── */
function syncButtons() {
  document.getElementById('btn-dec').disabled = labelCount <= MIN;
  document.getElementById('btn-inc').disabled = labelCount >= MAX;
  document.getElementById('label-count').textContent = labelCount;
}

document.getElementById('btn-dec').addEventListener('click', () => {
  if (labelCount > MIN) { labelCount--; syncButtons(); renderLabels(); renderCards(); updateStatus(); }
});
document.getElementById('btn-inc').addEventListener('click', () => {
  if (labelCount < MAX) { labelCount++; syncButtons(); renderLabels(); renderCards(); updateStatus(); }
});

function syncCardButtons() {
  document.getElementById('btn-card-dec').disabled = cardLimit <= CARD_MIN;
  document.getElementById('btn-card-inc').disabled = cardLimit >= CARD_MAX;
  document.getElementById('card-count').textContent = cardLimit;
}
document.getElementById('btn-card-dec').addEventListener('click', () => {
  if (cardLimit > CARD_MIN) { cardLimit--; syncCardButtons(); updateStatus(); }
});
document.getElementById('btn-card-inc').addEventListener('click', () => {
  if (cardLimit < CARD_MAX) { cardLimit++; syncCardButtons(); updateStatus(); }
});

document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    activeDeckPreset = +btn.dataset.preset;
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    const filter = DECK_PRESETS[activeDeckPreset];
    if (filter) {
      Object.keys(assignments).forEach(id => {
        if (!id.startsWith('BLANK|') && !id.startsWith('JOKER|') && !id.startsWith('SPLIT|') && !id.startsWith('BLACK|')) {
          const { rank } = parseId(id);
          if (!filter.has(rank)) delete assignments[id];
        }
      });
      Object.keys(splitSlots).forEach(cardId => {
        const { rank } = parseId(cardId);
        if (!filter.has(rank)) removeSplitSubCard(cardId);
      });
      headSlots.forEach((cardId, i) => {
        if (!cardId) return;
        const { rank } = parseId(cardId);
        if (!filter.has(rank)) headSlots[i] = null;
      });
      rowSlots.forEach((cardId, i) => {
        if (!cardId) return;
        const { rank } = parseId(cardId);
        if (!filter.has(rank)) rowSlots[i] = null;
      });
    }
    renderLabels();
    renderCards();
    updateStatus();
  });
});

// Init
syncButtons();
syncCardButtons();
renderLabels();
renderCards();
updateStatus();
