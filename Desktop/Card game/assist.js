/* ── Assisted deal: tap the cards in deal order, get the winner ──────────────
   Reliable alternative to automatic video recognition. The user taps the hole
   cards (P1→P5 twice) then the 5 board cards; the app deals with the exact same
   Texas Hold'em logic as the rest of the site (computeWinners) and shows the
   winner. Uses main.js globals (assignments, headSlots, computeWinners, etc.). */
(() => {
const SUIT_SYMS = ['♠', '♥', '♣', '♦'];
const RANK_ORDER = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K'];
const picked = [];

const btn = document.createElement('button');
btn.className = 'preset-btn scan-btn';
btn.id = 'btn-assist';
btn.innerHTML = '&#127919; Assist';
btn.title = 'Tap the cards in deal order to get the winner';
document.querySelector('.header-controls').appendChild(btn);

const ov = document.createElement('div');
ov.id = 'assist-overlay';
ov.hidden = true;
ov.innerHTML = `
  <div class="assist-box">
    <div class="assist-head">
      <strong>Assisted deal</strong>
      <span class="assist-hint">Tap hole cards in order: P1→P${'{n}'} then again, then the 5 board cards.</span>
    </div>
    <div id="assist-picker"></div>
    <div class="assist-seq"><span class="assist-seq-label">Deal order:</span><div id="assist-chips"></div></div>
    <div id="assist-status"></div>
    <div class="assist-actions">
      <button class="preset-btn" id="assist-undo">Undo</button>
      <button class="preset-btn" id="assist-clear">Clear</button>
      <button class="preset-btn active" id="assist-win">Show Winner</button>
      <button class="preset-btn" id="assist-close">Close</button>
    </div>
    <div id="assist-winner"></div>
  </div>`;
document.body.appendChild(ov);

const picker = ov.querySelector('#assist-picker');
const chips = ov.querySelector('#assist-chips');
const statusEl = ov.querySelector('#assist-status');
const winnerEl = ov.querySelector('#assist-winner');
const hintEl = ov.querySelector('.assist-hint');

SUIT_SYMS.forEach(suit => {
  const row = document.createElement('div');
  row.className = 'assist-row';
  RANK_ORDER.forEach(rank => {
    const id = cid(suit, rank);
    const b = document.createElement('button');
    b.className = `assist-card ${clr(suit)}`;
    b.dataset.id = id;
    b.innerHTML = `<span class="ar">${rank}</span><span class="as">${suit}</span>`;
    b.addEventListener('click', () => addCard(id));
    row.appendChild(b);
  });
  picker.appendChild(row);
});

function holeNeed() { return 2 * labelCount; }
function capacity() { return holeNeed() + 5; }

function addCard(id) {
  if (picked.includes(id)) return;
  if (picked.length >= capacity()) { status('All slots filled (10 hole + 5 board).'); return; }
  picked.push(id);
  render();
}

function status(t) { statusEl.textContent = t; }

function render() {
  hintEl.textContent = `Tap hole cards in order: P1→P${labelCount} then again, then the 5 board cards.`;

  chips.innerHTML = '';
  picked.forEach((id, i) => {
    const { rank, suit } = parseId(id);
    const c = document.createElement('span');
    c.className = `assist-chip ${clr(suit)}`;
    c.innerHTML = `${rank}${suit}<i class="assist-x">×</i>`;
    c.querySelector('.assist-x').addEventListener('click', () => { picked.splice(i, 1); render(); });
    chips.appendChild(c);
  });

  picker.querySelectorAll('.assist-card').forEach(b => {
    b.classList.toggle('used', picked.includes(b.dataset.id));
  });

  const hn = holeNeed();
  const hole = Math.min(picked.length, hn);
  const board = Math.max(0, Math.min(picked.length - hn, 5));
  status(`${labelCount} players · hole cards ${hole}/${hn} · board ${board}/5`);
  winnerEl.textContent = '';
}

function dealFromTapped(ids) {
  Object.keys(assignments).forEach(k => delete assignments[k]);
  Object.keys(splitContents).forEach(k => delete splitContents[k]);
  Object.keys(splitSlots).forEach(k => delete splitSlots[k]);
  headSlots.fill(null);
  rowSlots.fill(null);
  foldedLabels.clear();
  nextLabel = 0;
  activeSplitTarget = null;
  activeHeadTarget = null;
  activeRowTarget = null;

  const players = Math.max(2, Math.min(MAX, labelCount));
  let i = 0;
  for (let round = 0; round < 2; round++) {
    for (let p = 0; p < players; p++) {
      if (i < ids.length) assignments[ids[i++]] = p;
    }
  }
  for (let b = 0; b < 5 && i < ids.length; b++) { headSlots[b] = ids[i++]; }

  cardLimit = 2;
  syncCardButtons();
  renderLabels();
  renderCards();
  updateStatus();
}

ov.querySelector('#assist-undo').addEventListener('click', () => { picked.pop(); render(); });
ov.querySelector('#assist-clear').addEventListener('click', () => { picked.length = 0; render(); });
ov.querySelector('#assist-close').addEventListener('click', () => { ov.hidden = true; });

ov.querySelector('#assist-win').addEventListener('click', () => {
  if (!picked.length) { status('Tap some cards first.'); return; }
  dealFromTapped(picked.slice());
  const results = computeWinners();
  if (!results.length) { winnerEl.textContent = 'No complete hands yet.'; return; }

  const w = results[0];
  const name = (labelNames[w.index] !== undefined && labelNames[w.index] !== '')
    ? labelNames[w.index] : `Player ${w.index + 1}`;
  winnerEl.innerHTML = `<span class="assist-win-label">WINNER</span> <strong>${name}</strong> — ${HAND_NAMES[w.best.category]}`;
});

btn.addEventListener('click', () => { ov.hidden = false; render(); });
render();
})();
