// Notebrook's practice screen on a real song: the sticky notes drive the sound, the page shows the picked part's sheet (alphaTab, following the sound),
// the stream shows its notes going by.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const PARTS = { vocals: ['#ff9f8c', '#c33d25'], drums: ['#bba9f2', '#5f45b8'], bass: ['#ffd45e', '#8f6200'], guitar: ['#82caf5', '#16659b'], piano: ['#93dfb9', '#14734b'], other: ['#ffb774', '#a9520c'] };
const IDS = Object.keys(PARTS), ZOOMS = [0.8, 0.9, 1, 1.15, 1.3, 1.5];
const EMPTY = {
  vocals: ['No vocals were heard in this song.', 'It sounds like an instrumental. If you hear a voice, it may have ended up in another part.'],
  other: ['No other instruments were heard in this song.', 'If you hear one, it may have ended up in another part.'],
  drums: ['No drums were heard in this song.', 'If you hear them, they may have ended up in another part, such as Others.'],
};
const emptyText = (k, name) => EMPTY[k] || [`No ${name.toLowerCase()} was heard in this song.`, 'If you hear one, it may have ended up in another part, such as Others.'];
const fail = e => { $('msg').textContent = 'Problem: ' + (e && e.message || e); console.log('fail', e && e.stack || e); };
window.onerror = m => fail(m);
const P = Engine.P;
window.P = P;
// this song's id: its results folder (or the id of the run making it, until its folder exists)
let SID = decodeURIComponent(location.pathname.split('/')[2] || '');
const API = () => '/api/s/' + encodeURIComponent(SID) + '/';

let info, notes, api, score, timing, L = null;
const S = {
  part: 'bass', ver: {}, gver: 0, notation: 'tab', all: {}, zoom: 2, perLine: 4, speed: 100, loop: null, count: false, click: false, tune: true,
  open: null, seen: {}, song: false, dl: false, pick: null, fmt: 'pdf', busy: false, video: 'small', more: false,
  vol: {}, mute: {}, solo: {}, ext: null, note: '', names: {},
};

// ---- time and bars (the sheet's bars: bar 1 is the first full bar) ----------------------------------------------------------------------------------------
const barAt = t => { let i = 0; while (i + 1 < info.bars.length && info.bars[i + 1][0] <= t + 1e-3) i++; return i; };
const barStart = i => info.bars[Math.max(0, Math.min(info.bars.length - 1, i))][0];
const barEnd = i => i + 1 < info.bars.length ? info.bars[i + 1][0] : info.seconds;
const nearestBar = t => {
  const i = barAt(t), c = [barStart(i)];
  if (i + 1 < info.bars.length) c.push(barStart(i + 1));
  if (t < info.bars[0][0]) c.push(0);                          // before the first bar: the song's start
  return c.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a);
};
const clock = x =>Math.floor(x / 60) + ':' + String(Math.floor(x % 60)).padStart(2, '0');
// seconds -> quarters from bar 1, along the beats the song map heard
let QT = [], QQ = [];
const quarters = t => {
  const n = QT.length; if (n < 2) return t * 2;
  let lo = 0, hi = n - 1;
  if (t <= QT[0]) return QQ[0] - (QT[0] - t) / (QT[1] - QT[0]) * (QQ[1] - QQ[0]);
  if (t >= QT[n - 1]) return QQ[n - 1] + (t - QT[n - 1]) / (QT[n - 1] - QT[n - 2]) * (QQ[n - 1] - QQ[n - 2]);
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (QT[m] <= t) lo = m; else hi = m; }
  return QQ[lo] + (t - QT[lo]) / (QT[hi] - QT[lo]) * (QQ[hi] - QQ[lo]);
};

// ---- what is picked ---------------------------------------------------------------------------------------------------------------------------------------
const part = (k = S.part) => info.parts[k];
const tracksOf = k => k === 'vocals' ? ['lead', 'backing'] : [k];
// the version of the picked part on the page: its sheet, its notes, its warning, or a blank page
function view() {
  const p = part();
  if (p.empty) return { blank: emptyText(p.id, p.name), notes: null };
  let v = p.views[0];
  if (p.views.length > 1) v = p.views.find(x => x.id === S.ver[p.id] && !x.off) || p.views.find(x => !x.off);
  const out = { ...v, warn: v.warn !== undefined ? v.warn : (p.warns[0] || '') };
  const names = !!S.names[p.id];                                 // "Detailed chord names" is set per part
  if (p.versions && S.gver === 1) return { ...out, sheet: names && p.versions[1].dsheet || 'chords', strum: true };
  if (S.all[p.id] && v.full) out.sheet = names && v.dfull || v.full;
  else if (names && v.dsheet) out.sheet = v.dsheet;            // the same sheet with the chords' detailed names
  if (!out.sheet && !out.blank) out.blank = ['This part has no sheet.', ''];
  return out;
}
const waveTrack = () => S.part === 'vocals' ? (view().track || (view().id === 'backing' ? 'backing' : 'lead')) : S.part;

// ---- sound: several parts can be soloed at once; the Vocals note speaks for its lead and backing together ---------------------------------------------------
const quiet = id => Object.values(S.solo).some(Boolean) ? !S.solo[id] : !!S.mute[id];
function levels() { Engine.levels(info.tracks.map(t => quiet(t.id) ? 0 : S.vol[t.id] / 100)); }
const volOf = k => Math.round(tracksOf(k).reduce((a, id) => a + S.vol[id], 0) / tracksOf(k).length);
function setVol(k, v) {
  const d = v - volOf(k);
  for (const id of tracksOf(k)) { S.vol[id] = Math.max(0, Math.min(100, k === 'vocals' ? S.vol[id] + d : v)); S.mute[id] = false; }
  levels();
}
const every = (k, key) => tracksOf(k).every(id => S[key][id]);
function flip(key, k) { const on = !every(k, key); for (const id of tracksOf(k)) S[key][id] = on; levels(); renderNotes(); }

// ---- icons ------------------------------------------------------------------------------------------------------------------------------------------------
const ARROW = '<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6l5 5 5-5"/></svg>';
const FLAG = c => `<svg width="14" height="16" viewBox="0 0 11 12" aria-hidden="true" style="flex:none;margin-top:3px"><path d="M1 0h1.6v12H1zM3.4 1H11L8.8 4 11 7H3.4z" fill="${c}"/></svg>`;
const PHONES = '<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 14v-3a7 7 0 0 1 14 0v3"/><path d="M3 12h3v5H4a1 1 0 0 1-1-1zM17 12h-3v5h2a1 1 0 0 0 1-1z" fill="currentColor"/></svg>';
const SPEAKER = off => `<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 8v4h3l4 3.5v-11L6 8z" fill="currentColor"/><path d="${off ? 'M13.5 8l4 4M17.5 8l-4 4' : 'M13 7.5a4 4 0 0 1 0 5M15.5 5a7.5 7.5 0 0 1 0 10'}"/></svg>`;
const sw = (act, label, desc, on) => `<label class="sw"><input type="checkbox" role="switch" data-act="${act}" ${on ? 'checked' : ''}><span class="track" aria-hidden="true"><span class="knob"></span></span><span><b>${esc(label)}</b><small>${esc(desc)}</small></span></label>`;
const slider = (act, v, label, cls = '') => `<input class="vol ${cls}" type="range" min="0" max="100" value="${v}" data-act="${act}" aria-label="${esc(label)}" title="${esc(label)}" style="--v:${v}%">`;
const soloBtn = (act, on, label) => `<button class="ib solo" data-act="${act}" aria-pressed="${on}" aria-label="${esc(label)}" title="${esc(label)}"><span>${PHONES}</span></button>`;
const muteBtn = (act, on, silent, label) => `<button class="ib mute" data-act="${act}" aria-pressed="${on}" aria-label="${esc(label)}" title="${esc(label)}"><span>${SPEAKER(silent)}</span></button>`;

// ---- the sticky notes -------------------------------------------------------------------------------------------------------------------------------------
function renderNotes() {
  const soloAny = Object.values(S.solo).some(Boolean), compact = innerWidth < 900;
  $('notes').innerHTML = IDS.map((k, i) => {
    const p = part(k), on = k === S.part, open = S.open === k, lo = p.name.toLowerCase(), silent = tracksOf(k).every(quiet);
    const muted = every(k, 'mute'), soloed = every(k, 'solo'), warn = p.warns.length > 0, up = !compact && i >= 3;
    let drop = '';
    if (open) {
      const checks = [];
      if (k === 'guitar' && p.views[0] && p.views[0].full) checks.push(sw('all:guitar', 'All notes', 'Also the chord notes one hand can’t hold', !!S.all.guitar));
      if (k === 'other' && p.views.some(v => v.full)) checks.push(sw('all:other', 'All notes', 'Every note that was heard, not only one player’s', !!S.all.other));
      if (p.views.some(v => v.dsheet)) checks.push(sw('names:' + k, 'Detailed chord names', 'With added notes and bass notes, like G/B', !!S.names[k]));
      const subs = k === 'vocals' && !p.empty ? p.voices.map(v => {
        const m = !!S.mute[v.id], so = !!S.solo[v.id], l = v.label.toLowerCase() + ' vocals';
        return `<div class="sub"><span>${esc(v.label)}${v.note ? `<small>${esc(v.note)}</small>` : ''}</span>${slider('vol:' + v.id, S.vol[v.id], 'Volume of the ' + l, quiet(v.id) ? 'quiet' : '')}${soloBtn('solo:' + v.id, so, (so ? 'Stop hearing only the ' : 'Hear only the ') + l)}${muteBtn('mute:' + v.id, m, quiet(v.id), (m ? 'Unmute the ' : 'Mute the ') + l)}<span style="flex:none;width:34px"></span></div>`;
      }).join('') : '';
      drop = `<div class="drop"><div class="glue" aria-hidden="true"></div>${p.warns.map(w => `<div class="wbox">${FLAG('#ffd23f')}<span>${esc(w)}</span></div>`).join('')}${p.facts.map(([a, b]) => `<div class="fact"><span>${esc(a)}</span><span>${esc(b)}</span></div>`).join('')}${subs}${checks.join('')}${p.say ? `<p>${esc(p.say)}</p>` : ''}${k === 'vocals' && !p.empty ? spareRow() + L.row() + (S.note ? `<p>${esc(S.note)}</p>` : '') : ''}</div>`;
    }
    return `<div class="note${on ? ' on' : ''}${open ? ' open' : ''}${p.empty ? ' blank' : ''}${up ? ' up' : ''}" data-pick="${k}" style="--c:${PARTS[k][0]}">
      <div class="glue" aria-hidden="true"></div>
      <div class="nrow">
        <button class="nname" data-act="pick:${k}" aria-pressed="${on}"><b>${esc(p.name)}</b>${p.sub ? `<small>${esc(p.sub)}</small>` : ''}</button>
        ${slider('vol:' + k, volOf(k), 'Volume of ' + lo, silent ? 'quiet' : '')}
        ${soloBtn('solo:' + k, soloed, (soloed ? 'Stop hearing only ' : 'Hear only ') + lo + (soloAny && !soloed ? ', with the others already chosen' : ''))}
        ${muteBtn('mute:' + k, muted, silent, (muted ? 'Unmute ' : 'Mute ') + lo)}
        <button class="more" data-act="open:${k}" aria-expanded="${open}" aria-label="${(open ? 'Less about ' : 'More about ') + lo + (warn && !S.seen[k] ? ', with a warning' : '')}" title="${open ? 'Less' : 'More'} about ${lo}">${ARROW}${warn && !S.seen[k] ? '<span class="dot" aria-hidden="true"></span>' : ''}</button>
      </div>${drop}</div>`;
  }).join('');
  $('veil').hidden = !S.open;
}

// ---- the page's header -------------------------------------------------------------------------------------------------------------------------------------
function renderHead() {
  const p = part(), v = view(), [tone, deep] = PARTS[S.part];
  document.documentElement.style.setProperty('--tone', tone);
  document.documentElement.style.setProperty('--deep', deep);
  let h = `<h2>${esc(p.name)}</h2>`;
  if (!p.empty && p.views.length > 1) {
    h += `<label class="pick"><span style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)">${S.part === 'vocals' ? 'Which voice' : 'Which instrument'}</span><select data-act="ver">${p.views.map(o => `<option value="${esc(o.id)}" ${o.off ? 'disabled' : ''} ${o.id === v.id ? 'selected' : ''}>${esc(o.label)}</option>`).join('')}</select><svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="#14262a" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6l5 5 5-5"/></svg></label>`;
  }
  h += '<div class="fill"></div>';
  if (!p.empty && p.versions) h += `<div class="seg" role="group" aria-label="Version">${p.versions.map((x, i) => `<button data-act="gver:${i}" aria-pressed="${S.gver === i}">${esc(x.label)}</button>`).join('')}</div>`;
  if (!v.blank && hasTab()) h += `<div class="seg" role="group" aria-label="Notation">${[['tab', 'Tab'], ['notes', 'Notes'], ['both', 'Both']].map(([id, l]) => `<button data-act="notation:${id}" aria-pressed="${S.notation === id}">${l}</button>`).join('')}</div>`;
  if (!v.blank) h += `<div class="step" role="group" aria-label="Size"><span>Size</span><button data-act="zoom:-1" aria-label="Smaller notes">−</button><output>${S.zoom + 1}</output><button data-act="zoom:1" aria-label="Larger notes">+</button></div>
    <div class="step" role="group" aria-label="Bars"><span>Bars</span><button data-act="bars:-1" aria-label="Fewer bars on a line">−</button><output>${perLine()}</output><button data-act="bars:1" aria-label="More bars on a line">+</button></div>`;
  $('phead').innerHTML = h;
  $('pwarn').hidden = !v.warn || p.empty;
  $('pwarn').innerHTML = v.warn ? FLAG('#9a6b00') + `<span>${esc(v.warn)}</span>` : '';
}

// ---- the sheet: alphaTab, moved along by the sound's clock (timing.json says when each beat of the score sounds) ---------------------------------------------
const perLine = () => { const w = $('sheet').clientWidth; return w < 420 ? 1 : w < 760 ? Math.min(2, S.perLine) : S.perLine; };
// whether the sheet has a tab: from the staves it was loaded with (staves), not the ones Tab / Notes / Both are showing now, or Notes would take the buttons away
const hasTab = () => !!score && score.tracks[0].staves.length > 1 && (staves ? staves.some(s => s[1]) : score.tracks[0].staves.some(s => s.showTablature));
let loadedSheet = null, staves = null, loading = 0, shownSystem = -1;
// while it plays, the page turns when the music reaches a new line: that line goes second from the top, the one before it stays in view (the first line: the top of the page)
function turn(force) {
  if (!score || !api.renderer.boundsLookup || (!P.on && !force)) return;
  const sys = api.renderer.boundsLookup.staffSystems, i = barAt(P.heard());
  const k = sys.findIndex(s => s.bars.some(b => b.index === i));
  if (k < 0 || (k === shownSystem && !force)) return;
  shownSystem = k;
  const behavior = force ? 'auto' : 'smooth';
  if (innerWidth < 900) { if (P.on) scrollTo({ top: $('atwrap').getBoundingClientRect().top + scrollY + (k === 0 ? 0 : sys[k - 1].realBounds.y) - 70, behavior }); return; }   // one column: the window scrolls
  $('sheet').scrollTo({ top: k === 0 ? 0 : $('atwrap').offsetTop + sys[k - 1].realBounds.y - 8, behavior });
}
function notation() {
  if (!score) return;
  const st = score.tracks[0].staves;
  if (!staves) staves = st.map(s => [s.showStandardNotation, s.showTablature]);
  st.forEach((s, i) => { s.showStandardNotation = staves[i][0]; s.showTablature = staves[i][1]; });
  if (hasTab()) st.forEach((s, i) => {
    const isTab = staves[i][1] && !staves[i][0];
    if ((S.notation === 'tab' && !isTab) || (S.notation === 'notes' && isTab)) { s.showStandardNotation = false; s.showTablature = false; }
  });
  chordsOnTab(hasTab() && S.notation === 'tab');
}
// the chord names and the lyrics belong to the notes' staff: with the tab alone they are put on the tab's beats (each on the beat sounding at its place), and taken off
// again otherwise, or Both would show them twice
let tabChords = null, tabWords = null;
function chordsOnTab(on) {
  const st = score.tracks[0].staves, a = st.find((x, i) => staves[i][0]), b = st.find((x, i) => staves[i][1] && !staves[i][0]);
  if (!a || !b) return;
  if (!tabChords) {
    tabChords = []; tabWords = new Map();
    for (const [id, c] of a.chords) b.addChord(id, c);
    a.bars.forEach((bar, i) => {
      const beats = b.bars[i] ? b.bars[i].voices[0].beats : [];
      for (const x of bar.voices[0].beats) {
        if (!x.chordId && !x.lyrics) continue;
        let t = null;
        for (const y of beats) if (y.playbackStart <= x.playbackStart) t = y;
        if (!t) continue;
        if (x.chordId && !t.chordId) tabChords.push([t, x.chordId]);
        if (x.lyrics) tabWords.set(t, [(tabWords.get(t) || [''])[0] + ((tabWords.get(t) || [''])[0] ? ' ' : '') + x.lyrics.join(' ')]);
      }
    });
  }
  for (const [t, id] of tabChords) t.chordId = on ? id : null;
  for (const [t, w] of tabWords) t.lyrics = on ? w : null;
}
async function loadSheet() {
  const v = view();
  $('blank').hidden = !v.blank;
  $('atwrap').hidden = !!v.blank;
  if (v.blank) {
    $('blank').innerHTML = `<div>${esc(v.blank[0])}</div>${v.blank[1] ? `<p>${esc(v.blank[1])}</p>` : ''}${v.id === 'backing' && (S.ext || {}).spare_part !== 'lead' ? spareBits(true) : ''}`;
    loadedSheet = null; score = null; renderHead(); drawMarks(); return;
  }
  const words = !!(L && L.inScore()), key = v.sheet + (words ? '|lyrics' : '');
  if (key === loadedSheet) return;
  const n = ++loading;
  loadedSheet = key; staves = null; tabChords = null;
  const x = await (await fetch(API() + 'score/' + encodeURIComponent(v.sheet) + '.musicxml' + (words ? '?lyrics=true' : ''))).arrayBuffer();
  if (n !== loading) return;
  score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(x), api.settings);
  wordsSaved = words ? Words.save(score) : null; fitWords();
  restBars = new Set(score.masterBars.map((m, i) => i).filter(i => score.tracks[0].staves.every(st => { const v = st.bars[i] && st.bars[i].voices; return v && v[0].beats.length === 1 && v.every(x => x.beats.every(b => b.isRest)); })));
  score.applyFlatSyncPoints(timing.map(([i, p, ms]) => ({ barIndex: i, barOccurence: 0, barPosition: p, millisecondOffset: ms })));
  notation();
  renderHead();
  api.settings.display.barsPerRow = perLine();
  api.updateSettings();
  api.renderScore(score, [0]);
}
// the words in the score are fitted to the drawn sheet (words.js): drawn as given, hidden, then again with the bars widened and close words joined, until nothing changes
let wordsSaved = null, wordsRounds = 0;
function fitWords() {
  wordsRounds = wordsSaved ? 0 : 4;
  if (wordsSaved) Words.reset(score, wordsSaved);
  api.settings.display.systemsLayoutMode = alphaTab.SystemsLayoutMode.Automatic;
  $('at').style.visibility = wordsSaved ? 'hidden' : '';
}
function rerender() { if (!score) return; fitWords(); notation(); api.settings.display.barsPerRow = perLine(); api.settings.display.scale = ZOOMS[S.zoom]; api.updateSettings(); api.render(); }
const tell = () => { const o = api && api.player && api.player.output; if (o && o.updatePosition) o.updatePosition(P.heard() * 1000); };

// a bar holding only a rest: alphaTab draws the rest, and puts its cursor, in the middle of the bar. There the app's own cursor goes across the bar instead,
// from where a first note would stand (the start of the bar's beat area) to its end, along with the sound
let restBars = new Set(), barBox = new Map(), staleX = null, staleSince = 0;
function restCursor() {
  const c = document.querySelector('#at .at-cursor-beat'), mine = $('restcur');
  const t = P.heard(), i = info ? barAt(t) : -1, mb = score && restBars.has(i) ? barBox.get(i) : null;
  const show = !!(c && mb && mb.bars[0] && mb.bars[0].beats[0]);
  const cx = c ? new DOMMatrix(getComputedStyle(c).transform).m41 : 0;
  if (show) {
    const x0 = mb.bars[0].beats[0].realBounds.x + 4, x1 = mb.realBounds.x + mb.realBounds.w - 6, v = mb.visualBounds;   // the same height as alphaTab's cursor
    const f = Math.max(0, Math.min(1, (t - barStart(i)) / Math.max(0.01, barEnd(i) - barStart(i))));
    mine.style.transform = `translate(${(x0 + f * (x1 - x0)).toFixed(1)}px, ${v.y}px)`;
    mine.style.height = v.h + 'px';
    staleX = cx; staleSince = performance.now();
  } else if (staleX !== null && (cx !== staleX || performance.now() - staleSince > 200)) staleX = null;
  if (mine.hidden === show) mine.hidden = !show;
  $('at').classList.toggle('restbar', show || staleX !== null);     // alphaTab's own cursor comes back once it has left the rest (no frame at its old place)
}

// repeated bars are tinted in the part's colour, on the sheet and in the bottom bar
function drawMarks() {
  const m = $('marks'); m.innerHTML = '';
  drawRap();
  const L = S.loop;
  $('loopSpan').hidden = !L;
  if (L) { const a = barStart(L[0]) / info.seconds * 100, b = barEnd(L[1]) / info.seconds * 100; Object.assign($('loopSpan').style, { left: a + '%', width: (b - a) + '%' }); }
  $('loopNote').textContent = L ? (L[0] === L[1] ? `Repeating bar ${info.bars[L[0]][1]}` : `Repeating bars ${info.bars[L[0]][1]}–${info.bars[L[1]][1]}`) : '';
  $('loopBox').hidden = !L;
  if (L) { learned = true; try { localStorage.setItem('notebrook.repeatLearned', '1'); } catch (e) {} }
  $('hint').hidden = learned || !overSheet || !score;
  if (!L || !score || !api.renderer.boundsLookup) return;
  for (const sys of api.renderer.boundsLookup.staffSystems) for (const b of sys.bars) {
    if (b.index < L[0] || b.index > L[1]) continue;
    const r = b.realBounds, d = document.createElement('div');
    d.className = 'tint';
    Object.assign(d.style, { left: r.x + 'px', top: r.y + 'px', width: r.w + 'px', height: r.h + 'px' });
    m.append(d);
  }
}
// a click outside the repeated bars (on the sheet or the waveform) ends the repeat
const outside = t => S.loop && (t < barStart(S.loop[0]) - 0.02 || t >= barEnd(S.loop[1]));
// the repeat hint: a small note over the sheet while the mouse is on it, until the person's first repeat (remembered in the browser)
let learned = false, overSheet = false;
try { learned = localStorage.getItem('notebrook.repeatLearned') === '1'; } catch (e) {}
// rap on the lead: a bar is hatched where rap fills at least half of it (the sheet itself says "Rap" and "Sung" where it changes)
function drawRap() {
  const v = view(), spans = v.rap || [];
  if (!spans.length || !score || !api.renderer.boundsLookup) return;
  const rap = new Set();
  info.bars.forEach((b, i) => {
    const a = barStart(i), e = barEnd(i), cover = spans.reduce((n, [x, y]) => n + Math.max(0, Math.min(e, y) - Math.max(a, x)), 0);
    if (cover >= (e - a) / 2) rap.add(i);
  });
  for (const sys of api.renderer.boundsLookup.staffSystems) for (const b of sys.bars) {
    if (!rap.has(b.index)) continue;
    const r = b.realBounds, d = document.createElement('div');
    d.className = 'rap';
    Object.assign(d.style, { left: r.x + 'px', top: r.y + 'px', width: r.w + 'px', height: r.h + 'px' });
    $('marks').append(d);
  }
}
function setLoop(a, b) {
  S.loop = a === null ? null : [Math.min(a, b), Math.max(a, b)];
  Engine.repeat(S.loop ? [barStart(S.loop[0]), barEnd(S.loop[1])] : null);
  drawMarks();
}
// which bar of the drawn sheet is under the mouse
function barUnder(e) {
  if (!score || !api.renderer.boundsLookup) return null;
  const r = $('at').getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
  for (const sys of api.renderer.boundsLookup.staffSystems) {
    const s = sys.realBounds;
    if (y < s.y || y > s.y + s.h) continue;
    let best = null;
    for (const b of sys.bars) { if (x >= b.realBounds.x - 2) best = b.index; }
    return best;
  }
  return null;
}

// ---- the stream: the part's notes on a grid of sixteenths, moving right to left past the "now" line; past it every cell comes loose and drifts off -----------
const LANES = [[35, 36], [37, 38, 40], [41, 43], [45, 47], [48, 50], [42, 44, 46], [51, 53, 59], [49, 52, 55, 57]];
const lane = p => { const i = LANES.findIndex(l => l.includes(p)); return i < 0 ? 2 : i; };
let roll = null, rollKey = '';
function makeRoll() {
  const v = view(), key = S.part + '|' + (v.notes || '');
  if (key === rollKey) return;
  rollKey = key;
  const ns = v.notes && !v.blank ? notes[v.notes] || [] : v.notes && v.blank ? [] : [];
  const drums = S.part === 'drums';
  const list = ns.map(([s, e, p]) => ({ a: quarters(s), b: quarters(Math.max(e, s + 0.02)), pitch: drums ? lane(p) : p })).sort((x, y) => x.a - y.a);
  const ps = list.map(q => q.pitch);
  let lo = ps.length ? Math.min(...ps) : 60, hi = ps.length ? Math.max(...ps) : 61;
  if (drums) { const used = [...new Set(ps)].sort((a, b) => a - b); const at = new Map(used.map((u, i) => [u, i])); list.forEach(q => { q.pitch = at.get(q.pitch); }); lo = 0; hi = Math.max(0, used.length - 1); }
  const longest = list.reduce((m, q) => Math.max(m, q.b - q.a), 0);
  roll = { list, lo, hi, longest, bars: info.bars.map(b => quarters(b[0])) };
}
const hash = (a, b, k) => { const x = Math.sin(a * 127.1 + b * 311.7 + k * 74.7) * 43758.5453; return x - Math.floor(x); };
function drawBrook() {
  const c = $('brook');
  if (!roll || !c) return;
  const w = c.clientWidth, h = c.clientHeight, r = devicePixelRatio || 1;
  if (!w || !h) return;
  if (c.width !== Math.round(w * r) || c.height !== Math.round(h * r)) { c.width = Math.round(w * r); c.height = Math.round(h * r); }
  const g = c.getContext('2d'), pos = quarters(P.heard()), bw = w / 3.1 / 4, now = Math.round(w * 0.32), tone = PARTS[S.part][0];
  const cw = bw / 4, lo = roll.lo - 1, hi = roll.hi + 1, rows = hi - lo + 1, ch = Math.max(2.5, Math.min(12, (h - 12) / rows)), top = (h - rows * ch) / 2;
  const X = t => now + (t - pos) * bw, Y = p => top + (hi - p) * ch;
  const block = (x, y, bx, by, rad) => { g.beginPath(); if (g.roundRect) g.roundRect(x, y, bx, by, Math.max(0, rad)); else g.rect(x, y, bx, by); g.fill(); };
  const empty = 'rgba(127, 192, 191, 0.09)', T = [1, 3, 5].map(i => parseInt(tone.slice(i, i + 2), 16)), WATER = [92, 178, 236];
  const mixTo = (a, t, al) => `rgba(${a.map((v, i) => Math.round(v + (WATER[i] - v) * t)).join(', ')}, ${al})`;
  g.setTransform(r, 0, 0, r, 0, 0);
  g.clearRect(0, 0, w, h);
  const back = (now + 30) / bw, ahead = (w - now) / bw, live = [], cells = new Map();
  // the notes near "now", found by their start (sorted), going back as far as the longest note
  let i0 = 0, i1 = roll.list.length;
  while (i0 < i1) { const m = (i0 + i1) >> 1; if (roll.list[m].a < pos - back - roll.longest) i0 = m + 1; else i1 = m; }
  for (let i = i0; i < roll.list.length && roll.list[i].a < pos + ahead; i++) {
    const q = roll.list[i];
    if (q.b < pos - back) continue;
    live.push(q);
    const a = Math.round(q.a * 4), b = Math.max(a + 1, Math.round(q.b * 4));
    for (let j = Math.max(a, Math.floor((pos - back) * 4)); j < b; j++) cells.set(j * 512 + (hi - q.pitch), pos >= q.a && pos < q.b ? 2 : 1);
  }
  const jNow = Math.floor(pos * 4), j0 = Math.floor((pos - back) * 4), j1 = Math.ceil((pos + ahead) * 4), edge = X(jNow / 4);
  // upstream: the grid as it is, with the notes on it
  g.save();
  g.beginPath(); g.rect(edge, 0, w - edge, h); g.clip();
  g.fillStyle = empty;
  for (let j = jNow; j <= j1; j++) for (let row = 0; row < rows; row++) block(X(j / 4) + 0.6, top + row * ch + 0.6, cw - 1.2, ch - 1.2, 1.5);
  g.fillStyle = 'rgba(207, 230, 230, 0.16)';
  for (const b of roll.bars) if (b > pos - back && b < pos + ahead) g.fillRect(X(b), 0, 1, h);
  for (const q of live) {
    if (q.b <= pos) continue;
    const on = pos >= q.a;
    g.shadowColor = on ? tone : 'transparent'; g.shadowBlur = on ? 12 : 0;
    g.fillStyle = on ? '#ffffff' : tone;
    block(X(q.a) + 0.5, Y(q.pitch) + 0.4, Math.max(cw, X(q.b) - X(q.a)) - 1, ch - 0.8, Math.min(3, ch / 2));
  }
  g.restore();
  // downstream: cells come loose and drift off as shrinking rounded blocks
  for (let j = jNow - 1; j >= j0; j--) {
    const x0 = X(j / 4), age = edge - x0 - cw;
    for (let row = 0; row < rows; row++) {
      const v = cells.get(j * 512 + row), start = 2 + hash(j, row, 1) * now * 0.6;
      let x = x0, y = top + row * ch, k = 0;
      if (age > start) {
        const d = age - start, life = 22 + hash(j, row, 2) * 48;
        k = d / life;
        if (k >= 1) continue;
        x -= d * (0.4 + hash(j, row, 3) * 1.5);
        y += (hash(j, row, 4) - 0.5) * d * 1.2;
      }
      if (x + cw < -2) continue;
      if (!v && k === 0 && age < start) { g.fillStyle = empty; block(x + 0.6, y + 0.6, cw - 1.2, ch - 1.2, 1.5); continue; }
      const sx = (cw - 1.2) * (1 - k), sy = (ch - 1.2) * (1 - k);
      const blue = Math.min(1, Math.max(0, age / (now * 1.1)) * 0.6 + k * 0.7);
      g.fillStyle = v ? mixTo(v === 2 ? [255, 255, 255] : T, blue, 1 - k * 0.45) : mixTo([127, 192, 191], blue, 0.09 + blue * 0.16);
      block(x + (cw - sx) / 2, y + (ch - sy) / 2, sx, sy, Math.min(sx, sy) * 0.35);
    }
  }
  g.fillStyle = '#ffffff';
  g.fillRect(now - 1, 4, 2, h - 8);
  c.setAttribute('aria-label', 'The notes of the ' + (S.part === 'vocals' || S.part === 'other' ? (view().label || part().name) : part().name).toLowerCase() + ' going by');
}

// ---- the bottom bar ---------------------------------------------------------------------------------------------------------------------------------------
const waves = {};
let wave = null;
async function loadWave() {
  const t = waveTrack();
  if (!waves[t]) waves[t] = fetch(API() + 'wave?track=' + t).then(r => r.json()).then(v => {
    const out = [];
    for (let i = 0; i < 280; i++) { const a = Math.floor(i / 280 * v.length), b = Math.max(a + 1, Math.floor((i + 1) / 280 * v.length)); out.push(Math.max(...v.slice(a, b))); }
    return out;
  });
  wave = await waves[t];
  drawWave(true);
}
let waveDone = -1;
function drawWave(force) {
  if (!wave) return;
  const done = Math.round(P.heard() / info.seconds * 280);
  if (done === waveDone && !force) return;
  waveDone = done;
  const path = (a, b) => wave.map((v, i) => i >= a && i < b ? `M${(i / 280 * 1000 + 1.5).toFixed(1)} ${(24 - (1 + v * 19)).toFixed(1)}V${(24 + 1 + v * 19).toFixed(1)}` : '').join('');
  $('waveDone').setAttribute('d', path(0, done));
  $('waveLeft').setAttribute('d', path(done, 280));
}
let lastBar = -1;
function footer() {
  const t = P.heard(), i = barAt(t);
  $('time').textContent = clock(t) + ' / ' + clock(info.seconds);
  if (i !== lastBar) { lastBar = i; $('bar').textContent = 'Bar ' + info.bars[i][1]; renderChip(); }
  if (document.activeElement !== $('seek')) $('seek').value = Math.round(1000 * t / info.seconds);
  const vs = $('vscrub');
  if (vs && document.activeElement !== vs) { vs.value = Math.round(1000 * t / info.seconds); vs.style.setProperty('--v', vs.value / 10 + '%'); }
  drawWave();
}
function playing(on) {
  for (const [icon, btn] of [['playIcon', $('play')], ['vplayIcon', document.querySelector('[data-act="vplay"]')]]) {   // the bottom bar's button and the video's
    if (!$(icon) || !btn) continue;
    $(icon).setAttribute('d', on ? 'M6 4h5v18H6zM15 4h5v18h-5z' : 'M7 3.5v19L22 13z');
    if (icon === 'vplayIcon') $('frame').classList.toggle('on', on);
    btn.setAttribute('aria-label', on ? 'Pause' : 'Play'); if (icon === 'vplayIcon') btn.title = on ? 'Pause' : 'Play';
  }
}
function play() {
  if (P.on) return;
  Engine.play(S.count);
  playing(true);
}
function pause() { Engine.pause(); playing(false); syncSheet(); tell(); }
// the sheet is told to play only once the music is heard: while it waits (the count-in, the first moment), alphaTab would slide its cursor towards the next beat
let sheetGoing = false;
function syncSheet() {
  if (!api || !api.player) return;
  const going = P.on && Engine.C.currentTime - (Engine.C.outputLatency || 0) >= P.since;
  if (going === sheetGoing) return;
  sheetGoing = going;
  if (going) api.play(); else { api.pause(); tell(); }
}
// stay: the bar went to was clicked on the sheet, so it is in view: the page stays where it is (its line counts as the one shown, so playing turns from there)
function seek(t, stay) {
  Engine.seek(t); tell(); drawWave(true);
  if (!stay) { setTimeout(() => turn(true), 0); return; }
  const sys = score && api.renderer.boundsLookup ? api.renderer.boundsLookup.staffSystems : [], i = barAt(t);
  const k = sys.findIndex(x => x.bars.some(b => b.index === i));
  if (k >= 0) shownSystem = k;
}
window.seek = seek;
window.setSpeed = r => { S.speed = Math.round(r * 100); $('speed').value = S.speed; speedShown(); Engine.speed(r); };
const speedShown = () => { $('speedOut').textContent = S.speed + '%'; $('speed').style.setProperty('--v', (S.speed - 40) / 60 * 100 + '%'); $('moreBtn').textContent = S.more ? 'Less' : 'Speed ' + S.speed + '%'; };

// ---- the top bar: the song menu and downloads ---------------------------------------------------------------------------------------------------------------
function renderChip() {
  const i = Math.max(0, lastBar), keys = info.keys.filter(k => k[0] <= i), key = (keys.pop() || info.keys[0] || [0, ''])[1];
  $('chip').hidden = false;
  $('chip').innerHTML = `${key ? `<span>${esc(key)}</span><i>·</i>` : ''}<span>${Math.round(info.bpm || 0)} beats a minute</span><svg class="turn" width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6l5 5 5-5"/></svg>`;
}
function renderSong() {
  $('chip').setAttribute('aria-expanded', S.song);
  $('songMenu').hidden = !S.song;
  if (!S.song) return;
  const c = info.cents, tune = Math.abs(c) >= 5 ? sw('tune', 'Use standard tuning', `The song is ${Math.abs(c)} cents ${c > 0 ? 'sharp' : 'flat'}. This shifts it, so a normally tuned instrument fits.`, S.tune) + '<hr>' : '';
  $('songMenu').innerHTML = `${tune}<div style="font-weight:700">Stem separation model</div>
    <div class="models" role="radiogroup" aria-label="Stem separation model">
      ${MODELS.map(([m, n, tag]) => { const st = models()[m], on = st === 'in use';
        return `<button class="model" role="radio" aria-checked="${on}" ${st === 'ready' ? `data-act="use:${m}"` : 'disabled'}><span class="radio${on || st === 'ready' ? '' : ' fade'}"></span><span class="nm${on || st === 'ready' ? '' : ' fade'}">${n} <span>${tag}</span></span><span class="st">${{ 'in use': 'In use', ready: 'Ready', making: `Being made · ${(S.ext || {}).making_percent || 0}%`, failed: 'Something went wrong', missing: 'Not made yet' }[st]}</span></button>`; }).join('')}
    </div>
    <p>River keeps whole instruments in the right part, but a little sound can leak between parts. Canal separates each instrument more cleanly, but now and then puts one in the wrong part. The drums are the same in both.</p>
    ${MODELS.filter(([m]) => ['missing', 'failed'].includes(models()[m])).map(([m, n]) => (S.ext || {}).making ? '' : `<button class="dark" style="align-self:flex-start" data-act="make:${m}">Make ${n} too</button><p class="small">This could take a few minutes.</p>`).join('')}
    ${S.note ? `<p class="small">${esc(S.note)}</p>` : ''}`;
}
const MODELS = [['river', 'River', 'recommended'], ['canal', 'Canal', '']];
const models = () => (S.ext && S.ext.models) || { river: info.model === 'river' ? 'in use' : 'missing', canal: info.model === 'canal' ? 'in use' : 'missing' };
// the spare vocal part (GAME, made only when asked for): always offered unless no backing was heard; on a bad split it stands in for the lead
function spareBits(page) {
  const e = S.ext || {}, lead = e.spare_part === 'lead';
  const say = t => `<p>${esc(t)}</p>`, note = S.note ? say(S.note) : '';
  switch (e.spare) {
    case 'impossible': return page ? '' : say('No backing vocals were heard, so there is no spare to make.');
    case 'making': return say('Making the spare. This takes a minute or two, and you can keep playing.');
    case 'made': return say(page ? 'The spare version is in the list above the sheet.' : 'The spare is in the list above the sheet.');
    default: return (e.spare === 'failed' ? say('The spare could not be made.') : '') +
      say(page ? 'If you hear singing here, a spare version can fill it in. It is rougher and follows one voice only.'
        : lead ? 'Is the lead wrong? A spare version can stand in. It is rougher and follows one voice only.' : 'Is a lot of the backing missing? A spare version can fill it in. It is rougher and follows one voice only.') +
      `<button class="dark act" data-act="make:spare">Make a spare ${lead ? 'lead' : 'backing'}</button>` + note;
  }
}
// the vocals' details: the spare as one row, its explanation folding out from its ?
function spareRow() {
  const e = S.ext || {}, lead = e.spare_part === 'lead';
  const why = lead ? 'Is the lead wrong? A spare version can stand in. It is rougher and follows one voice only.' : 'Is a lot of the backing missing? A spare version can fill it in. It is rougher and follows one voice only.';
  const inner = { impossible: '<span>No backing was heard</span>', making: '<span>Being made, about a minute</span>', made: '<span>Ready, in the list above the sheet</span>' }[e.spare]
    || `${e.spare === 'failed' ? '<span>Couldn’t be made</span>' : ''}<button class="dark mini" data-act="make:spare">Make a spare ${lead ? 'lead' : 'backing'}</button>`;
  const q = e.spare !== 'impossible', label = S.spareInfo ? 'Hide what the spare is' : 'What is the spare?';
  return `<div class="drow"><span class="dl">Spare</span><div class="dc">${inner}</div>${q ? `<button class="qbtn" data-act="spareinfo" aria-expanded="${!!S.spareInfo}" aria-label="${label}" title="${label}"><span>?</span></button>` : ''}</div>${q && S.spareInfo ? `<p class="dinfo">${esc(why)}</p>` : ''}`;
}
// what this song is making (its other model, its spare), asked every 2 s while something is made, every 10 s otherwise; when it is done the song's facts are read again
let polling = null;
async function pollState() {
  clearTimeout(polling);
  try {
    const st = await (await fetch(API() + 'state')).json(), was = S.ext && S.ext.making;
    const lyr = x => x && JSON.stringify([x.lyrics, x.lyrics_old, x.making === 'lyrics' && x.making_percent]);
    const changed = JSON.stringify([st.models, st.spare, st.making, st.lyrics, st.lyrics_old]) !== JSON.stringify(S.ext && [S.ext.models, S.ext.spare, S.ext.making, S.ext.lyrics, S.ext.lyrics_old]);
    const lyrChanged = lyr(st) !== lyr(S.ext);
    S.ext = st;
    if (was && !st.making) { S.note = ''; if (was === 'lyrics') await L.load(); await refreshFacts(); }
    else if (changed) { renderNotes(); if (view().blank) loadSheet(); }
    if (lyrChanged && !(was && !st.making)) L.band();
    if (S.song) renderSong();
  } catch (e) {}
  polling = setTimeout(pollState, S.ext && S.ext.making ? 2000 : 10000);
}
async function refreshFacts() {
  const [i2, n2] = await Promise.all([fetch(API() + 'song').then(r => r.json()), fetch(API() + 'notes').then(r => r.json())]);
  if (i2.model !== info.model) { location.reload(); return; }
  Object.assign(info, { parts: i2.parts, downloads: i2.downloads }); notes = n2;
  rollKey = ''; loadedSheet = null;
  renderNotes(); renderHead(); loadSheet(); makeRoll(); drawBrook(); renderDl();
}
async function makeMore(what) {
  S.note = '';
  const r = await fetch(API() + 'make?what=' + what, { method: 'POST' });
  if (r.status === 409) { const d = (await r.json()).detail || {}; S.note = `Currently running: “${d.busy || 'another song'}”. Try again when it is finished.`; }
  else if (!r.ok) S.note = 'It could not be started.';
  else S.ext = { ...(S.ext || {}), making: what, spare: what === 'spare' ? 'making' : (S.ext || {}).spare, models: { ...models(), ...(what !== 'spare' ? { [what]: 'making' } : {}) }, making_percent: 0 };
  renderNotes(); renderSong(); if (view().blank) loadSheet();
  pollState();
}
async function useModel(m) {
  const r = await fetch(API() + 'use?model=' + m, { method: 'POST' });
  if (!r.ok) return;
  sessionStorage.setItem('nb.resume', JSON.stringify({ id: SID, t: P.heard(), part: S.part }));    // the page is loaded again with the other stems, at the same place
  location.reload();
}
const KINDS = ['sound', 'midi', 'sheet'];
const can = (k, x) => (info.downloads[k] || {})[x] > 0;
function picked() { return S.pick || { [S.part]: { sound: true, midi: true, sheet: true } }; }
function renderDl() {
  $('dlBtn').setAttribute('aria-expanded', S.dl);
  $('dlMenu').hidden = !S.dl;
  if (!S.dl) return;
  const pk = picked(), on = (k, x) => !!(pk[k] && pk[k][x]) && can(k, x), everyOn = x => IDS.every(k => !can(k, x) || on(k, x));
  const files = IDS.reduce((n, k) => n + KINDS.filter(x => on(k, x)).reduce((m, x) => m + info.downloads[k][x], 0), 0);
  const midi = IDS.some(k => on(k, 'midi'));
  $('dlMenu').innerHTML = `<div class="grid"><span style="font-weight:700">Pick what to download</span><span class="h">Sound</span><span class="h">MIDI</span><span class="h">Sheet</span>
    <span style="font-weight:700">Everything</span>${KINDS.map((x, i) => `<label><input type="checkbox" data-act="pickall:${x}" ${everyOn(x) ? 'checked' : ''} aria-label="Every part, ${['sound', 'MIDI', 'sheet'][i]}"></label>`).join('')}
    ${IDS.map(k => `<span style="font-weight:500;padding-left:12px">${esc(part(k).name)}</span>${KINDS.map((x, i) => `<label><input type="checkbox" data-act="pick:${k}:${x}" ${on(k, x) ? 'checked' : ''} ${can(k, x) ? '' : 'disabled'} aria-label="${esc(part(k).name)}, ${['sound', 'MIDI', 'sheet'][i]}"></label>`).join('')}`).join('')}</div>
    <div style="display:flex;flex-wrap:wrap;align-items:center;gap:8px 12px"><span>Sheets as</span><div class="seg" role="group" aria-label="Sheet format">${[['pdf', 'PDF'], ['musicxml', 'MusicXML']].map(([id, l]) => `<button data-act="fmt:${id}" aria-pressed="${S.fmt === id}">${l}</button>`).join('')}</div></div>
    ${(S.ext || {}).lyrics_old ? sw('dllyrics', 'With lyrics', 'The words under the bars of each sheet', !!S.dlLyrics) : ''}
    ${midi && info.check_by_ear ? `<div class="wbox" style="background:#fff1bf;color:#14262a">${FLAG('#9a6b00')}<span>The tempo in the MIDI files may be off: check it by ear.</span></div>` : ''}
    <div class="small">All from ${info.model === 'canal' ? 'Canal' : 'River'}, the separation in use.</div>
    <button class="dark" data-act="fetch" ${files && !S.busy ? '' : 'disabled'}>${S.busy ? 'Preparing the files…' : files ? `Download ${files} file${files > 1 ? 's' : ''}` : 'Pick something above'}</button>`;
}
async function fetchFiles() {
  const pk = picked(), list = IDS.flatMap(k => KINDS.filter(x => pk[k] && pk[k][x] && can(k, x)).map(x => k + '.' + x));
  S.busy = true; renderDl();
  try {
    const r = await fetch(API() + `download?pick=${list.join(',')}&sheets=${S.fmt}&lyrics=${!!(S.dlLyrics && (S.ext || {}).lyrics_old)}`);
    if (!r.ok) throw Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const name = decodeURIComponent((/filename\*=utf-8''([^;]+)/i.exec(r.headers.get('content-disposition') || '') || /filename="?([^";]+)/i.exec(r.headers.get('content-disposition') || '') || [0, 'download'])[1]);
    const url = URL.createObjectURL(await r.blob()), a = document.createElement('a');
    a.href = url; a.download = name; document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
    window.downloaded = name;
    S.dl = false;
  } catch (e) { fail(e); } finally { S.busy = false; renderDl(); }
}

// ---- the video ----------------------------------------------------------------------------------------------------------------------------------------------
function renderArt() {
  const a = $('art');
  $('stage').classList.toggle('big', S.video === 'big' && info.video && innerWidth >= 900);
  if (!info.video) {                                              // the song's cover art in the video's place, from the file's tags; or a small note
    a.setAttribute('aria-label', 'Cover art');
    a.innerHTML = info.cover ? `<div class="frame coverart"><img src="${API()}cover" alt="Cover art of ${esc(info.title)}"></div>` : '<div class="noart">No cover art</div>';
    return;
  }
  let v = $('video');
  if (!v) {
    a.innerHTML = `<div class="frame" id="frame"><video id="video" muted playsinline preload="auto" src="${API()}video" aria-label="The video"></video>
      <input class="vscrub" id="vscrub" type="range" min="0" max="1000" value="0" aria-label="Position in the video" style="--v:0%">
      <button class="vplay" data-act="vplay"><svg width="26" height="26" viewBox="0 0 26 26" fill="currentColor" aria-hidden="true"><path id="vplayIcon"/></svg></button>
      <div class="vbtns"><button class="size" data-act="vsize"><svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path id="sizeIcon"/></svg></button>
      <button data-act="vhide" aria-label="Hide the video" title="Hide the video"><svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 10h12"/></svg></button></div></div>
      <button class="showv" data-act="vshow" hidden><svg width="20" height="18" viewBox="0 0 20 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M2 3h11v12H2zM13 8l5-3v8l-5-3"/></svg><span>Show the video</span></button>`;
    v = $('video');
    v.onclick = () => { if (P.on) pause(); else play(); };      // a click anywhere on the picture plays or pauses, like the button in its middle
    playing(P.on);
  }
  const big = S.video === 'big', label = big ? 'Make the video smaller' : 'Make the video larger';
  $('frame').hidden = S.video === 'hidden';
  a.querySelector('.showv').hidden = S.video !== 'hidden';
  const b = a.querySelector('.size'); b.setAttribute('aria-label', label); b.title = label;
  $('sizeIcon').setAttribute('d', big ? 'M3 8h5V3M17 12h-5v5M8 8 3 3M12 12l5 5' : 'M12 3h5v5M8 17H3v-5M17 3l-6 6M3 17l6-6');
}

// ---- everything at once -------------------------------------------------------------------------------------------------------------------------------------
function changedPart() {
  renderNotes(); renderHead(); loadSheet(); makeRoll(); drawBrook(); loadWave();
}
function layout() {
  const short = innerWidth >= 900 && innerHeight < 780;
  $('stage').classList.toggle('short', short);
  document.documentElement.style.setProperty('--top-h', document.querySelector('.top').offsetHeight + 'px');
  document.documentElement.style.setProperty('--foot-h', $('foot').offsetHeight + 'px');
  placeBrook();
}
// the stream fills the column under the notes; where that leaves it too little room, a smaller one goes into the bottom bar, left of the transport
// (not on a wide window with the video larger, where it lies beside the notes, nor in one column)
let brookInFoot = false;
function placeBrook() {
  const st = $('stage'), side = st.classList.contains('big') && matchMedia('(min-width: 1700px)').matches;
  let foot = false;
  if (innerWidth >= 900 && !side) {
    const room = st.getBoundingClientRect().bottom - $('notes').getBoundingClientRect().bottom - 26;   // the column's paddings
    foot = room < (brookInFoot ? 92 : 80);
  }
  if (foot === brookInFoot) return;
  brookInFoot = foot;
  const b = document.querySelector('section.brook');
  document.body.classList.toggle('footbrook', foot);
  if (foot) $('foot').prepend(b); else st.insertBefore(b, st.querySelector('.board'));
  document.documentElement.style.setProperty('--foot-h', $('foot').offsetHeight + 'px');
  drawBrook();
}

// one handler for every control, by its data-act
function act(el, e) {
  const [what, a, b] = el.dataset.act.split(':');
  const k = a;
  switch (what) {
    case 'pick': if (b) { const p = JSON.parse(JSON.stringify(picked())); p[a] = p[a] || {}; p[a][b] = el.checked; S.pick = p; renderDl(); } else { S.part = k; S.open = null; changedPart(); } break;
    case 'pickall': { const p = JSON.parse(JSON.stringify(picked())); for (const id of IDS) { p[id] = p[id] || {}; p[id][a] = el.checked; } S.pick = p; renderDl(); break; }
    case 'fmt': S.fmt = a; renderDl(); break;
    case 'fetch': fetchFiles(); break;
    case 'solo': if (PARTS[k]) flip('solo', k); else { S.solo[k] = !S.solo[k]; levels(); renderNotes(); } break;
    case 'mute': if (PARTS[k]) flip('mute', k); else { S.mute[k] = !S.mute[k]; levels(); renderNotes(); } break;
    case 'open': S.open = S.open === k ? null : k; S.seen[k] = true; S.dl = false; S.song = false; renderNotes(); renderDl(); renderSong(); break;
    case 'all': S.all[k] = el.checked; renderNotes(); if (S.part === k) { renderHead(); loadSheet(); } break;
    case 'names': S.names[k] = el.checked; renderNotes(); if (S.part === k) { renderHead(); loadSheet(); } break;
    case 'ver': S.ver[S.part] = el.value; renderHead(); loadSheet(); makeRoll(); drawBrook(); loadWave(); break;
    case 'gver': S.gver = +a; renderHead(); loadSheet(); break;
    case 'notation': S.notation = a; renderHead(); rerender(); break;
    case 'zoom': S.zoom = Math.max(0, Math.min(5, S.zoom + +a)); renderHead(); rerender(); break;
    case 'bars': S.perLine = Math.max(1, Math.min(6, perLine() + +a)); renderHead(); rerender(); break;
    case 'tune': S.tune = el.checked; Engine.shift(S.tune ? -info.cents / 100 : 0); break;
    case 'vsize': S.video = S.video === 'big' ? 'small' : 'big'; renderArt(); layout(); setTimeout(() => { rerender(); drawBrook(); }, 50); break;
    case 'vhide': S.video = 'hidden'; renderArt(); break;
    case 'vplay': if (P.on) pause(); else play(); break;
    case 'vshow': S.video = 'small'; renderArt(); break;
    case 'make': makeMore(a); break;
    case 'spareinfo': S.spareInfo = !S.spareInfo; renderNotes(); break;
    case 'dllyrics': S.dlLyrics = el.checked; renderDl(); break;
    case 'lyr': if (a === 'open' && S.open) { S.open = null; renderNotes(); } L.act(a, b, el); break;
    case 'use': useModel(a); break;
  }
}

// opens a finished song: called by the book (book.js) when its song is ready
window.openSong = async id => {
  SID = id;
  [info, notes, timing] = await Promise.all([fetch(API() + 'song').then(r => r.json()), fetch(API() + 'notes').then(r => r.json()), fetch(API() + 'score/timing.json').then(r => r.ok ? r.json() : [])]);
  window.info = info;
  QT = info.points.map(p => p[0]); QQ = info.points.map(p => p[1]);
  document.title = info.title + ' · Notebrook';
  $('title').textContent = info.title; $('artist').textContent = info.artist || '';
  for (const t of info.tracks) { S.vol[t.id] = 100; S.mute[t.id] = false; S.solo[t.id] = false; }
  S.part = part('bass').empty ? IDS.find(k => !part(k).empty) || 'bass' : 'bass';
  const resume = JSON.parse(sessionStorage.getItem('nb.resume') || 'null');
  sessionStorage.removeItem('nb.resume');
  if (resume && resume.id === id && info.parts[resume.part]) S.part = resume.part;
  await Engine.open(info, { end: () => { playing(false); syncSheet(); tell(); }, fail }, API());
  window.C = Engine.C; window.master = Engine.master; window.gains = Engine.gains;
  levels();
  if (Math.abs(info.cents) >= 5) Engine.shift(-info.cents / 100);

  // alphaTab follows the sound as an outside clock; clicking a note moves the song there
  const set = new alphaTab.Settings();
  set.core.fontDirectory = '/alphatab/font/'; set.core.useWorkers = false; set.core.enableLazyLoading = false;   // the whole sheet drawn at once, before the book opens (lazy drawing stalled the opening)
  set.display.layoutMode = alphaTab.LayoutMode.Page; set.display.barsPerRow = 4; set.display.scale = ZOOMS[S.zoom];
  set.display.resources.secondaryGlyphColor = set.display.resources.mainGlyphColor;
  set.player.playerMode = alphaTab.PlayerMode.EnabledExternalMedia; set.player.enableCursor = true;
  set.player.enableUserInteraction = false;    // clicks on the sheet are the app's own (to the clicked bar's start): alphaTab's would first move its cursor to the clicked note
  set.player.scrollMode = alphaTab.ScrollMode.Off;
  set.player.enablePlaybackRangeSelection = false;   // alphaTab's own left-drag selection: not used (repeat is ours), and it crashed drawing its highlight
  // the page shows the part's name, the song's key and tempo are in the top bar: alphaTab's own headings and tempo marks would only repeat them
  for (const e of ['ScoreTitle', 'ScoreSubTitle', 'ScoreArtist', 'ScoreAlbum', 'ScoreWords', 'ScoreMusic', 'ScoreWordsAndMusic', 'ScoreCopyright', 'TrackNames', 'EffectTempo', 'GuitarTuning'])
    set.notation.elements.set(alphaTab.NotationElement[e], false);
  api = new alphaTab.AlphaTabApi($('at'), set);
  window.api = api;
  api.error.on(fail);
  api.midiLoaded.on(() => {
    // the sound is the clock: alphaTab may only move it when a note on the sheet was clicked (it also asks to move and stop when a new sheet loads)
    api.player.output.handler = {
      get backingTrackDuration() { return info.seconds * 1000; }, get playbackRate() { return P.rate; }, set playbackRate(v) {},
      get masterVolume() { return 1; }, set masterVolume(v) {},
      seekTo(ms) {},           // a click on the sheet goes to the start of its bar (the sheet's pointerdown below), not to alphaTab's note
      play() {}, pause() {},
    };
    tell();
    sheetGoing = false; syncSheet();
    window.sheetReady = true;
  });
  api.postRenderFinished.on(() => {
    if (wordsRounds < 4) {
      wordsRounds++;
      if (Words.fit(score, api.renderer.boundsLookup, api.settings)) {
        api.settings.display.systemsLayoutMode = alphaTab.SystemsLayoutMode.UseModelLayout;
        setTimeout(() => { api.updateSettings(); api.render(); });
        return;
      }
    }
    $('at').style.visibility = '';
    barBox = new Map(); for (const s of api.renderer.boundsLookup.staffSystems) for (const b of s.bars) barBox.set(b.index, b); drawMarks(); shownSystem = -1; turn(true); window.drawn = (window.drawn || 0) + 1; });

  // events
  // a part is picked by a click anywhere on its sticky note but its controls (and its unfolded details)
  const pickAt = target => {
    const n = target && target.closest('.note[data-pick]');
    if (!n || target.closest('input, label, select, .drop, button:not(.nname)')) return false;
    if (S.part !== n.dataset.pick || S.open) { S.part = n.dataset.pick; S.open = null; changedPart(); }
    return true;
  };
  document.addEventListener('click', e => { const el = e.target.closest('[data-act]'); if (el && el.tagName !== 'INPUT' && el.tagName !== 'SELECT') act(el, e); else if (!el) pickAt(e.target); });
  document.addEventListener('change', e => { const el = e.target.closest('[data-act]'); if (!el) return; if (el.classList.contains('vol')) renderNotes(); else act(el, e); });
  document.addEventListener('input', e => {
    const el = e.target;
    if (!el.classList.contains('vol')) return;
    const [, k] = el.dataset.act.split(':');
    el.style.setProperty('--v', el.value + '%');
    if (PARTS[k]) setVol(k, +el.value); else { S.vol[k] = +el.value; S.mute[k] = false; levels(); }
  });
  // a click outside unfolded details closes them, and when it lands on another sticky note it picks that part at once
  $('veil').onclick = e => { $('veil').hidden = true; const under = document.elementFromPoint(e.clientX, e.clientY); S.open = null; if (!pickAt(under)) renderNotes(); };
  $('chip').onclick = () => { S.song = !S.song; S.dl = false; S.open = null; renderSong(); renderDl(); renderNotes(); };
  $('dlBtn').onclick = () => { S.dl = !S.dl; S.song = false; S.open = null; renderDl(); renderSong(); renderNotes(); };
  document.addEventListener('mousedown', e => {
    if (S.song && !e.target.closest('#songMenu, #chip')) { S.song = false; renderSong(); }
    if (S.dl && !e.target.closest('#dlMenu, #dlBtn')) { S.dl = false; renderDl(); }
  });
  $('play').onclick = () => P.on ? pause() : play();
  $('back').onclick = () => { const t = P.heard(), i = barAt(t); seek(barStart(t - barStart(i) < 0.4 * (P.on ? P.rate : 1) ? i - 1 : i)); };
  // the waveform goes to the bar start nearest the click (or the song's start); the video's own bar goes exactly where it is dragged
  let snapped = null;
  $('seek').oninput = e => {
    const t = nearestBar(e.target.value / 1000 * info.seconds);
    if (t === snapped) return;
    snapped = t; if (outside(t)) setLoop(null); seek(t);
  };
  $('seek').onchange = e => { snapped = null; e.target.blur(); };
  document.addEventListener('input', e => { if (e.target.id !== 'vscrub') return; const t = e.target.value / 1000 * info.seconds; if (outside(t)) setLoop(null); seek(t); });
  document.addEventListener('change', e => { if (e.target.id === 'vscrub') e.target.blur(); });
  $('speed').oninput = e => { S.speed = +e.target.value; speedShown(); };
  $('speed').onchange = e => { S.speed = +e.target.value; speedShown(); Engine.speed(S.speed / 100); };
  $('moreBtn').onclick = () => { S.more = !S.more; $('foot').classList.toggle('more', S.more); $('moreBtn').setAttribute('aria-expanded', S.more); speedShown(); layout(); };
  $('count').onclick = () => { S.count = !S.count; $('count').setAttribute('aria-pressed', S.count); };
  $('click').onclick = () => { S.click = !S.click; $('click').setAttribute('aria-pressed', S.click); Engine.clicks(S.click); };
  $('stopLoop').onclick = () => setLoop(null);
  // repeat: hold the right mouse button and drag over bars
  let drag = null;
  $('sheet').addEventListener('contextmenu', e => e.preventDefault());
  // a click on a bar of the sheet goes to that bar's start (a click outside a repeat ends it)
  $('sheet').addEventListener('pointerdown', e => {
    if (e.button !== 0 || e.clientX - $('sheet').getBoundingClientRect().left > $('sheet').clientWidth) return;   // not on the scroll bar
    const b = barUnder(e);
    if (b === null) return;
    if (S.loop && (b < S.loop[0] || b > S.loop[1])) setLoop(null);
    seek(barStart(b), true);
  });
  $('sheet').addEventListener('pointerenter', e => { overSheet = e.pointerType === 'mouse'; drawMarks(); });
  $('sheet').addEventListener('pointerleave', () => { overSheet = false; drawMarks(); });
  $('sheet').addEventListener('mousedown', e => { if (e.button !== 2) return; const b = barUnder(e); if (b === null) return; e.preventDefault(); drag = b; setLoop(b, b); });
  $('sheet').addEventListener('mousemove', e => { if (drag === null) return; const b = barUnder(e); if (b !== null && (!S.loop || S.loop[0] !== Math.min(drag, b) || S.loop[1] !== Math.max(drag, b))) setLoop(drag, b); });
  addEventListener('mouseup', () => { if (drag !== null && S.loop && P.on && (P.heard() < barStart(S.loop[0]) || P.heard() >= barEnd(S.loop[1]))) seek(barStart(S.loop[0])); drag = null; });
  // keys: space only plays and pauses, whatever has the focus (it never presses the button or switch clicked last); left and right move a bar,
  // Shift+arrows widen or narrow a repeat, Escape stops repeating or closes
  const typing = el => el && (el.tagName === 'TEXTAREA' || el.isContentEditable || (el.tagName === 'INPUT' && !['range', 'checkbox', 'radio', 'button'].includes(el.type)));
  addEventListener('keydown', e => {
    if (e.code !== 'Space' || typing(e.target)) return;
    e.preventDefault(); e.stopPropagation();
    if (!e.repeat && !$('play').disabled) P.on ? pause() : play();
  }, true);
  addEventListener('keyup', e => { if (e.code === 'Space' && !typing(e.target)) { e.preventDefault(); e.stopPropagation(); } }, true);
  addEventListener('keydown', e => {
    if (['SELECT', 'INPUT', 'TEXTAREA'].includes(e.target.tagName) && e.code !== 'Escape') { if (e.target.type !== 'checkbox') return; }
    const i = barAt(P.heard());
    if (e.code === 'Escape') { if (S.open || S.dl || S.song) { S.open = null; S.dl = false; S.song = false; renderNotes(); renderDl(); renderSong(); } else if (S.loop) setLoop(null); }
    else if (e.shiftKey && S.loop && (e.code === 'ArrowRight' || e.code === 'ArrowLeft')) { e.preventDefault(); setLoop(S.loop[0], Math.max(S.loop[0], Math.min(info.bars.length - 1, S.loop[1] + (e.code === 'ArrowRight' ? 1 : -1)))); }
    else if ((e.code === 'ArrowRight' || e.code === 'ArrowLeft') && e.target.tagName !== 'BUTTON') { e.preventDefault(); seek(barStart(i + (e.code === 'ArrowRight' ? 1 : -1))); }
  });
  let width = innerWidth;
  addEventListener('resize', () => { layout(); drawBrook(); if (Math.abs(innerWidth - width) > 40) { width = innerWidth; renderNotes(); renderArt(); renderHead(); rerender(); } });

  S.ext = await fetch(API() + 'state').then(r => r.json()).catch(() => null);
  L = Lyrics({ $, esc, S, P, API, info, part, barAt, barStart, seek, renderNotes, pollState, sheetChanged: () => { loadedSheet = null; loadSheet(); } });
  await L.start();
  window.lyricsUI = L;
  renderArt(); renderNotes(); renderHead(); renderChip(); speedShown(); layout();
  new ResizeObserver(() => placeBrook()).observe($('art'));      // the video's size is known only once it has loaded
  changedPart();
  $('play').disabled = false;
  if (resume && resume.id === id) seek(resume.t);
  pollState();
  // the screen follows the sound
  let ticks = 0;
  setInterval(() => { syncSheet(); tell(); footer(); turn(); Engine.follow($('video')); L.tick(P.heard()); }, 40);
  const frame = () => { if (P.on || ++ticks % 15 === 0) drawBrook(); restCursor(); requestAnimationFrame(frame); };
  requestAnimationFrame(frame);
  window.ready = true;
};
window.fail = fail;
}
