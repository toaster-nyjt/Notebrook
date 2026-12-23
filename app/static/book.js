// The closed notebook, while a song is made (design: the "Opening" board). It asks how to take the song apart, shows the run's progress from the server, lets each part's
// sticky note slide out of the book as that part is ready, and opens when the song is done: the cover swings over its spine and its inside lands on the page.
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const NOTES = [['vocals', 'Vocals', '#ff9f8c'], ['drums', 'Drums', '#bba9f2'], ['bass', 'Bass', '#ffd45e'], ['guitar', 'Guitar', '#82caf5'], ['piano', 'Piano', '#93dfb9'], ['other', 'Others', '#ffb774']];
const calm = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const wait = ms => new Promise(r => setTimeout(r, ms));
const Q = new URLSearchParams(location.search);
let sid = decodeURIComponent(location.pathname.split('/')[2] || ''), pick = 'river', timer = null;
// from a book in the library: the cover starts where that book was and zooms to its place, then unfolds
const fromShelf = document.body.classList.contains('shelf');       // set before the first paint, by the script at the end of index.html
sessionStorage.removeItem('nb.open');

function closed(on) { document.body.classList.toggle('book', on); $('cover').hidden = !on; }
function title(t, by) { $('bTitle').textContent = t; $('bTitle').className = titleClass(t); $('bArtist').textContent = by || ''; $('bArtist').hidden = !by; document.title = t + ' · Notebrook'; }
function notes(ready) {
  $('notes').innerHTML = NOTES.map(([k, n, c]) => `<div class="note${ready.includes(k) ? ' ready' : ''}" style="--c:${c}"><div class="nrow"><span class="nname"><b>${n}</b></span></div></div>`).join('');
}
function body(html) { $('bBody').innerHTML = html; }

function choose(t) {
  title(t);
  const card = (m, n, tag, text) => `<button class="choice" role="radio" aria-checked="${pick === m}" data-m="${m}"><span class="radio"></span><span><b>${n} <span>${tag}</span></b><small>${text}</small></span></button>`;
  body(`<div class="bq">How should it be taken apart?</div><div class="bqs">You can make the other one later.</div>
    <div class="choices" role="radiogroup" aria-label="Stem separation model">${card('river', 'River', 'recommended', 'Keeps whole instruments in the right part. A little sound can leak between parts.')}${card('canal', 'Canal', '', 'Separates each instrument more cleanly, but now and then puts one in the wrong part.')}</div>
    <div class="startbox"><button class="start" id="start">Start</button><p class="small">This could take a few minutes.</p></div>`);
  $('bBody').querySelectorAll('.choice').forEach(b => b.onclick = () => { pick = b.dataset.m; choose(t); });
  $('start').onclick = async () => {
    $('start').disabled = true;
    const r = await fetch(`/api/make?file=${encodeURIComponent(Q.get('file'))}&model=${pick}`, { method: 'POST' });
    if (r.status === 409) { const d = (await r.json()).detail || {}; body(`<div class="bstep">One song at a time: “${esc(d.busy || 'another song')}” is being made. Wait until it is finished, then start this one.</div><button class="start" id="start2">Start</button><a class="blib" href="/">Back to the library</a>`); $('start2').onclick = () => choose(t); return; }
    if (!r.ok) { window.fail('the song could not be added'); return; }
    sid = (await r.json()).id;
    history.replaceState(null, '', '/song/' + encodeURIComponent(sid));
    watch();
  };
}

function progress(s) {
  title(s.title, s.artist);
  const ready = s.parts || [];
  notes(ready);
  if (s.state === 'failed' || s.state === 'stopped') {
    body(`<div class="bstep" role="status">${s.state === 'failed' ? `Something went wrong while ${esc((s.failed || 'making it').toLowerCase())}.` : 'It stopped before it was finished.'}</div>
      <div class="bparts">${ready.length ? `${ready.length} of 6 parts were ready.` : ''}</div><button class="start" id="again">Try again</button><a class="blib" href="/">Back to the library</a>`);
    $('again').onclick = async () => {
      $('again').disabled = true;
      const r = await fetch('/api/retry/' + encodeURIComponent(sid), { method: 'POST' });
      if (!r.ok) { const d = (await r.json().catch(() => ({}))).detail; body(`<div class="bstep">${d && d.busy ? `One song at a time: “${esc(d.busy)}” is being made. Try again when it is finished.` : `It can’t be tried again: ${esc(d || 'unknown problem')}.`}</div><a class="blib" href="/">Back to the library</a>`); return; }
      sid = (await r.json()).id;
      history.replaceState(null, '', '/song/' + encodeURIComponent(sid));
      watch();
    };
  } else {
    body(`<div class="bstep" role="status"><span>${esc(s.step || 'Taking the song apart')}</span><span class="pct">${s.percent}%</span></div><div class="bar" role="progressbar" aria-label="Progress" aria-valuenow="${s.percent}"><div style="width:${s.percent}%"></div></div>
      <div class="bparts">${ready.length ? `${ready.length} of 6 parts ready` : 'The parts will slide out here as they are ready'}</div>`);
  }
}

async function watch() {
  clearTimeout(timer);
  let s;
  try { s = await (await fetch(`/api/s/${encodeURIComponent(sid)}/state`)).json(); } catch (e) { timer = setTimeout(watch, 2000); return; }
  if (s.folder && s.folder !== sid) { sid = s.folder; history.replaceState(null, '', '/song/' + encodeURIComponent(sid)); }
  if (s.state === 'done') { body(`<div class="bstep" role="status">Ready</div><div class="bar"><div style="width:100%"></div></div><div class="bparts">6 of 6 parts ready</div>`); notes(NOTES.map(n => n[0])); await open(s.folder || sid); return; }
  progress(s);
  if (s.state === 'running') timer = setTimeout(watch, 1000);
}

// the song is ready: load it under the cover, then open the book
// resolves once four frames in a row come within 25 ms of each other, or after 800 ms
const settled = () => new Promise(done => {
  const t0 = performance.now(); let last = t0, calm = 0;
  const f = now => { calm = now - last < 25 ? calm + 1 : 0; last = now; if (calm >= 4 || now - t0 > 800) done(); else requestAnimationFrame(f); };
  requestAnimationFrame(f);
});
async function open(id, zoom) {
  window.drawn = 0;
  await Promise.all([window.openSong(id), zoom]);                 // from the library the song loads while the book zooms in
  if (calm() || innerWidth < 900) { document.body.classList.remove('shelf'); closed(false); return; }
  for (let i = 0; i < 40 && !window.drawn && document.getElementById('atwrap').offsetParent; i++) await wait(50);    // the sheet drawn under the cover first (an empty part has none)
  await settled();                                                  // and painted: the first paint of a whole sheet takes a while, better before the cover moves than during it
  const quick = document.body.classList.contains('shelf'), swing = quick ? 900 : 1800, land = quick ? 300 : 560;
  document.documentElement.style.setProperty('--swing', swing + 'ms'); document.documentElement.style.setProperty('--land', land + 'ms');
  if (!quick) await wait(250);
  document.body.classList.add('opening');                          // the cover swings over its spine; the screen around it fades in
  await wait(swing);
  document.body.classList.add('landing');
  await wait(land);
  document.body.classList.remove('opening', 'landing', 'shelf', 'placed');
  closed(false);
}

// coming from the library: the book, placed where the clicked one was, zooms to its place; then the page under it is shown (still covered)
let zoom = null;
if (fromShelf) {
  title(sessionStorage.getItem('nb.title') || '', sessionStorage.getItem('nb.artist') || ''); body('');
  const c = $('cover');
  const ghost = c.querySelector('.shelfcopy');
  zoom = !c.style.transform ? Promise.resolve() : new Promise(done => requestAnimationFrame(() => requestAnimationFrame(() => {
    c.style.transition = 'transform 450ms cubic-bezier(.25,.8,.25,1)'; c.style.transform = 'none';
    if (ghost) ghost.style.opacity = '0';                            // the library's book fades into the cover as it grows
    setTimeout(() => { c.style.transition = ''; c.style.transform = ''; c.style.transformOrigin = ''; if (ghost) ghost.remove(); done(); }, 470);
  })));
  zoom = zoom.then(() => document.body.classList.add('placed'));
}

(async () => {
  if (sid === 'new') { closed(true); notes([]); choose(Q.get('title') || Q.get('file') || 'New song'); return; }
  const r = await fetch(`/api/s/${encodeURIComponent(sid)}/state`);
  if (!r.ok) { location.href = '/'; return; }
  const s = await r.json();
  if (s.state === 'done' && fromShelf) { await open(s.folder || sid, zoom); return; }   // from the library: zoom, then unfold onto the sheet
  if (fromShelf) { await zoom; document.body.classList.remove('shelf', 'placed'); }
  if (s.state === 'done') { closed(false); await window.openSong(s.folder || sid); return; }    // a reload: at once
  closed(true);
  watch();
})().catch(e => window.fail(e));
}
