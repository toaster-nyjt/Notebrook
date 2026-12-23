// The library: every song Notebrook has made or is making, newest first, and adding a new one (drop it anywhere, or pick it).
{
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const FILM = '<svg width="14" height="12" viewBox="0 0 20 18" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M2 3h11v12H2zM13 8l5-3v8l-5-3"/></svg>';
const BIN = '<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 5h12M7 5V3h4v2M5 5l1 10h6l1-10M8 8v5M10 8v5"/></svg>';
const TYPES = ['.mp3', '.wav', '.flac', '.m4a', '.aac', '.ogg', '.opus', '.wma', '.aif', '.aiff', '.mp4', '.m4v', '.webm', '.mov', '.mkv', '.avi'];
// a message at the top for 6 s; good: green, fading out at the end (a link that didn't come through: nothing is wrong, it only needs another try)
const say = (m, good) => {
  const el = $('msg'); el.textContent = m; el.classList.toggle('good', !!good); el.classList.remove('fade');
  if (m && good) setTimeout(() => { if (el.textContent === m) el.classList.add('fade'); }, 5400);
  if (m) setTimeout(() => { if (el.textContent === m) { el.textContent = ''; el.classList.remove('good', 'fade'); } }, 6000);
};
let uploading = null, timer = null, busy = null, last = [];
const warm = {};

function line(s) {
  if (s.state === 'done') return `<div class="s">${s.model === 'canal' ? 'Canal' : 'River'} · ${esc(s.made || '')}${s.making ? ` · ${{ canal: 'making Canal', river: 'making River', spare: 'making the spare', lyrics: 'timing the lyrics' }[s.making] || 'making more'}` : ''}</div>`;
  if (s.state === 'running') return `<div class="bar"><div style="width:${s.percent}%"></div></div><div class="s">${esc(s.step || '')} · ${s.percent}%</div>`;
  return `<div class="s warn">${s.state === 'failed' ? 'Something went wrong' : 'Stopped before it was finished'}</div><button class="again" data-retry="${esc(s.id)}">Try again</button>`;
}
function draw(list) {
  last = list;
  $('intro').hidden = list.length > 0;
  busy = (list.find(s => s.state === 'running') || {}).title || null;
  const typed = $('books').querySelector('.linkform input'), keep = typed && { v: typed.value, focus: document.activeElement === typed };   // what is being typed survives the redraw
  const add = uploading
    ? `<div class="libbook add"><div class="plus">${Math.round(uploading.p * 100)}%</div><b>Copying ${esc(uploading.name)}</b></div>`
    : fetching ? `<div class="libbook add"><div class="plus">${fetching.percent}%</div><b>Getting ${esc(fetching.title || 'the video')}</b><span>${esc(fetching.host)}</span></div>`
    : busy ? `<div class="libbook add wait"><b>Currently downloading</b></div>`
    : `<div class="libbook add"><label class="pickzone" tabindex="0"><input type="file" hidden accept="${TYPES.join(',')}"><div class="plus"><svg width="22" height="22" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M9 3v12M3 9h12"/></svg></div><b>Add a song</b><span>Drop a sound file or a video here, or click to pick one</span></label><form class="linkform" autocomplete="off"><input type="url" placeholder="Or YT link" aria-label="Or a YouTube link"><button>Get</button></form></div>`;
  $('books').innerHTML = `<div class="item">${add}</div>` + list.map(s => `<div class="item"><a class="libbook" href="/song/${encodeURIComponent(s.id)}" data-id="${esc(s.id)}" data-title="${esc(s.title)}" data-artist="${esc(s.artist || '')}" data-done="${s.state === 'done'}" aria-label="${esc(s.title)}">
      <div class="spine" aria-hidden="true"></div><div class="ribbon" aria-hidden="true"></div>
      <div class="lbl"><div class="t">${esc(s.title)}</div>${s.artist ? `<div class="a">${esc(s.artist)}</div>` : ''}${line(s)}</div>${s.video ? `<span class="film">${FILM} video</span>` : ''}</a>
      ${s.state === 'running' || s.making ? '' : `<button class="del" data-del="${esc(s.id)}" data-title="${esc(s.title)}" aria-label="Delete ${esc(s.title)}" title="Delete">${BIN}</button>`}</div>`).join('');
  $('books').querySelectorAll('[data-del]').forEach(b => b.onclick = () => ask(b.dataset.del, b.dataset.title));
  $('books').querySelectorAll('a.libbook').forEach(a => {
    a.onpointerenter = a.onfocus = () => { if (a.dataset.done === 'true' && !warm[a.dataset.id]) warm[a.dataset.id] = fetch('/api/s/' + encodeURIComponent(a.dataset.id) + '/song'); };   // the server opens the song while the mouse is on it
    a.onclick = e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.button) return;
      e.preventDefault();
      a.onpointerenter();
      a.style.transition = 'none'; a.style.transform = 'none';                 // where the book rests (without the hover's lift)
      const r = a.getBoundingClientRect();
      a.style.transition = a.style.transform = '';
      sessionStorage.setItem('nb.open', a.dataset.id); sessionStorage.setItem('nb.title', a.dataset.title); sessionStorage.setItem('nb.artist', a.dataset.artist || '');
      sessionStorage.setItem('nb.rect', JSON.stringify({ x: r.left, y: r.top, w: r.width, h: r.height }));
      sessionStorage.setItem('nb.card', a.innerHTML);                           // the song's page draws this book over its cover, and lets it fade as it zooms
      a.closest('.item').classList.add('go'); document.body.classList.add('leaving');     // everything but this book fades, then the song's page takes over from it
      setTimeout(() => { location.href = a.href; }, 200);
    };
  });
  const inp = $('books').querySelector('.libbook.add input[type=file]');
  if (inp) inp.onchange = e => e.target.files[0] && add_(e.target.files[0]);
  const form = $('books').querySelector('.linkform');
  if (form) {
    const box = form.querySelector('input');
    if (keep) { box.value = keep.v; if (keep.focus) box.focus(); }
    form.onsubmit = e => { e.preventDefault(); if (box.value.trim()) ownVideo(box.value.trim()); };
  }
  $('books').querySelectorAll('[data-retry]').forEach(b => b.onclick = async e => {
    e.preventDefault(); e.stopPropagation();
    const r = await fetch('/api/retry/' + encodeURIComponent(b.dataset.retry), { method: 'POST' });
    if (!r.ok) { say('It can’t be tried again: ' + ((await r.json().catch(() => ({}))).detail || 'unknown problem')); return; }
    location.href = '/song/' + encodeURIComponent((await r.json()).id);
  });
}
addEventListener('pageshow', e => { if (e.persisted) document.body.classList.remove('leaving'); });
// deleting: asked first, in plain words
function ask(id, title) {
  $('askTitle').textContent = `Delete “${title}”?`;
  $('askNo').onclick = () => $('ask').close();
  $('askYes').onclick = async () => {
    $('ask').close();
    const r = await fetch('/api/s/' + encodeURIComponent(id), { method: 'DELETE' });
    const d = await r.json().catch(() => ({}));
    if (r.status === 409) say('It is being made right now; delete it once it is finished.');
    else if (!r.ok) say('It could not be deleted.');
    else if ((d.left || []).length) say('Some of its files are open in another program (a DAW?), so they stayed. Close that program and delete it again.');
    refresh();
  };
  $('ask').showModal();
  $('askNo').focus();
}
async function refresh() {
  clearTimeout(timer);
  try {
    const list = await (await fetch('/api/songs')).json();
    draw(list);
    window.ready = true;
    timer = setTimeout(refresh, list.some(s => s.state === 'running') ? 1500 : 6000);
  } catch (e) { timer = setTimeout(refresh, 3000); }
}

// adding from a link: first the person confirms they own the song (no transcriptions of songs owned by others), then yt-dlp fetches it
function ownVideo(url) {
  $('ownNo').onclick = () => $('own').close();
  $('ownYes').onclick = () => { $('own').close(); fetchLink(url); };
  $('own').showModal();
  $('ownNo').focus();
}
let fetching = null;
async function fetchLink(url) {
  if (busy) { say(`One song at a time: wait until “${busy}” is finished.`); return; }
  const r = await fetch('/api/fetch?url=' + encodeURIComponent(url), { method: 'POST' });
  if (!r.ok) { say((await r.json().catch(() => ({}))).detail || 'That link could not be fetched.'); return; }
  let host = ''; try { host = new URL(url).hostname.replace(/^www\./, ''); } catch (e) {}
  fetching = { id: (await r.json()).id, percent: 0, title: null, host };
  draw(last);
  for (;;) {
    await new Promise(res => setTimeout(res, 700));
    const j = await (await fetch('/api/fetch/' + fetching.id)).json();
    if (j.state === 'done') { location.href = `/song/new?file=${encodeURIComponent(j.file)}&title=${encodeURIComponent(j.title)}`; return; }
    if (j.state === 'failed') { fetching = null; draw(last); say('That didn’t come through. This happens sometimes: try again, it usually works within a few tries.', true); return; }
    Object.assign(fetching, { percent: j.percent, title: j.title }); draw(last);
  }
}
// adding: the file is copied to the server, then the closed book asks how to take it apart
function add_(file) {
  const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
  if (!TYPES.includes(ext)) { say('Notebrook takes sound files (mp3, wav, flac …) and videos (mp4, webm, mov …).'); return; }
  if (busy) { say(`One song at a time: wait until “${busy}” is finished.`); return; }
  uploading = { name: file.name, p: 0 }; refresh();
  const x = new XMLHttpRequest();
  x.open('POST', '/api/upload?name=' + encodeURIComponent(file.name));
  x.upload.onprogress = e => { if (e.lengthComputable) { uploading.p = e.loaded / e.total; const el = $('books').querySelector('.libbook.add .plus'); if (el) el.textContent = Math.round(uploading.p * 100) + '%'; } };
  x.onload = () => {
    if (x.status !== 200) { uploading = null; refresh(); say(JSON.parse(x.responseText || '{}').detail || 'The file could not be copied.'); return; }
    const r = JSON.parse(x.responseText);
    location.href = `/song/new?file=${encodeURIComponent(r.file)}&title=${encodeURIComponent(r.title)}`;
  };
  x.onerror = () => { uploading = null; refresh(); say('The file could not be copied.'); };
  x.send(file);
}
let depth = 0;
addEventListener('dragenter', e => { const t = [...e.dataTransfer.types]; if (t.includes('Files') || t.includes('text/uri-list')) { depth++; $('drop').hidden = false; } });
addEventListener('dragleave', () => { if (--depth <= 0) { depth = 0; $('drop').hidden = true; } });
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => {
  e.preventDefault(); depth = 0; $('drop').hidden = true;
  const f = e.dataTransfer.files[0], link = (e.dataTransfer.getData('text/uri-list') || e.dataTransfer.getData('text/plain') || '').trim().split(/\s+/)[0];
  if (f) add_(f); else if (/^https?:\/\//.test(link)) ownVideo(link);                       // a link dragged from the browser
});
window.addFile = add_;
// the menu: the version, and the lyrics add-on (not installed: Add lyrics, set up at the next start)
let about = null;
function drawMenu() {
  const a = about || {}, lyr = {
    missing: '<p>Lyrics add-on: finds a song’s lyrics online or transcribes them from the vocals, and shows them in time with the music. About 11.6 GB.</p><button id="addLyrics">Add lyrics</button>',
    next: '<p>Close Notebrook and start it again to set up lyrics.</p>',
    driver: `<p>Lyrics need a newer NVIDIA graphics driver: version ${a.lyrics_driver} or later.</p>` }[a.lyrics_addon] || '';
  $('menu').innerHTML = `<div class="ver">Version ${esc(a.version || '')}</div>${lyr}`;
  const add = $('addLyrics');
  if (add) add.onclick = async () => { add.disabled = true; about = { ...about, ...(await (await fetch('/api/addon/lyrics', { method: 'POST' })).json()) }; drawMenu(); };
}
function menu(open) {
  $('menu').hidden = !open; $('menuBtn').setAttribute('aria-expanded', open);
  if (open) drawMenu();
}
$('menuBtn').onclick = async e => {
  e.stopPropagation();
  if (!$('menu').hidden) return menu(false);
  about = await (await fetch('/api/about')).json(); menu(true);
};
document.addEventListener('click', e => { if (!$('menu').hidden && !e.target.closest('.libmenu')) menu(false); });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('menu').hidden) { menu(false); $('menuBtn').focus(); } });
refresh();
}
