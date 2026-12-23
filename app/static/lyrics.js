// Lyrics on the practice screen (design: the canvas, "Lyrics on the practice screen" and "Lyrics: finding them"):
// - until a song has lyrics, a band over the sheet offers to add them; its × hides it for good (every song; tools/settings.json);
// - the Lyrics switch in the bottom bar comes in, on, once lyrics are being timed; it shows or hides the timing bar, and later the lyrics, in the view picked in the
//   Vocals details: the top bar (the line being sung, each word marked as it is sung) or in the score (the sheet with the words under its bars, made by the server);
// - the finder: a card over the screen that walks through finding them (app/lyrics.py), or pasting or transcribing them.
// Without the lyrics add-on (not chosen at setup, or left out for an old graphics driver) nothing here offers to make lyrics (the library's menu adds it). Lyrics a song
// already has still show.
window.Lyrics = c => {
  const { $, esc } = c;
  const FLAG = col => `<svg width="14" height="16" viewBox="0 0 11 12" aria-hidden="true" style="flex:none;margin-top:3px"><path d="M1 0h1.6v12H1zM3.4 1H11L8.8 4 11 7H3.4z" fill="${col}"/></svg>`;
  const X = '<svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M4 4l10 10M14 4 4 14"/></svg>';
  let set = { lyrics_band_hidden: false, lyrics_view: 'top', lyrics_on: true }, doc = null, shown = '', F = null, poll = null, scoreWas = false;

  const st = () => (c.S.ext || {}).lyrics || 'none';
  const ready = () => (set.lyrics_addon || 'ready') === 'ready';
  const vocals = () => !c.part('vocals').empty;
  const save = o => { set = { ...set, ...o }; fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(o) }).catch(() => {}); };
  const old = () => !!doc && (st() !== 'making' || !!(c.S.ext || {}).lyrics_old);      // lyrics on screen: also the earlier ones while new ones are timed
  const inScore = () => vocals() && old() && st() !== 'none' && set.lyrics_on && set.lyrics_view === 'score';

  // ---- the band over the sheet, and the switch ------------------------------------------------------------------------------------------------------------------
  function band() {
    const b = $('lband'), s = st(), tog = $('lyrTog');
    tog.hidden = !vocals() || s === 'none';
    tog.setAttribute('aria-pressed', set.lyrics_on);
    let h = '';
    if (!vocals()) h = '';
    else if (s === 'none' && !set.lyrics_band_hidden && ready())
      h = msg('No lyrics yet', 'Find them through a song library, or transcribe them automatically.', '<button class="dark" data-act="lyr:open:choose">Add lyrics</button>', true);
    else if (s === 'making' && set.lyrics_on) {
      const p = (c.S.ext || {}).making === 'lyrics' ? (c.S.ext.making_percent || 0) : 0, pct = p >= 100 ? 0 : p;   // 100: the run before's progress, until this one writes its own
      h = old() && set.lyrics_view === 'top'
        ? `<button class="lline" id="lline" data-act="lyr:goline"></button><div class="lside" role="status"><b>Timing the lyrics</b><div class="lbar" role="progressbar" aria-label="Timing the lyrics" aria-valuenow="${pct}"><div style="width:${pct}%"></div></div></div>`
        : msg('Timing the lyrics', 'This takes about a minute.', '', false, pct);
    } else if (s === 'failed' && set.lyrics_on)
      h = msg('The lyrics couldn’t be timed', 'Something went wrong while fitting them to the singing.', '<button class="dark" data-act="lyr:retry">Try again</button><button class="light" data-act="lyr:other">Choose other lyrics</button>');
    else if (s === 'made' && set.lyrics_on && set.lyrics_view === 'top' && doc) h = '<button class="lline" id="lline" data-act="lyr:goline"></button>';
    b.innerHTML = h; b.hidden = !h; shown = '';
    if (h.includes('lline')) tick(c.P.heard(), true);
    if (inScore() !== scoreWas) { scoreWas = inScore(); c.sheetChanged(); }     // the sheet with or without the words, as they come and go
  }
  const msg = (title, text, acts, close, pct) => `<div class="lmsg"><div class="ltext"><b>${esc(title)}</b>${text ? `<span>${esc(text)}</span>` : ''}${pct !== undefined ? `<div class="lbar" role="progressbar" aria-label="Timing the lyrics" aria-valuenow="${pct}"><div style="width:${pct}%"></div></div>` : ''}</div>${acts ? `<div class="lacts">${acts}</div>` : ''}</div>${close ? `<button class="lx" data-act="lyr:hide" aria-label="Don’t show this again" title="Don’t show this again. Lyrics can still be added in the Vocals details.">${X}</button>` : ''}`;

  // the top bar: the lead line being sung, each word marked as it is sung, and the next line; between lines "Instrumental" and where the next one starts.
  // Backing vocals (words in parentheses) in italics, a shade lighter: a backing line sung while a lead line shows stands beside it; between lead lines it shows on its own
  let lineNow = null, lineGo = 0, split = null;
  const isBack = l => !!l.backing || l.words.every(x => x.backing);
  // the latest line of the list that has begun, while it is sung or until the next one if that follows within 1.5 s; else -1. A line begins at its bar's start (a
  // click on the bar goes there), but not before the line before it has ended
  function pick(L, t) {
    const begin = k => Math.min(L[k].start - 0.05, Math.max(c.barStart(c.barAt(L[k].start)), k > 0 ? L[k - 1].end + 0.3 : -1e9));
    let i = -1;
    for (let k = 0; k < L.length && begin(k) <= t; k++) i = k;
    if (i >= 0 && !(t <= L[i].end + 0.3 || (L[i + 1] && L[i + 1].start - L[i].end < 1.5))) i = -1;
    return i;
  }
  const marked = (l, t) => l.words.reduce((n, x, k) => x.start !== null && x.start <= t ? k : n, -1);
  const words = (l, w) => l.words.map((x, k) => `<span class="${[k < w ? 'sung' : k === w ? 'now' : '', l.backing || x.backing ? 'bk' : ''].join(' ').trim()}">${esc(x.text)}</span>`).join(' ');
  function tick(t, force) {
    const el = $('lline');
    if (!el || !doc) return;
    if (!split || split.doc !== doc) split = {doc, lead: doc.lines.filter(l => !isBack(l)), back: doc.lines.filter(isBack)};
    const {lead, back} = split, i = pick(lead, t);
    let cur = i >= 0 ? lead[i] : null, beside = [];
    if (cur) beside = back.filter(b => b.start - 0.05 <= t && t <= b.end + 0.3);
    else { const j = pick(back, t); cur = j >= 0 && t <= back[j].end + 0.3 ? back[j] : null; }
    const next = cur && !isBack(cur) ? lead[i + 1] : doc.lines.find(l => l.start > t && l !== cur);
    const w = cur ? marked(cur, t) : -1;
    const key = [doc.lines.indexOf(cur), w, ...beside.map(b => doc.lines.indexOf(b) + '.' + marked(b, t))].join(':');
    if (key === shown && !force) return;
    shown = key;
    const bar = l => c.info.bars[c.barAt(l.start)][1];
    lineNow = cur || next; lineGo = lineNow ? c.barStart(c.barAt(lineNow.start)) : 0;
    const side = l => words(l, marked(l, t)), first = cur && !isBack(cur) ? cur.start : Infinity;   // a backing line sung before the lead line's first word goes before it
    const now = cur ? [...beside.filter(l => l.start < first).map(side), words(cur, w), ...beside.filter(l => l.start >= first).map(side)].join(' ') : '<span class="gap">Instrumental</span>';
    const nextText = l => `<span${isBack(l) ? ' class="bk"' : ''}>${esc(l.text)}</span>`;
    const after = !next ? '' : cur && next.start - cur.end < 2 ? nextText(next) : `Next, from bar ${bar(next)}: ${nextText(next)}`;
    el.innerHTML = `<span class="lnow">${now}</span><span class="lnext">${after}</span>`;
    const label = lineNow ? `Go to bar ${bar(lineNow)}, where ${cur ? 'this' : 'the next'} line starts` : '';
    el.setAttribute('aria-label', label); el.title = label;
  }

  // the Vocals details: one row for the lyrics
  function row() {
    const s = st();
    if (!ready() && s === 'none') return '';                 // without the add-on: no row (it is added from the library's menu)
    const inner = {
      none: '<button class="dark mini" data-act="lyr:open:choose">Add lyrics</button>',
      making: '<span>Being timed, about a minute</span>',
      failed: '<span>Couldn’t be timed</span><button class="dark mini" data-act="lyr:retry">Try again</button>',
      made: `<div class="seg mini" role="group" aria-label="Where the lyrics show">${[['top', 'Top bar'], ['score', 'In the score']].map(([v, l]) => `<button data-act="lyr:view:${v}" aria-pressed="${set.lyrics_view === v}">${l}</button>`).join('')}</div><button class="light mini" data-act="lyr:open:change">Change lyrics</button>`,
    }[s];
    const out = ready() ? inner : inner.replace(/<button[^>]*lyr:(open:change|retry)"[^>]*>[^<]*<\/button>/g, '');   // without the add-on: nothing that makes lyrics
    return `<div class="drow"><span class="dl">Lyrics</span><div class="dc">${out}</div></div>`;
  }

  // ---- the finder --------------------------------------------------------------------------------------------------------------------------------------------------
  const ICON = { find: 'M9.5 16A6.5 6.5 0 1 0 9.5 3a6.5 6.5 0 0 0 0 13zM14.5 14.5 19 19', write: 'M3 17c3-1 4-6 6-6s2 5 4 5 2-3 3-4M14 4l4 4-8.5 8.5L6 17l.5-3.5z' };
  const PIC = `<svg class="fpic" viewBox="0 0 548 120" role="img" aria-label="The song’s sound becomes a fingerprint, and the fingerprint finds the words"><rect width="548" height="120" rx="10" fill="#0f3d46"/>
    <path d="${[10, 18, 30, 22, 40, 26, 52, 34, 20, 44, 28, 16, 36, 24, 12, 8].map((h, i) => `M${28 + i * 11} ${60 - h / 2}v${h}`).join('')}" stroke="#ff9f8c" stroke-width="5" stroke-linecap="round"/>
    <path d="M206 60h50" stroke="#6fa5a8" stroke-width="2.5" stroke-dasharray="2 7" stroke-linecap="round"/><path d="M252 53l8 7-8 7" fill="none" stroke="#6fa5a8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <g fill="none" stroke="#82caf5" stroke-width="3" stroke-linecap="round"><path d="M290 64a10 10 0 0 1 20 -4"/><path d="M282 70a19 19 0 0 1 36 -16"/><path d="M279 50a27 27 0 0 1 46 6"/><path d="M285 33a35 35 0 0 1 43 10"/><path d="M312 70a12 12 0 0 1 -8 12"/><path d="M327 64a27 27 0 0 1 -12 28"/></g>
    <path d="M352 60h50" stroke="#6fa5a8" stroke-width="2.5" stroke-dasharray="2 7" stroke-linecap="round"/><path d="M398 53l8 7-8 7" fill="none" stroke="#6fa5a8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="426" y="20" width="96" height="80" rx="4" fill="#fff"/><path d="M440 32h54v12h-54z" fill="#ff9f8c" opacity=".55"/><path d="M440 40h62M440 56h52M440 72h60M440 88h38" stroke="#14262a" stroke-width="3.5" stroke-linecap="round"/></svg>`;
  const opt = (name, text, icon, act) => `<button class="fopt" data-act="${act}"><span class="fic"><svg width="22" height="22" viewBox="0 0 22 22" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${ICON[icon]}"/></svg></span><span class="ft"><b>${esc(name)}</b><span>${esc(text)}</span></span><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" style="flex:none"><path d="M6 3l5 5-5 5"/></svg></button>`;
  const btn = (label, act, kind = 'light') => `<button class="${kind === 'main' ? 'dark' : kind === 'accent' ? 'accentb' : 'light'}" data-act="${act}">${esc(label)}</button>`;
  const note = (text, bg = '#e7eff0', flag = '#1d7280') => `<div class="fnote" role="note" style="background:${bg}">${FLAG(flag)}<span>${esc(text)}</span></div>`;
  const say = t => `<p class="fsay">${esc(t)}</p>`;
  const opts = () => `<div class="fopts">${opt('Find lyrics', 'Recognises the song by its sound and fetches its lyrics from a song database.', 'find', 'lyr:findstart')}${opt('Auto transcribe', 'Notebrook writes down what it hears the singer sing. Some words can come out wrong, more often in rap.', 'write', 'lyr:transcribe')}</div>`;
  const search = () => `<form class="fsearch" role="search" data-search="1"><label><span>Title</span><input id="fTitle" type="text" placeholder="The song’s title" value="${esc(F.q.title)}"></label><label><span>Artist</span><input id="fArtist" type="text" placeholder="Who sings it" value="${esc(F.q.artist)}"></label><button class="dark" type="submit"><svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M7 12A5 5 0 1 0 7 2a5 5 0 0 0 0 10zM11 11l3.5 3.5"/></svg><span>Search</span></button></form>`;
  const len = s => s ? Math.floor(s / 60) + ':' + String(Math.round(s % 60)).padStart(2, '0') : '';
  const more = () => btn('Auto transcribe', 'lyr:transcribe') + btn('Paste the lyrics', 'lyr:step:paste');

  function card() {
    const s = F.step, e = F.entries || [], pick = e.find(x => x.id === F.pick) || e[0];
    const P = {
      choose: ['Add lyrics', say('The words show at the top of the sheet or under its bars.') + opts(), btn('Paste lyrics you have', 'lyr:step:paste')],
      change: ['Change the lyrics', note('The new lyrics replace the ones the song has now.') + opts(), btn('Paste the lyrics', 'lyr:step:paste')],
      looking: ['Looking up the song', `<div class="fstatus" role="status"><svg width="40" height="28" viewBox="0 0 40 28" aria-hidden="true"><path d="M3 14v0M9 9v10M15 4v20M21 10v8M27 6v16M33 11v6M37 13v2" stroke="#c33d25" stroke-width="3.5" stroke-linecap="round"/></svg><span>Recognising the song by its sound and searching for its lyrics.</span></div>`, btn('Cancel', 'lyr:close')],
      tags: ['The song’s file has its own lyrics', say('Notebrook is using them, and is timing them to the singing now. This takes about a minute.') + (F.tagText ? note(F.tagText, '#fff3ef', '#c33d25') : ''), btn('Dismiss', 'lyr:close', 'main') + btn('Use other lyrics', 'lyr:step:change')],
      connect: ['Find songs by their sound', PIC + say('Connect AcoustID once, and Notebrook can recognise each song you add by its sound and find its lyrics, without any typing.') +
        `<ul class="fpoints">${['Free: sign in with MusicBrainz, Google or an email address', 'AcoustID matches the song’s sound to a recording and gives Notebrook its title and artist', 'You approve it once, and Notebrook remembers it'].map(p => `<li><svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="#14734b" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 9.5l4 4 8-9"/></svg><span>${esc(p)}</span></li>`).join('')}</ul>`,
        btn('Connect AcoustID', 'lyr:connect', 'accent') + btn('Search manually', 'lyr:decline')],
      waiting: ['Approve Notebrook on AcoustID', '<ol class="fsteps"><li>Open AcoustID’s page with the button below.</li><li>Sign in there with MusicBrainz, Google or an email address.</li><li>Approve Notebrook.</li></ol><div class="fwait" role="status"><span class="pulse" aria-hidden="true"></span><span>Waiting for your approval. This carries on by itself once you have approved; the link works for a few minutes.</span></div>',
        btn('Open AcoustID’s page', 'lyr:openlink', 'accent') + btn('Cancel', 'lyr:step:connect')],
      linkEnded: ['The sign-in didn’t finish', say('The link ran out, or Notebrook wasn’t approved on AcoustID’s page. Nothing was changed.'), btn('Get a new link', 'lyr:connect', 'main') + btn('Search manually', 'lyr:decline')],
      results: ['Pick the lyrics', (F.heard ? `<div class="fheard"><svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="#1d7280" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M5 10a4 4 0 0 1 8 -2M3 11a6.5 6.5 0 0 1 12 -5M8 13a3 3 0 0 0 3 -3"/></svg><span>${esc(F.heard)}</span></div>` : '') + search() +
        `<div class="fres"><div class="flist" role="radiogroup" aria-label="Lyrics found">${e.map(x => `<button class="fentry" role="radio" aria-checked="${x === pick}" data-act="lyr:pick:${x.id}"><span class="radio"></span><span><b>${esc(x.title)}</b><span>${esc(x.artist)}</span><small>${esc([x.album, len(x.length)].filter(Boolean).join(' · '))}</small></span></button>`).join('')}</div>
        <section class="fall" aria-label="${pick ? esc('All the lyrics of ' + pick.title + ' by ' + pick.artist) : ''}"><div class="fallh">${pick ? esc(pick.text.length + ' lines · ' + pick.title + ', ' + pick.artist) : ''}</div><div class="fallt" tabindex="0">${pick ? esc(pick.text.join('\n')) : ''}</div></section></div>`,
        btn('Use these lyrics', 'lyr:use', 'main') + more(), 'Not the right song? Change the title or artist and search again. Can’t find it at all? Auto transcribe, or paste the lyrics.'],
      noResults: ['No lyrics were found', say('Nothing was found for this title and artist. Check the spelling, or try the title alone.') + search(), more()],
      cannot: ['Notebrook couldn’t recognise this song', say('AcoustID doesn’t know its sound. Type its title and artist to look for the lyrics.') + search(), btn('Auto transcribe instead', 'lyr:transcribe')],
      askTitle: ['Which song is it?', say('Type its title and artist to look for the lyrics.') + search(), ''],
      paste: ['Paste the lyrics', note('Paste only the lyrics, or the timing can go wrong.', '#fff1bf', '#9a6b00') + `<label class="fpaste"><span>The lyrics</span><textarea id="fPaste" rows="12">${esc(F.pasted || '')}</textarea></label><p class="fsay small">Words in parentheses, if any, are taken as backing vocals.</p>`,
        btn('Time these lyrics', 'lyr:paste', 'main') + btn('Back', 'lyr:back')],
      busy: ['Notebrook is busy', say(`Currently running: “${F.busy || 'another song'}”. Try again when it is finished.`), btn('OK', 'lyr:close', 'main')],
      offline: ['No internet connection', say('Notebrook can’t reach the internet to look up the lyrics. Check the connection and try again. Auto transcribe and pasted lyrics work without one.'), btn('Try again', 'lyr:find', 'main') + more()],
      acoustidBusy: ['AcoustID is busy', say('It is getting too many requests right now. Try again in a minute, or type the title and artist to search.'), btn('Try again', 'lyr:find', 'main') + btn('Type the title and artist', 'lyr:step:askTitle')],
    }[s];
    const wide = s === 'results' ? ' wide' : ['paste', 'noResults', 'cannot', 'askTitle'].includes(s) ? ' mid' : '';
    $('finder').innerHTML = `<section class="fcard${wide}" role="dialog" aria-modal="true" aria-labelledby="fTitleH"><div class="fhead"><h2 id="fTitleH">${esc(P[0])}</h2><button class="fx" data-act="lyr:close" aria-label="Close" title="Close">${X}</button></div>${P[1]}${P[2] ? `<div class="facts">${P[2]}</div>` : ''}${P[3] ? `<p class="ffoot">${esc(P[3])}</p>` : ''}</section>`;
    $('finder').hidden = false;
    const first = $('finder').querySelector('#fPaste, #fTitle, .fopt, .dark, .accentb');
    if (first && s !== 'results') first.focus();
  }
  const go = (step, more) => { if (!F) F = { q: { title: '', artist: '' } }; if (F.step !== 'paste') F.prev = F.step; Object.assign(F, more || {}, { step }); card(); };
  function close() { F = null; clearTimeout(poll); $('finder').hidden = true; $('finder').innerHTML = ''; }

  // a server answer -> the next card
  async function ask(url, opt) {
    let r;
    try { r = await fetch(c.API() + url, opt); } catch (e) { go('offline'); return null; }
    if (r.ok) return r.json();
    const d = (await r.json().catch(() => ({}))).detail || {};
    if (r.status === 409) go('busy', { busy: d.busy || '' });
    else if (r.status === 429 || (d && d.acoustid)) go('acoustidBusy');
    else if (d && d.offline !== undefined) go('offline');
    else go('offline');
    return null;
  }
  async function find() {
    go('looking');
    const out = await ask('lyrics/find', { method: 'POST' });
    if (!out || !F || F.step !== 'looking') return;
    if (out.page === 'tags') { go('tags', { tagText: (out.preview || []).join(' · ') + (out.preview && out.preview.length ? ' …' : '') }); started(); return; }
    if (out.page === 'ask_acoustid') return go('connect');
    if (out.page === 'cannot_identify') return go('cannot', { q: { title: '', artist: '' } });
    if (out.page === 'ask_title') return go('askTitle', { q: { title: '', artist: '' } });
    results(out, out.acoustid ? `AcoustID recognised it as ${out.acoustid.title} by ${out.acoustid.artist}.` : 'Searched with the title and artist the video gives.');
  }
  function results(out, heard) {
    const q = out.query || { title: '', artist: '' };
    if (!out.entries.length) return go('noResults', { q, entries: [] });
    go('results', { q, entries: out.entries, pick: out.entries[0].id, heard });
  }
  async function searchAgain() {
    const title = $('fTitle').value.trim(), artist = $('fArtist').value.trim();
    if (!title) { $('fTitle').focus(); return; }
    const b = document.querySelector('.fsearch button');
    if (b) { busy(b); b.querySelector('span').textContent = 'Searching'; }
    const out = await ask(`lyrics/search?title=${encodeURIComponent(title)}&artist=${encodeURIComponent(artist)}`);
    if (out) results({ ...out, query: { title, artist } }, '');
  }
  async function make(q, body) {
    const out = await ask('lyrics/make' + q, body ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) } : { method: 'POST' });
    if (out) { close(); started(); }
  }
  function started() { save({ lyrics_on: true }); c.S.ext = { ...(c.S.ext || {}), lyrics: 'making', making: 'lyrics', making_percent: 0 }; band(); c.renderNotes(); c.pollState(); }
  async function connect() {
    let r;
    try { r = await fetch('/api/acoustid/link', { method: 'POST' }); } catch (e) { go('offline'); return; }
    if (!r.ok) { go(r.status === 429 ? 'acoustidBusy' : 'offline'); return; }
    F.link = await r.json();
    go('waiting');
    const check = async () => {
      if (!F || F.step !== 'waiting') return;
      const s = await fetch('/api/acoustid/link').then(x => x.json()).catch(() => ({ state: 'pending' }));
      if (!F || F.step !== 'waiting') return;
      if (s.state === 'approved' || s.state === 'connected') find();
      else if (s.state === 'pending') poll = setTimeout(check, 3000);
      else go('linkEnded');
    };
    poll = setTimeout(check, 3000);
  }

  const busy = el => { if (el && el.tagName === 'BUTTON') { el.disabled = true; el.classList.add('busy'); } };
  function act(what, arg, el) {
    if (['findstart', 'find', 'transcribe', 'decline', 'connect', 'use', 'paste', 'retry', 'other'].includes(what)) busy(el);
    switch (what) {
      case 'open': close(); go(arg); break;
      case 'step': go(arg); break;
      case 'back': go(F.prev && F.prev !== 'paste' ? F.prev : 'choose'); break;
      case 'close': close(); break;
      case 'hide': save({ lyrics_band_hidden: true }); band(); break;
      case 'findstart': find(); break;
      case 'find': find(); break;
      case 'transcribe': if (!F) go('choose'); make('?transcribe=true'); break;
      case 'decline': fetch('/api/acoustid/decline', { method: 'POST' }).then(() => find()); break;
      case 'connect': connect(); break;
      case 'openlink': if (F && F.link) window.open(F.link.url, '_blank', 'noopener'); break;
      case 'pick': F.pick = +arg; card(); break;
      case 'use': make('?entry=' + F.pick); break;
      case 'paste': { const t = $('fPaste').value; F.pasted = t; if (!t.trim()) { $('fPaste').focus(); return; } make('', { text: t }); break; }
      case 'view': save({ lyrics_view: arg, lyrics_on: true }); c.sheetChanged(); band(); c.renderNotes(); break;
      case 'toggle': save({ lyrics_on: !set.lyrics_on }); c.sheetChanged(); band(); break;
      case 'goline': c.seek(lineGo, false); break;
      case 'retry': fetch(c.API() + 'lyrics/retry', { method: 'POST' }).then(async r => { if (r.ok) started(); else { const d = (await r.json().catch(() => ({}))).detail || {}; go(r.status === 409 && d.busy ? 'busy' : 'choose', { busy: d.busy }); } }); break;
      // "Choose other lyrics" after a failure: the failure goes; with earlier lyrics they stay (and the switch), without any the song is back to none
      case 'other': fetch(c.API() + 'lyrics/forget', { method: 'POST' }).then(r => r.json()).then(s => { c.S.ext = s; band(); c.renderNotes(); c.sheetChanged(); go(s.lyrics_old ? 'change' : 'choose'); }); break;
    }
  }
  document.addEventListener('submit', e => { if (e.target.dataset.search) { e.preventDefault(); searchAgain(); } });
  document.addEventListener('keydown', e => { if (e.code === 'Escape' && F) { e.stopImmediatePropagation(); close(); } }, true);
  $('lyrTog').onclick = () => act('toggle');

  async function load() {
    const r = await fetch(c.API() + 'lyrics').catch(() => null);
    doc = r && r.ok ? await r.json() : null;
    band();
  }
  return {
    async start() { set = await fetch('/api/settings').then(r => r.json()).catch(() => set); await load(); },
    load, band, row, tick, act, inScore, open: () => !!F,
    tabLyrics: () => set.lyrics_on,
  };
};
