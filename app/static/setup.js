// The setup page: shows app/launch.py's state every second; "Set up" runs the install; MuScriptor's files are dropped here or found in Downloads; "Start Notebrook" goes over to the app.
'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const gb = n => (n / 2 ** 30).toFixed(1);
const PLAIN = {'.venv': 'Notebrook’s Python', '.venv-dettato': 'a second Python, for the Others part', 'yt-dlp': 'yt-dlp, for video links', 'GAME': 'GAME, for the spare vocals',
  '.venv-lyrics': 'a Python for writing lyrics down', '.venv-echora': 'a Python for timing lyrics', 'echora-kara': 'Echora Kara, for timing lyrics', 'espeak-ng': 'espeak-ng, for pronunciations', 'fpcalc': 'fpcalc, for AcoustID'};
const ICON = {ok: '✓', done: '✓', bad: '×', failed: '×', warn: '!', running: '', waiting: '', skipped: ''};
let last = null, sending = 0, started = false;
const INTRO = [$('head').textContent, $('lead').textContent.replace(/\s+/g, ' ').trim()];

async function poll() {
  try {
    const r = await fetch('/api/state');
    render(await r.json());
  } catch (e) {
    if (started && last) location = last.url;     // the setup page has closed: the app is up
  }
  setTimeout(poll, 1000);
}

function render(s) {
  last = s;
  if (s.app === 'up') { location = s.url; return; }
  const box = $('lyricsBox'), oldDriver = c => c.driver && c.driver < s.driver_need;
  if (!render.seen) { box.checked = s.lyrics && !oldDriver(s.checks); render.seen = true; }   // the person's choice from then on
  if (oldDriver(s.checks)) box.checked = false;                                   // lyrics can't run on it: left out
  const c = s.checks, lyrics = box.checked, d = lyrics ? c.disk_lyrics : c.disk, blocked = !c.gpu.ok || !d.ok;
  $('addon').hidden = s.phase === 'done' || s.ready;
  box.disabled = s.phase === 'running' || oldDriver(c);
  $('addon').classList.toggle('off', box.disabled && oldDriver(c));
  if (oldDriver(c)) $('lyricsText').textContent = `Needs a newer NVIDIA graphics driver: version ${s.driver_need} or later, from nvidia.com. This computer has ${c.driver}.`;
  $('checks').innerHTML = [['Graphics card', c.gpu], ['Disk', d]].map(([name, x]) => {
    const cls = !x.ok ? 'bad' : x.warn ? 'warn' : 'ok';
    return `<li class="${cls}"><span class="ico" aria-hidden="true">${ICON[cls]}</span><div><b>${name}</b><span>${esc(x.text)}</span></div></li>`;
  }).join('');

  const running = s.phase === 'running';
  $('goRow').hidden = running || s.phase === 'done';
  $('go').disabled = blocked;
  $('go').textContent = s.phase === 'failed' ? 'Try again' : 'Set up';

  $('steps').hidden = s.phase === 'idle';
  $('steps').innerHTML = s.steps.map(st => {
    let bar = '', item = st.state === 'running' && st.item ? PLAIN[st.item] || st.item : '';
    if (st.part && st.part.total) {
      const f = Math.min(1, st.part.done / st.part.total);
      bar = `<div class="bar"><i style="width:${(f * 100).toFixed(1)}%"></i></div>`;
      item += ` · ${gb(st.part.done)} of ${gb(st.part.total)} GB`;
    } else if (st.guess != null) {
      bar = `<div class="bar"><i style="width:${(st.guess * 100).toFixed(1)}%"></i></div>`;
    }
    const about = st.state === 'skipped' ? 'not done: an earlier step failed' : st.about;
    return `<li class="${st.state}"><span class="ico" aria-hidden="true">${ICON[st.state]}</span><div><b>${esc(st.name)}</b>` +
      `<span class="about">${esc(about)}</span>${item ? `<div class="item">${esc(item)}</div>` : ''}</div>${bar}</li>`;
  }).join('');

  const m = s.muscriptor, all = m.files.every(f => f.ok);
  $('page').href = m.page;
  $('dl').textContent = s.downloads;
  $('hand').hidden = s.ready;
  $('files').innerHTML = m.files.map(f => `<li class="${f.ok ? 'ok' : ''}">${esc(f.name)}${f.ok ? '' : ': not yet'}</li>`).join('');
  if (!sending) $('zoneText').innerHTML = all ? 'Both files are in place.' : 'Drop the files here, or <u>choose them</u>';

  const p = $('problems');
  p.hidden = !s.problems.length;
  if (s.problems.length)
    p.innerHTML = `<b>${s.problems.every(x => x.startsWith('PyTorch can')) ? 'Notebrook can’t use this graphics card:' : 'Some parts are missing:'}</b><ul>${s.problems.map(x => `<li>${esc(x)}</li>`).join('')}</ul>` +
      (s.problems.every(x => x.startsWith('PyTorch can')) ? '' :          // the graphics card test: its own reason says it all
       'Often a website was briefly unreachable. “Try again” fetches only what is missing, and continues broken-off downloads.');

  $('ready').hidden = !s.ready;
  const intro = lyrics ? INTRO[1].replace('up to 11 GB', 'up to 21 GB') : INTRO[1];        // with the lyrics add-on, about 10.5 GB more to fetch
  const [head, lead] = s.ready ? ['Notebrook is set up', ''] : s.phase === 'done' ? ['Almost done', 'Everything else is in place. Add MuScriptor’s two files to finish.'] : [INTRO[0], intro];
  $('head').textContent = head;
  $('lead').textContent = lead;
  $('lead').hidden = !lead;
  if (s.app === 'starting') { $('start').disabled = true; $('start').textContent = 'Starting…'; }
}

$('go').onclick = async () => {
  $('go').disabled = true;
  await fetch('/api/install?lyrics=' + ($('lyricsBox').checked ? 1 : 0), {method: 'POST'});
};
$('lyricsBox').onchange = () => last && render(last);
$('start').onclick = async () => {
  started = true;
  $('start').disabled = true;
  $('start').textContent = 'Starting…';
  await fetch('/api/start', {method: 'POST'});
};

// MuScriptor's files: each is sent to the setup page, which keeps it only if its checksum is one of the two
function send(files) {
  for (const file of files) {
    sending++;
    const x = new XMLHttpRequest();
    x.open('POST', '/api/muscriptor?name=' + encodeURIComponent(file.name));
    x.upload.onprogress = e => { if (e.lengthComputable) $('zoneText').textContent = `Copying ${file.name}: ${Math.round(e.loaded / e.total * 100)}%`; };
    x.onloadend = () => {
      sending--;
      let text = '';
      try { text = JSON.parse(x.responseText).text; } catch (e) { text = 'it could not be read'; }
      $('zoneText').textContent = x.status === 200 ? `${text} is in place.` : `${text}.`;
      if (!sending && last) setTimeout(() => render(last), 2500);
    };
    x.send(file);
  }
}
const zone = $('zone');
zone.onclick = () => $('pick').click();
zone.onkeydown = e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('pick').click(); } };
$('pick').onchange = e => { send(e.target.files); e.target.value = ''; };
zone.ondragover = e => { e.preventDefault(); zone.classList.add('over'); };
zone.ondragleave = () => zone.classList.remove('over');
zone.ondrop = e => { e.preventDefault(); zone.classList.remove('over'); send(e.dataTransfer.files); };
window.ondragover = e => e.preventDefault();          // a file dropped beside the zone isn't opened by the browser
window.ondrop = e => e.preventDefault();

poll();
$('go').focus();
