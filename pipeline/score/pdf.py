"""Prints parts as PDF, drawn by alphaTab as on the screen: vector graphics, one system never split over two pages -> midi/score/<part>.pdf

    python -m pipeline.score.pdf results/<folder> [...] [--parts bass,chords] [--paper a4] [--stems aux] [--out NAME]      # without --parts: all of them

A page of the browser that comes with Windows (Edge; Chrome works too) draws the part and prints it. It reads the files from a small server on this computer that only runs meanwhile.
"""
import argparse
import base64
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from pipeline import song as songs
from pipeline.score import song_map
from pipeline.song import THIRD_PARTY

PAPER = {"a4": (210, 297), "letter": (215.9, 279.4)}          # mm
MARGIN, SCALE, DENSITY = 12, 0.75, 0.75                       # mm; of alphaTab's own size; and of its space between notes
LIMIT_S = 60                                                  # per part
WORDS = Path(__file__).with_name("words.js")                  # lyrics under the bars fitted to the drawn sheet, as on the screen
PAGE = """<!doctype html><meta charset="utf-8"><title>PART</title><style>
@page{size:WIDTHmm HEIGHTmm;margin:MARGINmm;@bottom-center{content:"PART  \\00b7  " counter(page) " / " counter(pages);font:9pt Georgia,serif;color:#555}}
body{margin:0}div.system{break-inside:avoid;line-height:0}svg{display:block}</style><body><script src="/alphatab/alphaTab.min.js"></script><script>WORDS_JS</script><script>
(async()=>{const s=new alphaTab.Settings(),D=s.display;s.core.engine='svg';s.core.enableLazyLoading=false;D.scale=SCALE;D.stretchForce=DENSITY;D.resources.secondaryGlyphColor=D.resources.mainGlyphColor;
const font=new FontFace('alphaTab','url(/alphatab/font/Bravura.woff2)');await font.load();document.fonts.add(font);
const css=document.createElement('style');css.textContent=`.at{font:normal ${D.resources.engravingSettings.musicFontSize}px/1 alphaTab;overflow:visible!important}`;document.head.append(css);
const score=alphaTab.importer.ScoreLoader.loadScoreFromBytes(new Uint8Array(await(await fetch('/score/FILE')).arrayBuffer()),s),r=new alphaTab.rendering.ScoreRenderer(s),made=[];
r.width=document.body.clientWidth;r.error.on(e=>{window.drawn='error: '+(e.message||e)});r.partialRenderFinished.on(p=>made.push(p));
let rounds=0;
r.renderFinished.on(()=>{if(rounds<4){rounds++;if(Words.fit(score,r.boundsLookup,s)){D.systemsLayoutMode=alphaTab.SystemsLayoutMode.UseModelLayout;made.length=0;r.updateSettings(s);r.render();return}}
for(const p of made){const d=document.createElement('div');d.className='system at-surface';d.innerHTML=p.renderResult;document.body.append(d)}window.drawn='ok'});r.renderScore(score,[0])})().catch(e=>{window.drawn='error: '+e});
</script>"""


def browser() -> str:
    found = [shutil.which(n) for n in ("msedge", "chrome", "chromium")]
    for base in ("ProgramFiles(x86)", "ProgramFiles", "LocalAppData"):
        for tail in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe"):
            found.append(str(Path(os.environ.get(base, "")) / tail) if (Path(os.environ.get(base, "")) / tail).exists() else None)
    found = [f for f in found if f]
    if not found:
        raise SystemExit("printing needs Edge or Chrome")
    return found[0]


class _Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # the browser hangs up when it is closed
            super().handle_error(request, client_address)


class _Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, folder: Path, pages: dict, **k):
        self.folder, self.pages = folder, pages
        super().__init__(*a, **k)

    def do_GET(self):
        path = unquote(urlsplit(self.path).path)
        if path in self.pages:
            body = self.pages[path].encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            super().do_GET()

    def translate_path(self, path):
        _, top, *rest = unquote(urlsplit(path).path).split("/")
        base = {"alphatab": THIRD_PARTY / "alphatab", "score": self.folder}.get(top)
        return str(base.joinpath(*rest)) if base and rest and ".." not in rest else str(self.folder / "nothing")

    def log_message(self, *a):
        pass


def write(folder: Path, parts: list[str], paper: str = "a4") -> dict:
    """Prints <part>.musicxml in the folder; returns {part that failed: why}."""
    (w, h), exe = PAPER[paper], browser()
    fill = lambda p: PAGE.replace("WIDTH", str(w)).replace("HEIGHT", str(h)).replace("MARGIN", str(MARGIN)).replace("SCALE", str(SCALE)).replace("DENSITY", str(DENSITY)).replace("FILE", quote(p + ".musicxml")).replace("PART", p.replace("_", " ")).replace("WORDS_JS", WORDS.read_text(encoding="utf-8"))
    server = _Server(("127.0.0.1", 0), partial(_Handler, folder=folder, pages={f"/print/{p}": fill(p) for p in parts}))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    failed = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        run = subprocess.Popen([exe, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={profile}", "--remote-debugging-port=0", "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            with _page(Path(profile), run) as tell:
                for part in parts:
                    out = folder / f"{part}.pdf"
                    out.unlink(missing_ok=True)
                    tell("Page.navigate", url=f"http://127.0.0.1:{server.server_port}/print/{quote(part)}")
                    state, until = "", time.monotonic() + LIMIT_S
                    while not state and time.monotonic() < until:
                        time.sleep(0.03)
                        state = tell("Runtime.evaluate", expression=f"location.pathname==='/print/{quote(part)}'&&window.drawn||''")["result"].get("value", "")
                    if state != "ok":
                        failed[part] = state or "timed out"
                        continue
                    out.write_bytes(base64.b64decode(tell("Page.printToPDF", preferCSSPageSize=True, printBackground=True)["data"]))
        finally:
            run.terminate()
            run.wait()
            server.shutdown()
    return failed


@contextmanager
def _page(profile: Path, run):
    """A function that gives the browser's page a command and waits for the answer (DevTools protocol)."""
    from websockets.sync.client import connect
    note, until = profile / "DevToolsActivePort", time.monotonic() + LIMIT_S
    while not note.exists() or len(note.read_text().split()) < 2:
        if run.poll() is not None or time.monotonic() > until:
            raise SystemExit("the browser for printing didn't start")
        time.sleep(0.03)
    pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{note.read_text().split()[0]}/json").read())
    with connect(next(p["webSocketDebuggerUrl"] for p in pages if p["type"] == "page"), max_size=None) as line:
        numbers = itertools.count(1)

        def tell(method, **parameters):
            n = next(numbers)
            line.send(json.dumps({"id": n, "method": method, "params": parameters}))
            while True:
                got = json.loads(line.recv(timeout=LIMIT_S))
                if got.get("id") == n:
                    if "error" in got:
                        raise RuntimeError(f"{method}: {got['error']['message']}")
                    return got["result"]
        yield tell


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = songs.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--parts", help="comma-separated names of the .musicxml files; without it, all")
    ap.add_argument("--paper", choices=list(PAPER), default="a4")
    args, failed = ap.parse_args(), 0
    for song in songs.from_args(args):
        folder = song_map.folder(song)
        there = sorted(f.stem for f in folder.glob("*.musicxml"))
        parts = args.parts.split(",") if args.parts else there
        if not there or set(parts) - set(there):
            raise SystemExit(f"{song.name}: no such part; there are: {', '.join(there) or 'none, run pipeline.score first'}")
        bad = write(folder, parts, args.paper)
        failed += len(bad)
        print(f"{song.name}: {len(parts) - len(bad)} PDFs in {folder}" + "".join(f"; FAILED: {p} ({why})" for p, why in bad.items()), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
