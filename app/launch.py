"""Starts Notebrook ("Start Notebrook.bat" runs this): the app if it is installed; if not, first the setup page, which installs it with install.py's steps and then starts the app.

    python -m app.launch            # what the start script does
    python -m app.launch --setup    # the setup page even when everything is in place: checks every file again and fetches what is missing
    python -m app.launch --port 8790 --no-browser   # another port (the setup page takes the one below it); open the page yourself

It runs in a plain Python with PyYAML and psutil (the start script gets one with uv), because the environments may not exist yet. Both pages are on this computer only (127.0.0.1).
The console window it runs in is the app's: closing it stops Notebrook.
"""
import argparse
import ctypes
import json
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

import install

ROOT = install.ROOT
STATIC = ROOT / "app" / "static"
APP, SETUP = 8770, 8769       # main() changes them with --port
BROWSER = True
GB = 1 << 30
# What each part takes on the disk (measured on a full install), for the disk check; a song takes about 3 GB more.
NEED = {"tools": 0.4, "code": 0.2, "envs": 5.5, "models": 6.1, "muscriptor": 1.2, "lyrics": 11.6}
SONG = 3
DOWNLOAD_ENVS = 4.8 * GB      # what the environments download (PyTorch most of it): their bar follows the computer's received bytes against this
# the lyrics add-on's two environments, each while it is made: PyTorch's wheel (2.75 GB for CUDA 12.8, 1.92 GB for CUDA 13.0, as download.pytorch.org gives them) and the rest
LYRICS_ENV_DOWNLOAD = {".venv-lyrics": 3.0 * GB, ".venv-echora": 2.3 * GB}
STEPS = [("tools", "Tools", "git and ffmpeg, if this computer has none"),
         ("code", "Code from other projects", "six projects, at the versions tested"),
         ("envs", "Python and PyTorch", "about 4.8 GB, the longest part"),
         ("cuda", "Graphics card test", "whether PyTorch can use it"),
         ("models", "Models", "about 6 GB, then each file is checked"),
         ("lyrics", "Lyrics", "two more Pythons and their models, about 10.5 GB")]
NEEDS = {"code": "tools", "envs": "code", "cuda": "envs", "models": "cuda", "lyrics": "cuda"}   # a step whose step here failed is skipped: no models fetched for a card PyTorch can't use
# Checked before anything is fetched (nvidia-smi): the card's architecture, as old as the PyTorch builds still run on (both list sm_75 as their oldest: RTX 20 / GTX 16
# series); the driver, as old as NVIDIA's minor version compatibility lets CUDA 12 programs run (525; the lyrics' CUDA 13 needs 580, config.yaml)
MIN_COMPUTE, MIN_DRIVER = 7.5, 525
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png"}


def show(url: str):
    if BROWSER:
        webbrowser.open(url)


def answers(port: int, path: str = "/") -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=1).close()
        return True
    except OSError:
        return False


def downloads() -> Path:
    """The Downloads folder, also when it was moved (Windows' known folder)."""
    class Guid(ctypes.Structure):
        _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]
    try:
        u = uuid.UUID("374DE290-123F-4565-9164-39C4925E467B")
        g, p = Guid(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:])), ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(g), 0, None, ctypes.byref(p)) == 0:
            found = Path(p.value)
            ctypes.windll.ole32.CoTaskMemFree(p)
            return found
    except (AttributeError, OSError, ValueError):
        pass
    return Path.home() / "Downloads"


def installed() -> bool:
    """Quick, for every start: the last full install's stamp matches the files it was made from, and the parts are there (the checksums are checked by the setup page only)."""
    try:
        made = json.loads(install.STAMP.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if {k: v for k, v in made.items() if k != "lyrics_ready"} != install.fingerprint():   # also when lyrics were chosen or dropped since
        return False
    if made.get("lyrics_ready") and not install.lyrics_ready():
        return False
    cfg = install.config()
    install.use_tools()
    return (all((ROOT / n / "Scripts" / "python.exe").exists() for n in install.ENVS) and all((ROOT / n).exists() for n in cfg["files"])
            and all((ROOT / "third_party" / n).exists() for n in cfg["third_party"]) and all(shutil.which(n) for n in cfg["tools"]))


def start_app() -> subprocess.Popen | None:
    """The app's server, unless it is already running. Returns it once it answers (None if it was running already)."""
    if answers(APP, "/api/busy"):
        return None
    server = subprocess.Popen([str(install.PYTHON), "-m", "app.server", "--port", str(APP)], cwd=ROOT)
    while not answers(APP, "/api/busy"):
        if server.poll() is not None:
            raise SystemExit("Notebrook's server stopped while starting: see the lines above.")
        time.sleep(0.3)
    return server


def serve_app(open_page: bool) -> int:
    install.use_tools()
    server = start_app()
    if open_page:
        show(f"http://127.0.0.1:{APP}/")
    if server is None:
        print(f"Notebrook is already running: http://127.0.0.1:{APP}/")
        return 0
    print(f"\nNotebrook is running: http://127.0.0.1:{APP}/\nKeep this window open while you use it. Closing it stops Notebrook (a song being made stops too, and can be continued later).\n", flush=True)
    try:
        return server.wait()
    except KeyboardInterrupt:
        server.terminate()
        return 0


class Setup:
    """What the setup page shows, and the install running behind it (one at a time)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.steps = {k: {"state": "waiting", "item": ""} for k, *_ in STEPS}
        self.current = STEPS[0][0]
        self.phase = "idle"          # idle, running, done (everything fetched; MuScriptor may still be missing), failed
        self.problems, self.download, self.total, self.net, self.net_total = [], None, 0, None, DOWNLOAD_ENVS
        self.hand = {p: (p.exists() and install.sha256(p) == want) for p, want in install.by_hand().items()}
        self.seen, self.note = {}, ""
        self.app = "no"               # no, starting, up
        self.go = threading.Event()
        self.lyrics = install.lyrics_chosen() if install.ADDONS.exists() else True     # the add-on's box: ticked for a new install
        self.checks = {"gpu": gpu(), "disk": disk(self.hand, False), "disk_lyrics": disk(self.hand, True), "driver": install.driver()}
        threading.Thread(target=self.look, daemon=True).start()

    # --- the install
    def report(self, item=None, download="", total=0):
        if item is not None:
            self.steps[self.current]["item"] = item
            if self.current == "lyrics":                      # one of its environments being made: a bar from the bytes received, as for the main ones; else none
                self.net = psutil.net_io_counters().bytes_recv if item in LYRICS_ENV_DOWNLOAD else None
                self.net_total = LYRICS_ENV_DOWNLOAD.get(item, DOWNLOAD_ENVS)
        if download != "":
            self.download, self.total = download, total

    def run(self, lyrics: bool):
        with self.lock:
            if self.phase == "running":
                return
            self.lyrics = lyrics
            install.choose_lyrics(lyrics)
            self.phase, self.problems = "running", []
            for s in self.steps.values():
                s.update(state="waiting", item="")
        threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        install.REPORT = self.report
        failed = set()
        for key, *_ in STEPS:
            self.current = key
            if key == "lyrics" and not self.lyrics:
                continue
            if NEEDS.get(key) in failed:
                failed.add(key)
                self.steps[key].update(state="skipped", item="")
                continue
            self.steps[key]["state"] = "running"
            self.net, self.net_total = (psutil.net_io_counters().bytes_recv if key == "envs" else None), DOWNLOAD_ENVS
            try:
                bad = {"tools": install.tools, "code": install.third_party, "envs": install.environments, "models": install.models, "lyrics": install.lyrics,
                       "cuda": install.cuda}[key](False)
            except (subprocess.CalledProcessError, OSError) as e:
                bad = [f"{dict((k, n) for k, n, _ in STEPS)[key]} stopped with an error ({e}): the black window shows what happened"]
            hand = [str(p.relative_to(ROOT)).replace("\\", "/") for p in self.hand]
            bad = [b for b in bad if not any(b.startswith(h) for h in hand)]
            self.steps[key].update(state="failed" if bad else "done", item="")
            self.problems += bad
            if bad:
                failed.add(key)
        self.net, self.download = None, None
        self.phase = "failed" if self.problems else "done"
        self.finish()

    def finish(self):
        if self.phase == "done" and all(self.hand.values()):
            install.stamp()

    # --- MuScriptor's two files, by hand: dropped on the page, or found in Downloads
    def take(self, path: Path) -> str:
        """A file the person got: kept if it is one of MuScriptor's (known by its checksum, whatever its name). Returns what it was."""
        digest = install.sha256(path)
        for target, want in install.by_hand().items():
            if digest == want:
                if not self.hand.get(target):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(target.name + ".part")
                    if path.parent == target.parent and path.name.endswith(".upload"):
                        path.replace(tmp)
                    else:
                        shutil.copyfile(path, tmp)
                    tmp.replace(target)
                    self.hand[target] = True
                    self.finish()
                return target.name
        return ""

    def look(self):
        """Every few seconds, while one is missing: the Downloads folder's model*.safetensors and config*.json (browsers add " (1)" to a second copy). Each file is read once."""
        while True:
            if not all(self.hand.values()):
                try:
                    for f in sorted(downloads().iterdir()):
                        if f.suffix in (".safetensors", ".json") and (f.name.startswith("model") or f.name.startswith("config")) and f.is_file():
                            key = (str(f), f.stat().st_size, f.stat().st_mtime)
                            if key not in self.seen:
                                self.seen[key] = self.take(f)
                except OSError:
                    pass
            time.sleep(3)

    def upload(self, name: str, length: int, body) -> tuple[int, str]:
        folder = ROOT / "models" / "muscriptor" / "medium"
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{uuid.uuid4().hex}.upload"
        try:
            with open(tmp, "wb") as f:
                left = length
                while left > 0:
                    block = body.read(min(left, 1 << 20))
                    if not block:
                        break
                    f.write(block)
                    left -= len(block)
            kept = self.take(tmp)
        finally:
            tmp.unlink(missing_ok=True)
        return (200, kept) if kept else (400, f"{name} isn't one of MuScriptor's two files")

    # --- the page's view
    def state(self) -> dict:
        envs = None
        if self.net is not None:
            envs = min(0.99, (psutil.net_io_counters().bytes_recv - self.net) / self.net_total)
        part = None
        if self.download:
            try:
                part = {"done": Path(self.download).stat().st_size, "total": self.total}
            except OSError:
                part = {"done": 0, "total": self.total}
        return {"phase": self.phase, "checks": self.checks, "problems": self.problems, "app": self.app, "url": f"http://127.0.0.1:{APP}/", "downloads": str(downloads()),
                "lyrics": self.lyrics, "driver_need": install.config()["lyrics"]["driver"],
                "steps": [{"id": k, "name": n, "about": a, **self.steps[k], "part": part if self.steps[k]["state"] == "running" else None,
                           "guess": envs if k in ("envs", "lyrics") and self.steps[k]["state"] == "running" else None} for k, n, a in STEPS if k != "lyrics" or self.lyrics],
                "muscriptor": {"page": install.config()["muscriptor_page"], "files": [{"name": p.name, "ok": ok} for p, ok in self.hand.items()]},
                "ready": self.phase == "done" and all(self.hand.values())}


def gpu() -> dict:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    if not out:
        return {"ok": False, "text": "No NVIDIA graphics card was found. Notebrook needs one; if this computer has one, install its newest driver from nvidia.com and start again."}
    name, mib, cap, version = ([s.strip() for s in out.splitlines()[0].split(",")] + ["", ""])[:4]
    try:
        if float(cap) < MIN_COMPUTE:
            return {"ok": False, "text": f"{name} is too old for Notebrook: it needs an NVIDIA RTX 20 or GTX 16 series card, or newer."}
    except ValueError:
        pass                                                 # an old nvidia-smi can't tell: the graphics card test, after Python, still checks
    try:
        if int(version.split(".")[0]) < MIN_DRIVER:
            return {"ok": False, "text": f"{name}: its driver ({version}) is too old for Notebrook. Install the newest driver from nvidia.com and start again."}
    except ValueError:
        pass
    gb = round(int(mib) / 1024)
    if int(mib) < 5900:
        return {"ok": True, "warn": True, "text": f"{name}, {gb} GB. Notebrook was made on 6 GB: with less, songs may take very long or fail."}
    return {"ok": True, "text": f"{name}, {gb} GB"}


def disk(hand: dict, lyrics: bool) -> dict:
    """Whether the drive has room for what is missing (with the lyrics add-on, or without)."""
    cfg = install.config()
    missing = {"lyrics": lyrics and not install.lyrics_ready(),
               "tools": not all(shutil.which(n) or (install.TOOLS / n).exists() for n in cfg["tools"]),
               "code": not all((ROOT / "third_party" / n).exists() for n in cfg["third_party"]),
               "envs": not all((ROOT / n / "Scripts" / "python.exe").exists() for n in install.ENVS),
               "models": not all((ROOT / n).exists() for n, f in cfg["files"].items() if f["url"] is not None),
               "muscriptor": not all(hand.values())}
    need = sum(NEED[k] for k, m in missing.items() if m)
    free = shutil.disk_usage(ROOT).free / GB
    where = f"{ROOT.drive or ROOT.anchor} has {free:.0f} GB free"
    if free < need:
        return {"ok": False, "text": f"{where}; setting up needs about {need:.0f} GB. Make room, or move the Notebrook folder to another drive, and start again."}
    if free < need + SONG:
        return {"ok": True, "warn": True, "text": f"{where}: enough to set up ({need:.0f} GB), but each song takes about {SONG} GB more."}
    return {"ok": True, "text": f"{where}" + (f"; setting up takes about {need:.0f} GB, each song about {SONG} GB" if need else "")}


def handler(setup: Setup):
    class Page(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code: int, body: bytes, kind: str = "application/json"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def mine(self) -> bool:
            """Only this page may use it: not another site open in the browser (its requests carry another Origin), nor one reached through a renamed address (Host)."""
            hosts = {f"127.0.0.1:{SETUP}", f"localhost:{SETUP}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

        def do_GET(self):
            if not self.mine():
                return self.send(403, b"{}")
            path = self.path.split("?")[0]
            if path == "/api/state":
                return self.send(200, json.dumps(setup.state()).encode())
            file = STATIC / "setup.html" if path == "/" else (STATIC / path.removeprefix("/static/")).resolve()
            if path != "/" and (not path.startswith("/static/") or STATIC.resolve() not in file.parents):
                return self.send(404, b"not found", "text/plain")
            if not file.is_file():
                return self.send(404, b"not found", "text/plain")
            self.send(200, file.read_bytes(), TYPES.get(file.suffix, "application/octet-stream"))

        def do_POST(self):
            if not self.mine() or self.headers.get("Origin") is None:
                return self.send(403, b"{}")
            path, _, query = self.path.partition("?")
            if path == "/api/install":
                lyrics = query == "lyrics=1"
                ok = setup.checks["gpu"]["ok"] and setup.checks["disk_lyrics" if lyrics else "disk"]["ok"]
                if ok:
                    setup.run(lyrics)
                return self.send(200 if ok else 409, b"{}")
            if path == "/api/muscriptor":
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length < 4 * GB:
                    return self.send(400, json.dumps({"text": "That file is too big to be one of MuScriptor's"}).encode())
                name = urllib.request.unquote(query.removeprefix("name="))
                code, text = setup.upload(name, length, self.rfile)
                return self.send(code, json.dumps({"text": text}).encode())
            if path == "/api/start" and setup.state()["ready"]:
                setup.go.set()
                return self.send(200, b"{}")
            self.send(404, b"{}")
    return Page


def run_setup() -> int:
    if answers(SETUP, "/api/state"):
        show(f"http://127.0.0.1:{SETUP}/")
        print(f"The setup page is already open: http://127.0.0.1:{SETUP}/")
        return 0
    setup = Setup()
    page = ThreadingHTTPServer(("127.0.0.1", SETUP), handler(setup))
    threading.Thread(target=page.serve_forever, daemon=True).start()
    show(f"http://127.0.0.1:{SETUP}/")
    print(f"Setting up Notebrook: the page is open in the browser (http://127.0.0.1:{SETUP}/).\nKeep this window open: the steps' details show here.\n", flush=True)
    try:
        while not setup.go.wait(1):
            pass
        setup.app = "starting"
        install.use_tools()
        server = start_app()
        setup.app = "up"
        time.sleep(4)                               # the page sees it and goes over to the app
        page.shutdown()
        page.server_close()                         # frees the port: a second start would otherwise wait on it forever
        if server is None:
            return 0
        print(f"\nNotebrook is running: http://127.0.0.1:{APP}/\nKeep this window open while you use it. Closing it stops Notebrook.\n", flush=True)
        return server.wait()
    except KeyboardInterrupt:
        return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    global APP, SETUP, BROWSER
    APP, SETUP, BROWSER = args.port, args.port - 1, not args.no_browser
    if not args.setup and installed():
        return serve_app(open_page=True)
    return run_setup()


if __name__ == "__main__":
    sys.exit(main())
