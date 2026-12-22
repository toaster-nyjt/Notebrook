"""The songs Notebrook knows, and making a new one: one run of run.py at a time, because a song fills the GPU. While a song is being made (by the app or
from the command line), no other can be started: the screen says which one to wait for. There is no queue.

A song is a results folder. The app keeps a little about it in <folder>/notebrook.json: the model chosen (theta = stem default, omega = stem aux), the file it was made from, and its video,
which is moved into the folder (video.<ext>) once the run is done. A folder whose run was started again from the file is marked "replaced" and no longer listed.
"""
import json
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import psutil

from app import titles
from pipeline.song import RESULTS, ROOT, song_name

SONGS = ROOT / "songs"
VIDEO = (".mp4", ".m4v", ".webm", ".mov", ".mkv", ".avi")
AUDIO = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff")
# rough seconds of each step, from real runs of two songs (the vocals counted after the split), for the share of the waiting shown
WEIGHT = {"separate": 120, "aux": 60, "tempo": 26, "drums": 22, "flags": 3, "vocals": 75, "spare": 50, "other": 45, "score": 27, "lyrics": 60}
SAY = {"separate": "Taking the song apart", "aux": "Taking the song apart", "tempo": "Finding the beat", "drums": "Writing the drums", "flags": "Writing the drums",
       "vocals": "Writing the vocals", "spare": "Writing the vocals", "other": "Writing everything else", "score": "Drawing the sheets",
       "lyrics": "Timing the lyrics"}


def free_name(name: str) -> str:
    """A name in songs/ that no earlier song uses: "Bistro.mp3", else "Bistro 2.mp3", "Bistro 3.mp3" ... run.py would otherwise reuse the sound it converted
    from an earlier file of that name (songs/<name>.wav, or <name>_44100.wav for a .wav at another rate)."""
    stem, ext, n = Path(name).stem, Path(name).suffix, 1
    while True:
        s = stem if n == 1 else f"{stem} {n}"
        if not any((SONGS / x).exists() for x in (s + ext, s + ".wav", s + "_44100.wav")):
            return s + ext
        n += 1


def _read(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def meta(folder: Path) -> dict:
    return _read(folder / "notebrook.json") or {}


def set_meta(folder: Path, **more):
    (folder / "notebrook.json").write_text(json.dumps(meta(folder) | more, indent=1), encoding="utf-8")


def video_of(folder: Path):
    found = sorted(p for p in folder.glob("video.*") if p.suffix.lower() in VIDEO)
    return found[0] if found else None


def _alive(pid) -> bool:
    try:
        return bool(pid) and any("run.py" in part for part in psutil.Process(pid).cmdline())
    except (psutil.Error, OSError):
        return False


COVER = {"mjpeg": ".jpg", "png": ".png", "webp": ".webp", "bmp": ".bmp", "gif": ".gif"}


def details(folder: Path) -> dict:
    """The song's title, artist and cover art, read once from the file it was made from and kept in notebrook.json ("cover": a picture in the folder, or None).
    From the file's tags; for a video fetched from a link, from what the site said (yt-dlp, beside the file in songs/). Empty where nothing was found.
    What was read is kept as it is ("raw"); the title and artist shown are cleaned up from it each time (app/titles.py)."""
    m = meta(folder)
    if "raw" in m.get("details", {}):
        r = m["details"]["raw"]
        t, a = titles.shown(r["title"], r["artist"], r.get("channel", False)) if r["title"] else ("", r["artist"])
        return {**m["details"], "title": t, "artist": a}
    source = SONGS / m["source"] if m.get("source") else None
    src = next((p for p in (video_of(folder), source) if p and p.exists()), None)
    site = _read(SONGS / f"{m['source']}.json") if m.get("source") else None
    d = {"title": "", "artist": "", "cover": None}
    if src:
        try:
            info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream=index,codec_name:stream_disposition=attached_pic", "-of", "json", str(src)],
                                             capture_output=True, text=True, encoding="utf-8", check=False).stdout or "{}")
        except OSError:
            info = {}
        tags = {k.lower(): v.strip() for k, v in (info.get("format", {}).get("tags") or {}).items()}
        d["title"], d["artist"] = tags.get("title", ""), tags.get("artist") or tags.get("album_artist", "")
        pic = next((s for s in info.get("streams", []) if (s.get("disposition") or {}).get("attached_pic")), None)
        if pic:                                                       # cover art inside the file: copied out as it is
            out = folder / f"cover{COVER.get(pic.get('codec_name'), '.jpg')}"
            if not subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-map", f"0:{pic['index']}", "-c", "copy", "-frames:v", "1", str(out)], check=False).returncode and out.exists():
                d["cover"] = out.name
    if site:
        d["title"], d["artist"] = site.get("title") or d["title"], site.get("artist") or d["artist"]
    d["raw"] = {"title": d["title"], "artist": d["artist"], "channel": bool(site and site.get("channel"))}   # a video's uploader can be a label or a fan
    if src or site:                                                   # kept once something could be read; a song whose file is gone is asked again later
        set_meta(folder, details=d)
    t, a = titles.shown(d["title"], d["artist"], d["raw"]["channel"]) if d["title"] else ("", d["artist"])
    return {**d, "title": t, "artist": a}


def made(folder: Path, model: str) -> bool:
    """The model's files are all there: its sheets are the run's last step."""
    return (folder / "midi" / ("stem_aux" if model == "omega" else "") / "score" / "timing.json").exists()


def spare_file(folder: Path, model: str, bad_split: bool) -> Path:
    return folder / "midi" / ("stem_aux" if model == "omega" else "") / "vocals" / f"vocals_{'lead' if bad_split else 'backing'}_aux_game_medium.mid"


def extras(folder: Path, active: str | None = None) -> dict:
    """What else this song has or is making: each model ("in use", "ready", "making", "failed", "missing") and the spare ("made", "making", "failed", "none",
    or "impossible" when no backing was heard), for the song menu and the vocals' details."""
    m, s = meta(folder), status(folder)
    use, failed = m.get("model", "theta"), m.get("failed")
    making = active or (m.get("making") if s["state"] == "running" else None)     # active: what this server just started (notebrook.json, progress.json may lag behind)
    def model(x):
        if making == x:
            return "making"
        if made(folder, x):
            return "in use" if x == use else "ready"
        return "failed" if failed == x else "missing"
    log = _read(folder / "midi" / ("stem_aux" if use == "omega" else "") / "vocals" / "clean_log.json") or {}
    bad = bool(log.get("bad_split"))
    if making == "spare":
        spare = "making"
    elif spare_file(folder, use, bad).exists():
        spare = "made"
    elif log and "backing" not in log.get("parts", {}) and not bad:
        spare = "impossible"                                     # no backing heard: nothing for the spare to hear
    else:
        spare = "failed" if failed == "spare" else "none"
    lyr = _read(folder / "lyrics" / "lyrics.json")
    lyrics = "making" if making == "lyrics" else "made" if lyr else "failed" if failed == "lyrics" else "none"
    return {"models": {x: model(x) for x in ("theta", "omega")}, "spare": spare, "spare_part": "lead" if bad else "backing",
            "lyrics": lyrics, "lyrics_source": (lyr or {}).get("source"),
            "making": making, "making_percent": s["percent"] if making else None}          # not "percent": that is the song's own run, beside it in state()


def weight(step: str) -> int:
    return WEIGHT.get(step, 75) if "," not in step else 75          # "bass,piano,guitar": one process


_shown = {}                                                          # folder -> (the run's start, the highest percent shown)


def forward(folder: Path, run, percent: int) -> int:
    """The percent to show: within a run it never goes back."""
    before = _shown.get(folder, (None, 0))
    if before[0] == run:
        percent = max(percent, before[1])
    _shown[folder] = run, percent
    return percent


def status(folder: Path) -> dict:
    """The run's state for the screen: done, running, failed or stopped; its share done (0-100), what it is doing, the parts ready."""
    p = _read(folder / "progress.json")
    if not p:                                                          # not there yet, or being rewritten this moment
        return {"state": "running", "percent": _shown.get(folder, (None, 0))[1], "step": SAY["separate"], "parts": []}
    state = p.get("state", "running")
    if state == "running" and not _alive(p.get("pid")):
        state = "stopped"                                          # killed outright: it can't mark itself
    steps = p.get("steps", [])
    total = sum(weight(s["step"]) for s in steps) or 1
    done = sum(weight(s["step"]) for s in steps if s["state"] in ("done", "skipped", "failed"))
    running = [s for s in steps if s["state"] == "running"]
    now = None if not running else running[0] if len(running) < 2 else next((s for s in running if s["step"] != "vocals"), running[0])   # the split runs beside tempo, drums and flags
    if now and state == "running" and now["step"] == "separate":      # it counts its own work: right on a slow graphics card too
        done += (_read(folder / "separating.json") or {}).get("share", 0) * weight("separate")
    elif now and state == "running":
        try:
            since = (datetime.now().astimezone() - datetime.fromisoformat(p["updated"])).total_seconds()
        except (KeyError, ValueError):
            since = 0
        done += min(0.9, since / weight(now["step"])) * weight(now["step"])
    parts = [x for s in steps if s["state"] == "done" for x in s.get("parts", [])]
    if any(s["step"] == "score" and s["state"] == "done" for s in steps) or state == "done":
        parts = ["vocals", "drums", "bass", "guitar", "piano", "other"]
    failed = next((s["step"] for s in steps if s["state"] == "failed"), None)
    return {"state": state, "percent": forward(folder, p.get("started"), 100 if state == "done" else round(100 * done / total)), "step": SAY.get((now or {}).get("step", "").split(",")[0], "Writing bass, guitar and piano") if now else "",
            "parts": parts, "failed": SAY.get((failed or "").split(",")[0], "Writing bass, guitar and piano") if failed else None}


class Busy(Exception):
    """Another song is being made: its title."""


class Library:
    def __init__(self):
        self.jobs, self.lock, self.n = [], threading.Lock(), 0    # every run this server started, so a page can follow it from its id

    # -- what is there --------------------------------------------------------------------------------------------------------------------------------------
    def folders(self) -> list[Path]:
        return sorted((p for p in RESULTS.glob("????-??-??_????_*") if (p / "stems").is_dir() or (p / "progress.json").exists()), reverse=True)

    def songs(self) -> list[dict]:
        out = []
        with self.lock:
            for j in self.jobs:
                if j["state"] == "running" and j.get("folder") is None:   # started, its folder not written yet
                    out.append({"id": j["id"], "title": j["title"], "state": "running", "percent": 0, "step": SAY["separate"], "parts": [], "model": j["model"]})
        for f in self.folders():
            m = meta(f)
            if m.get("replaced"):
                continue
            s, d = status(f), details(f)
            if made(f, m.get("model", "theta")):                     # a finished song stays open while it makes its other model or its spare
                s = {**s, "state": "done", "percent": 100, "making": self.active(f) or (m.get("making") if s["state"] == "running" else None)}
            out.append({"id": f.name, "title": d["title"] or song_name(f), "artist": d["artist"], "model": m.get("model", "theta"), "video": bool(video_of(f)) or bool(m.get("video")),
                        "made": f.name[:10], **s})
        return out

    def busy(self) -> str | None:
        """The title of the song being made, by this server or from the command line; None if the GPU is free for one."""
        with self.lock:
            job = next((j for j in self.jobs if j["state"] == "running"), None)
        if job:
            return job["title"]
        return next((song_name(f) for f in self.folders() if status(f)["state"] == "running"), None)

    def active(self, folder: Path) -> str | None:
        """What a run this server started for the folder is making ("song", "omega", "theta", "spare"), while it goes on."""
        with self.lock:
            return next((j.get("kind", "song") for j in self.jobs if j["state"] == "running" and j.get("folder") == folder), None)

    def running_here(self, folder: Path) -> bool:
        return bool(self.active(folder)) or status(folder)["state"] == "running"

    def find(self, sid: str):
        """A job id or a folder name -> (job or None, folder or None)."""
        with self.lock:
            job = next((j for j in self.jobs if j["id"] == sid), None)
        if job:
            return job, job.get("folder")
        f = RESULTS / sid
        return None, (f if sid and "/" not in sid and "\\" not in sid and ".." not in sid and f.is_dir() else None)

    def state(self, sid: str) -> dict | None:
        job, folder = self.find(sid)
        if not folder:
            return {"state": "running", "percent": 0, "step": SAY["separate"], "parts": [], "title": job["title"], "folder": None} if job else None
        s, use = status(folder), meta(folder).get("model", "theta")
        if made(folder, use):
            s = {**s, "state": "done", "percent": 100}
        d = details(folder)
        return {**s, "title": d["title"] or song_name(folder), "artist": d["artist"], "folder": folder.name, "model": use, **extras(folder, self.active(folder))}

    # -- adding a song --------------------------------------------------------------------------------------------------------------------------------------
    def add(self, file: Path, model: str) -> str:
        return self._start({"title": file.stem, "file": file, "model": model, "cmd": [str(file)] + (["--stems", "aux"] if model == "omega" else [])})

    def make(self, folder: Path, what: str) -> str:
        """The other model (theta, omega), or the spare vocal part of the model in use, for a song that is already made."""
        m = meta(folder)
        use = m.get("model", "theta")
        cmd = {"omega": [str(folder), "--stems", "aux"],
               "theta": [str(folder), "--steps", "flags,bass,piano,guitar,vocals,other,score"],             # tempo and drums are the same for both
               "spare": [str(folder), "--steps", "spare,score"] + (["--stems", "aux"] if use == "omega" else [])}[what]   # its sheet is written with the others
        return self._start({"title": song_name(folder), "file": None, "model": use, "folder": folder, "kind": what, "cmd": cmd})

    def lyrics(self, folder: Path, source: str, text: str | None = None, entry: int | None = None) -> str:
        """Times lyrics for a finished song: a text (source: tags, lrclib, pasted) or Auto transcribe (source "transcribed", no text), on the model in use's vocal stem.
        A run like the spare: one at a time, the song stays playable."""
        use = meta(folder).get("model", "theta")
        what = "transcribe"
        if text is not None:
            what = folder / "lyrics" / "_given.txt"
            what.parent.mkdir(exist_ok=True)
            what.write_text(text, encoding="utf-8")
        cmd = [str(folder), "--steps", "lyrics", "--lyrics", str(what)] + (["--lyrics-source", source] if text is not None else []) \
            + (["--lyrics-id", str(entry)] if entry else []) + (["--stems", "aux"] if use == "omega" else [])
        return self._start({"title": song_name(folder), "file": None, "model": use, "folder": folder, "kind": "lyrics", "cmd": cmd})

    def delete(self, folder: Path) -> list[str]:
        """Removes the song: its results folder, and the copy of its file the app keeps in songs/ (with the .wav run.py made from it). Not while it is being made.
        Returns what could not be removed (a file another program holds open)."""
        if self.running_here(folder):
            raise Busy(song_name(folder))
        source, left = meta(folder).get("source"), []
        shutil.rmtree(folder, onerror=lambda f, p, e: left.append(p))
        if source:                                                     # added through the app; a song made from the command line keeps its file
            for p in (SONGS / source, SONGS / f"{source}.json", SONGS / f"{Path(source).stem}.wav", SONGS / f"{Path(source).stem}_44100.wav"):
                if p.exists() and not any(meta(f).get("source") == source for f in self.folders()):
                    try:
                        p.unlink()
                    except OSError:
                        left.append(str(p))
        return left

    def use(self, folder: Path, model: str):
        if not made(folder, model):
            raise FileNotFoundError(f"{model} is not made")
        set_meta(folder, model=model)

    def _start(self, job) -> str:
        """Starts the run at once, or raises Busy."""
        title = self.busy()
        if title:
            raise Busy(title)
        with self.lock:
            self.n += 1
            job |= {"id": f"job-{int(time.time())}-{self.n}", "state": "running"}
            self.jobs.append(job)
        threading.Thread(target=self._go, args=(job,), daemon=True).start()
        return job["id"]

    def retry(self, folder: Path) -> str:
        """Again from the first step that didn't finish; from the file if the song was never taken apart."""
        p, m = _read(folder / "progress.json") or {}, meta(folder)
        steps = p.get("steps", [])
        separated = any(s["step"] == "separate" and s["state"] == "done" for s in steps) or not any(s["step"] == "separate" for s in steps)
        source = SONGS / m["source"] if m.get("source") else None
        if not separated:
            if not source or not source.exists():
                raise FileNotFoundError("the song's file is gone")
            sid = self.add(source, m.get("model", "theta"))
            set_meta(folder, replaced=True)
            return sid
        todo, seen = [], False
        for s in steps:
            seen = seen or s["state"] != "done"
            if seen:
                todo += s["step"].split(",")
        return self._start({"title": song_name(folder), "file": source, "model": m.get("model", "theta"), "folder": folder,
                            "cmd": [str(folder)] + (["--stems", "aux"] if m.get("model") == "omega" else []) + (["--steps", ",".join(todo)] if todo else [])})

    # -- the run ----------------------------------------------------------------------------------------------------------------------------------------------
    def command(self, job) -> list[str]:
        return [sys.executable, str(ROOT / "run.py"), *job["cmd"]]

    def _go(self, job):
        try:
            self._run(job)
        except Exception as e:  # noqa: BLE001 - the screen shows the folder's own state; this is only for the console
            print(f"Notebrook: {job['title']}: {e}", flush=True)
        with self.lock:
            job["state"] = "finished"

    def _run(self, job):
        log = RESULTS / f"{job['id']}.log"
        RESULTS.mkdir(exist_ok=True)
        with open(log, "w", encoding="utf-8") as out:
            proc = subprocess.Popen(self.command(job), cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
            pids = {proc.pid}

            def mine():
                # run.py writes progress.json, with its pid, in its first second. On Windows the environment's python.exe is a launcher that starts the real
                # interpreter as a child, so the pid written is a child's
                try:
                    pids.update(c.pid for c in psutil.Process(proc.pid).children(recursive=True))
                except psutil.Error:
                    pass
                return next((f for f in self.folders() if (_read(f / "progress.json") or {}).get("pid") in pids), None)
            while job.get("folder") is None and proc.poll() is None:
                job["folder"] = mine()
                time.sleep(0.3)
            if job.get("folder") is None:
                job["folder"] = mine()
            folder = job["folder"]
            if folder and job.get("file") and not meta(folder).get("source"):
                set_meta(folder, model=job["model"], source=job["file"].name)
            if folder and job.get("kind"):
                set_meta(folder, making=job["kind"], failed=None)
            proc.wait()
            if folder and job.get("kind"):
                set_meta(folder, making=None, failed=job["kind"] if proc.returncode else None)
        if folder:
            log.replace(folder / ("run.log" if not (folder / "run.log").exists() else f"run_{job['id']}.log"))
            src = job.get("file")
            if proc.returncode == 0 and src and src.suffix.lower() in VIDEO and src.exists() and not video_of(folder):
                src.replace(folder / f"video{src.suffix.lower()}")             # the video stays with its song
                set_meta(folder, video=f"video{src.suffix.lower()}")
