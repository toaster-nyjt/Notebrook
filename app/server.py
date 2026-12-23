"""Notebrook's local server: the library and making a new song (one at a time), and for each song the practice screen, its facts, the sound of all its tracks a few
seconds at a time, its sheets, notes, video and downloads.

    .venv/Scripts/python -m app.server [--port 8770]          # then open http://127.0.0.1:8770/

Listens on this computer only (127.0.0.1), and answers only its own pages: a request from another site open in the browser (its Origin), or through another name for this address
(its Host, as in DNS rebinding), is refused, so no website can start a fetch, a song or a deletion. The browser is told to store nothing, so a changed page is seen at once.
The tracks: lead and backing vocals (the split), drums, bass, guitar, piano, other (the stem default). The leftovers that fit no stem (unassigned.wav) are left out on purpose.
/api/pcm sends the tracks as 32-bit floats, channel after channel (left, right of each track), so the page never holds the whole song.
"""
import argparse
import json
import re
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import install
from app import VERSION, fetch, library
from app import lyrics as finder
from app.facts import PARTS, Facts
from pipeline.score import lyrics as score_lyrics
from pipeline.song import THIRD_PARTY, Song

STATIC = Path(__file__).resolve().parent / "static"
TRACKS = (("lead", "Lead vocals"), ("backing", "Backing vocals"), ("drums", "Drums"), ("bass", "Bass"), ("guitar", "Guitar"), ("piano", "Piano"), ("other", "Others"))
MAX_FRAMES = 44100 * 20
WAVE_BINS = 1000


class Tracks:
    """The song's track files, kept open; one reader at a time per file."""

    def __init__(self, song: Song):
        split = song.made_split()
        where = {"lead": split / "lead.wav", "backing": split / "backing.wav"}
        if not where["lead"].exists():          # no vocals heard: nothing was split; the lead plays the vocal stem, the backing is silent
            where = {"lead": song.stem_dir / "vocals.wav", "backing": None}
        self.paths = {k: where.get(k, song.stem_dir / f"{k}.wav") for k, _ in TRACKS}
        self.files = [sf.SoundFile(str(self.paths[k])) if self.paths[k] else None for k, _ in TRACKS]
        self.rate = next(f for f in self.files if f).samplerate
        self.frames = min(f.frames for f in self.files if f)
        self.lock = threading.Lock()
        self.waves = {}

    def close(self):
        with self.lock:
            for f in self.files:
                if f:
                    f.close()

    def read(self, start: int, frames: int) -> bytes:
        start, frames = max(0, start), max(0, min(frames, MAX_FRAMES, self.frames - max(0, start)))
        out = []
        with self.lock:
            for f in self.files:
                if f is None:
                    out += [np.zeros(frames, np.float32)] * 2
                    continue
                f.seek(start)
                x = f.read(frames, dtype="float32", always_2d=True)
                x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
                out += [x[:, 0], x[:, 1]]
        return np.concatenate(out).astype("<f4").tobytes()

    def wave(self, track: str) -> list:
        """The track's loudness in WAVE_BINS equal pieces of the song, 0-1 against its own loudest piece (RMS, then a power of 0.6 so quiet playing stays visible)."""
        if track not in self.waves:
            step = -(-self.frames // WAVE_BINS)
            rms = np.zeros(WAVE_BINS)
            if not self.paths[track]:
                self.waves[track] = rms.tolist()
                return self.waves[track]
            with sf.SoundFile(str(self.paths[track])) as f:
                for i, block in enumerate(f.blocks(blocksize=step, dtype="float32", always_2d=True, frames=self.frames)):
                    if i < WAVE_BINS:
                        rms[i] = np.sqrt(np.mean(block.mean(1) ** 2)) if len(block) else 0
            top = rms.max()
            self.waves[track] = [round(float(v), 3) for v in ((rms / top) ** 0.6 if top > 1e-7 else rms)]
        return self.waves[track]


def detune(song: Song) -> float:
    """The song's distance from standard tuning in cents, as the transcriptions measured it."""
    for name in ("bass_log.json", "piano_log.json", "guitar_log.json", "other_log.json"):
        p = song.out_dir / name
        if p.exists():
            return float(json.loads(p.read_text(encoding="utf-8")).get("daw_detune_cents", 0))
    return 0.0


def stamp(folder: Path):
    """Changes with every run in the folder (each rewrites progress.json) and with a switch of model."""
    p = folder / "progress.json"
    return (p.stat().st_mtime if p.exists() else 0, library.model_of(library.meta(folder)))


class View:
    """One finished song, opened: its tracks, facts and files, from the stem set its model made (river: the stem default, canal: stem aux)."""

    def __init__(self, folder: Path):
        m = library.meta(folder)
        self.model = library.model_of(m)
        self.stamp = stamp(folder)
        self.song = Song(str(folder), "aux" if self.model == "canal" else "default")
        self.tracks = Tracks(self.song)
        self.facts = Facts(self.song, self.tracks.frames / self.tracks.rate)
        self.parts = self.facts.parts()
        self.counts = {k: {kind: len([f for f in self.facts.files(k, kind, self.parts) if kind == "sheet" or f[0].exists()]) for kind in ("sound", "midi", "sheet")} for k in PARTS}
        self.video = library.video_of(folder)                     # the file (also for the lyrics); shown as a video only if its picture moves
        self.moving = bool(self.video) and not library.still(folder)
        self.details = library.details(folder)
        self.pdf_lock = threading.Lock()


def make() -> FastAPI:
    lib, fetcher, views, views_lock = library.Library(), fetch.Fetcher(), {}, threading.Lock()
    app = FastAPI()

    @app.middleware("http")
    async def no_store(request: Request, call_next):
        host, origin = request.headers.get("host", ""), request.headers.get("origin")
        if host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost") or (origin is not None and origin != f"http://{host}"):
            return Response("Notebrook answers only its own pages", status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    def view(sid: str) -> View:
        """A song made with its model in use; it stays open while the song makes its other model or its spare, and is read again once that is done."""
        _, folder = lib.find(sid)
        if not folder or not library.made(folder, library.model_of(library.meta(folder))):
            raise HTTPException(404, "not a finished song")
        with views_lock:
            v = views.get(folder.name)
            if v is None or (v.stamp != stamp(folder) and not lib.running_here(folder)):
                views[folder.name] = v = View(folder)
            return v

    # -- pages --------------------------------------------------------------------------------------------------------------------------------------------------
    @app.get("/")
    def library_page():
        return FileResponse(STATIC / "library.html")

    @app.get("/song/{sid}")
    def song_page(sid: str):
        return FileResponse(STATIC / "index.html")

    @app.get("/words.js")
    def words_js():                                          # lyrics under the bars fitted to the drawn sheet; the PDFs use it too
        return FileResponse(Path(score_lyrics.__file__).with_name("words.js"), media_type="text/javascript")

    # -- the library, making a song ---------------------------------------------------------------------------------------------------------------------------------
    @app.get("/api/songs")
    def songs():
        return JSONResponse(lib.songs())

    @app.post("/api/upload")
    async def upload(request: Request, name: str):
        """The file itself as the request's body; kept in songs/ (run.py converts it there) under its own name, or with a number if that name is taken."""
        clean = Path(name).name
        if not clean or Path(clean).suffix.lower() not in library.VIDEO + library.AUDIO:
            raise HTTPException(400, "Notebrook takes sound files (mp3, wav, flac …) and videos (mp4, webm, mov …)")
        library.SONGS.mkdir(exist_ok=True)
        clean = library.free_name(clean)
        part = library.SONGS / (clean + ".part")
        with open(part, "wb") as f:  # noqa: ASYNC230 - one song at a time, on this computer
            async for chunk in request.stream():
                f.write(chunk)
        part.replace(library.SONGS / clean)
        return JSONResponse({"file": clean, "title": Path(clean).stem})

    @app.post("/api/fetch")
    def fetch_link(url: str):
        """A song from a video link (yt-dlp); then made like a dropped file."""
        try:
            return JSONResponse({"id": fetcher.start(url.strip())})
        except ValueError as e:
            raise HTTPException(400, str(e))
        except RuntimeError as e:
            raise HTTPException(409, str(e))

    @app.get("/api/fetch/{fid}")
    def fetch_state(fid: str):
        j = fetcher.get(fid)
        if not j:
            raise HTTPException(404)
        return JSONResponse(j)

    @app.get("/api/busy")
    def busy():
        return JSONResponse({"busy": lib.busy()})

    @app.post("/api/make")
    def make_song(file: str, model: str = "river"):
        p = library.SONGS / Path(file).name
        if not p.is_file() or model not in ("river", "canal"):
            raise HTTPException(400)
        try:
            return JSONResponse({"id": lib.add(p, model)})
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})

    @app.post("/api/retry/{sid}")
    def retry(sid: str):
        _, folder = lib.find(sid)
        if not folder:
            raise HTTPException(404)
        try:
            return JSONResponse({"id": lib.retry(folder)})
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})
        except FileNotFoundError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/s/{sid}/make")
    def make_more(sid: str, what: str):
        """The other model or the spare, for a finished song."""
        _, folder = lib.find(sid)
        if not folder or what not in ("river", "canal", "spare"):
            raise HTTPException(400)
        try:
            return JSONResponse({"id": lib.make(folder, what)})
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})

    @app.delete("/api/s/{sid}")
    def delete(sid: str):
        """The song and its files, from the library's delete button (it asks first)."""
        _, folder = lib.find(sid)
        if not folder:
            raise HTTPException(404)
        with views_lock:
            v = views.pop(folder.name, None)
            if v:
                v.tracks.close()                                      # Windows can't delete a file that is open
        try:
            left = lib.delete(folder)
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})
        return JSONResponse({"left": left})

    @app.post("/api/s/{sid}/use")
    def use(sid: str, model: str):
        _, folder = lib.find(sid)
        if not folder or model not in ("river", "canal"):
            raise HTTPException(400)
        try:
            lib.use(folder, model)
        except FileNotFoundError as e:
            raise HTTPException(409, str(e))
        return JSONResponse({"model": model})

    @app.get("/api/s/{sid}/state")
    def state(sid: str):
        s = lib.state(sid)
        if s is None:
            raise HTTPException(404)
        return JSONResponse(s)

    # -- lyrics: finding them (app/lyrics.py) and timing them (the lyrics step) -------------------------------------------------------------------------------------
    def lyric_song(sid: str):
        """(the song's mix, its own file if the app has it, what the site said if it came from a video link)."""
        v = view(sid)
        m = library.meta(v.song.folder)
        file = library.SONGS / m["source"] if m.get("source") and (library.SONGS / m["source"]).exists() else v.video
        site = (library.SONGS / f"{m['source']}.json").exists() if m.get("source") else False
        return v, v.song.mix, file, (v.details.get("raw") if site else None)

    def online(call):
        try:
            return call()
        except finder.AcoustIDError as e:
            raise HTTPException(429 if e.code == 14 else 502, {"acoustid": str(e), "code": e.code})
        except OSError as e:                                   # no connection, or the site is down
            raise HTTPException(502, {"offline": str(e)})

    def start_lyrics(folder, source, text=None, entry=None):
        try:
            return JSONResponse({"id": lib.lyrics(folder, source, text, entry)})
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})

    @app.get("/api/acoustid")
    def acoustid():
        """connected, declined (Search manually was chosen: not offered again), or ask."""
        return JSONResponse({"state": finder.acoustid_state()})

    @app.post("/api/acoustid/link")
    def acoustid_link():
        """AcoustID's sign-in link for this person: {url, code, expires}; then GET it every few seconds until approved."""
        return JSONResponse(online(finder.link_start))

    @app.get("/api/acoustid/link")
    def acoustid_link_state():
        return JSONResponse({"state": online(finder.link_status)})

    @app.post("/api/acoustid/decline")
    def acoustid_decline():
        finder.decline()
        return JSONResponse({"state": "declined"})

    @app.post("/api/s/{sid}/lyrics/find")
    def lyrics_find(sid: str):
        """Find lyrics: the next page (app/lyrics.py, find). The file's own lyrics are timed at once."""
        v, mix, file, video = lyric_song(sid)
        out = online(lambda: finder.find(mix, file, video))
        if out["page"] == "tags":
            job = start_lyrics(v.song.folder, "tags", out["text"])
            first = [x.strip() for x in out["text"].splitlines() if x.strip()][:3]
            return JSONResponse({"page": "tags", "preview": first, **json.loads(job.body)})
        return JSONResponse(out)

    @app.get("/api/s/{sid}/lyrics/search")
    def lyrics_search(sid: str, title: str, artist: str = ""):
        """The results page for a title and artist (typed, or changed in its search bar)."""
        _, mix, _, _ = lyric_song(sid)
        _, _, a, e = finder.sound(mix)
        return JSONResponse(online(lambda: finder.results(title, artist, e - a)))

    @app.post("/api/s/{sid}/lyrics/make")
    async def lyrics_make(sid: str, request: Request, entry: int | None = None, transcribe: bool = False):
        """Times lyrics: an LRCLIB entry (entry=), Auto transcribe (transcribe=true), or pasted lyrics (the body: {"text": ...})."""
        need_addon()
        v = view(sid)
        if entry:
            return start_lyrics(v.song.folder, "lrclib", online(lambda: finder.entry_text(entry)), entry)
        if transcribe:
            return start_lyrics(v.song.folder, "transcribed")
        text = (await request.json()).get("text", "")
        if not text.strip():
            raise HTTPException(400, "no lyrics given")
        return start_lyrics(v.song.folder, "pasted", text)

    @app.post("/api/s/{sid}/lyrics/retry")
    def lyrics_retry(sid: str):
        """"Try again" after a failed timing: the same lyrics, or Auto transcribe, again."""
        need_addon()
        try:
            return JSONResponse({"id": lib.retry_lyrics(view(sid).song.folder)})
        except library.Busy as e:
            raise HTTPException(409, {"busy": str(e)})
        except FileNotFoundError as e:
            raise HTTPException(409, str(e))

    @app.post("/api/s/{sid}/lyrics/forget")
    def lyrics_forget(sid: str):
        """"Choose other lyrics" after a failed timing: the failure is no longer shown."""
        lib.forget_lyrics_failure(view(sid).song.folder)
        return JSONResponse(lib.state(sid))

    driver = install.driver()                                    # asked once: it doesn't change while the app runs

    def addon() -> str:
        """The lyrics add-on: ready; driver (the graphics driver is too old for it: whether chosen or not, it can't be added); missing (not chosen); next (chosen since:
        set up at the next start)."""
        try:
            made = json.loads(install.STAMP.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            made = {}
        if made.get("lyrics_ready") or ("lyrics_ready" not in made and install.lyrics_ready()):
            return "ready"
        if driver < install.config()["lyrics"]["driver"]:
            return "driver"
        return "next" if install.lyrics_chosen() else "missing"

    def need_addon():
        if addon() != "ready":
            raise HTTPException(409, "Lyrics aren't installed")

    @app.get("/api/settings")
    def get_settings():
        return JSONResponse({**library.settings(), "lyrics_addon": addon(), "lyrics_driver": install.config()["lyrics"]["driver"]})

    @app.get("/api/about")
    def about():
        """The library's menu: the version, and the lyrics add-on's state."""
        return JSONResponse({"version": VERSION, "lyrics_addon": addon(), "lyrics_driver": install.config()["lyrics"]["driver"]})

    @app.post("/api/addon/lyrics")
    def choose_lyrics():
        """"Add lyrics" without the add-on: chosen from now on; the next start opens the setup page, which fetches it. Not with a driver too old for it."""
        if addon() != "driver":
            install.choose_lyrics(True)
        return JSONResponse({"lyrics_addon": addon()})

    @app.post("/api/settings")
    async def set_settings(request: Request):
        return JSONResponse(library.save_settings(**(await request.json())))

    @app.get("/api/s/{sid}/lyrics")
    def lyrics_file(sid: str):
        f = view(sid).song.folder / "lyrics" / "lyrics.json"
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="application/json")

    # -- one finished song ------------------------------------------------------------------------------------------------------------------------------------------
    @app.get("/api/s/{sid}/song")
    def about(sid: str):
        v = view(sid)
        return JSONResponse({"id": v.song.folder.name, "name": v.song.name, "title": v.details["title"] or v.song.name, "artist": v.details["artist"], "cover": bool(v.details["cover"]), "model": v.model, "rate": v.tracks.rate, "seconds": v.tracks.frames / v.tracks.rate, "cents": round(detune(v.song)),
                             "tracks": [{"id": k, "name": n} for k, n in TRACKS], "video": v.moving, **v.facts.summary(), "parts": v.parts, "downloads": v.counts})

    @app.get("/api/s/{sid}/notes")
    def notes(sid: str):
        return JSONResponse(view(sid).facts.notes)

    @app.get("/api/s/{sid}/wave")
    def wave(sid: str, track: str):
        v = view(sid)
        if track not in v.tracks.paths:
            raise HTTPException(404)
        return JSONResponse(v.tracks.wave(track))

    @app.get("/api/s/{sid}/pcm")
    def pcm(sid: str, start: int = Query(0, ge=0), frames: int = Query(..., gt=0)):
        return Response(view(sid).tracks.read(start, frames), media_type="application/octet-stream")

    @app.get("/api/s/{sid}/score/{name}")
    def sheet(sid: str, name: str, lyrics: bool = False):
        """A sheet; with lyrics=true the same sheet with the song's lyrics under its bars (pipeline/score/lyrics.py), when the song has lyrics."""
        v = view(sid)
        p = v.facts.score / name
        if not re.fullmatch(r"[\w\-]+\.(musicxml|json)", name) or not p.is_file():
            raise HTTPException(404)
        words = v.song.folder / "lyrics" / "lyrics.json"
        if lyrics and name.endswith(".musicxml") and words.exists():
            with v.pdf_lock:
                p = score_lyrics.write(v.facts.score, words, [name.removesuffix(".musicxml")]) / name
        return FileResponse(p)

    @app.get("/api/s/{sid}/cover")
    def cover(sid: str):
        v = view(sid)
        if not v.details["cover"] or not (v.song.folder / v.details["cover"]).exists():
            raise HTTPException(404)
        return FileResponse(v.song.folder / v.details["cover"])

    @app.get("/api/s/{sid}/video")
    def film(sid: str):
        v = view(sid)
        if not v.video:
            raise HTTPException(404)
        return FileResponse(v.video)

    @app.get("/api/s/{sid}/download")
    def download(sid: str, background: BackgroundTasks, pick: str = "", sheets: str = "pdf", lyrics: bool = False):
        """pick = part.kind,... (kind: sound, midi, sheet). One file as it is, several as one ZIP. lyrics: the sheets with the song's lyrics under their bars."""
        v = view(sid)
        facts = v.facts
        words = v.song.folder / "lyrics" / "lyrics.json"
        lyrics = lyrics and words.exists()
        wanted = [x.split(".") for x in pick.split(",") if x]
        if not wanted or any(len(w) != 2 or w[0] not in PARTS or w[1] not in ("sound", "midi", "sheet") for w in wanted):
            raise HTTPException(400)
        files = []
        for part, kind in wanted:
            found = facts.files(part, kind, v.parts)
            if kind == "sheet":
                folder = facts.score
                if lyrics:
                    with v.pdf_lock:
                        folder = score_lyrics.write(facts.score, words, [stem for stem, _ in found])
                if sheets == "pdf":
                    missing = [stem for stem, _ in found if not (folder / f"{stem}.pdf").exists()]
                    if missing:
                        from pipeline.score import pdf
                        with v.pdf_lock:
                            failed = pdf.write(folder, missing)
                        if failed:
                            raise HTTPException(500, "PDF failed: " + ", ".join(failed))
                ext, extra = "pdf" if sheets == "pdf" else "musicxml", ", with lyrics" if lyrics else ""
                found = [(folder / f"{stem}.{ext}", f"{name}{extra}.{ext}") for stem, name in found]
            files += [(p, n) for p, n in found if p.exists()]
        if not files:
            raise HTTPException(404, "nothing to download")
        if len(files) == 1:
            return FileResponse(files[0][0], filename=files[0][1])
        tmp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)  # noqa: SIM115 - closed at once, deleted after sending
        tmp.close()
        with zipfile.ZipFile(tmp.name, "w") as z:
            for p, n in files:
                z.write(p, n, compress_type=zipfile.ZIP_STORED if p.suffix == ".wav" else zipfile.ZIP_DEFLATED)
        background.add_task(Path(tmp.name).unlink, missing_ok=True)
        return FileResponse(tmp.name, filename=f"{v.song.name} - Notebrook.zip")

    app.mount("/alphatab", StaticFiles(directory=THIRD_PARTY / "alphatab"), name="alphatab")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8770)
    args = ap.parse_args()
    print(f"http://127.0.0.1:{args.port}/", flush=True)
    uvicorn.run(make(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
