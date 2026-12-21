"""Songs from a video link: yt-dlp fetches the video into songs/, and the song is then made like a dropped file.

What is fetched: an MP4 of at most 1080p whose picture the browser can show (H.264), with the best sound the site has (the separation gains from it); one video, never a
playlist. The file is named after the video's title, with a number if that name was used before (library.free_name). One fetch at a time.
"""
import json
import threading
import time
from pathlib import Path

from app import library

FORMAT = "bv*[vcodec^=avc1][height<=1080]+ba/b[ext=mp4][height<=1080]/bv*[height<=1080]+ba/b"


class Fetcher:
    def __init__(self):
        self.jobs, self.lock, self.n = {}, threading.Lock(), 0

    def start(self, url: str) -> str:
        if not url.startswith(("http://", "https://")):
            raise ValueError("That isn't a link.")
        with self.lock:
            if any(j["state"] == "running" for j in self.jobs.values()):
                raise RuntimeError("Another video is being fetched.")
            self.n += 1
            job = {"id": f"fetch-{int(time.time())}-{self.n}", "url": url, "state": "running", "percent": 0, "title": None, "file": None, "error": None}
            self.jobs[job["id"]] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job["id"]

    def get(self, fid: str) -> dict | None:
        with self.lock:
            j = self.jobs.get(fid)
            return dict(j) if j else None

    def _run(self, job):
        import yt_dlp
        from yt_dlp.utils import sanitize_filename
        library.SONGS.mkdir(exist_ok=True)
        tmp = library.SONGS / f"_{job['id']}"
        parts = {}

        def hook(d):                                          # the video and the sound come as two downloads: the share of both together
            if d["status"] in ("downloading", "finished"):
                total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                parts[d.get("filename")] = (d.get("downloaded_bytes") or total, total)
                done, whole = sum(a for a, _ in parts.values()), sum(b for _, b in parts.values())
                job["percent"] = min(99, round(100 * done / whole)) if whole else 0
                info = d.get("info_dict") or {}
                job["title"] = job["title"] or info.get("track") or info.get("title")

        opts = {"format": FORMAT, "merge_output_format": "mp4", "outtmpl": str(tmp) + ".%(ext)s", "noplaylist": True, "quiet": True, "no_warnings": True,
                "noprogress": True, "progress_hooks": [hook]}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(job["url"], download=True)
            got = next((p for p in library.SONGS.glob(f"_{job['id']}.*") if p.suffix.lower() in library.VIDEO + library.AUDIO), None)
            if not got:
                raise RuntimeError("nothing was fetched")
            title = sanitize_filename(info.get("track") or info.get("title") or "video").strip(" .") or "video"
            name = library.free_name(title[:120] + got.suffix.lower())
            got.replace(library.SONGS / name)
            artist = info.get("artist") or info.get("creator")
            site = {"title": info.get("track") or info.get("title") or "", "artist": artist or info.get("uploader") or "", "channel": not artist}   # channel: the artist is only the uploader's name
            (library.SONGS / f"{name}.json").write_text(json.dumps(site), encoding="utf-8")       # the title and artist the site gives, read when the song is made
            job.update(state="done", percent=100, file=name, title=Path(name).stem)
        except Exception as e:  # noqa: BLE001 - yt-dlp's own message is the best explanation there is
            msg = str(e).replace("ERROR: ", "").strip()
            job.update(state="failed", error=msg.splitlines()[0][:200] if msg else "it could not be fetched")
            for p in library.SONGS.glob(f"_{job['id']}*"):
                p.unlink(missing_ok=True)
