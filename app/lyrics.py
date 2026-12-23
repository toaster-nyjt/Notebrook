"""Finding a song's lyrics ("Find lyrics"). Whatever is found goes to the lyrics step (pipeline/lyrics), which tidies every text the same way before timing it.

  1. The song file's own lyrics (songs added from a file): its tags (mutagen: plain and timed lyrics; ffprobe as well). Anything left after tidying is used at once.
  2. AcoustID, once the person has connected it (its sign-in link: they approve once, Notebrook keeps the key they get in tools/acoustid.json, never in git). Declining
     ("Search manually") is remembered: AcoustID isn't offered again. The song's sound with the silence at both ends trimmed (more than 40 dB below its loudest moment) is
     fingerprinted with fpcalc; the fingerprint and that length are sent. Its best answer that names a recording, and of that answer's recordings the one closest in length,
     give the title and artist. No length check of our own: the results page shows what AcoustID thought.
  3. Not identified, and the song came from a video link: the video's title and artist (what the site said), cleaned up.
  4. Not identified, from a file: the person types the title and artist ("cannot identify"; with AcoustID declined, simply "which song is it", without Auto transcribe).
  5. LRCLIB (titles.queries): the title without "feat." parts with the whole artist, with the first artist, both as free text, the title alone, until one finds something.
     Only the title and artist are sent. The search bar shows the words as given: what a person typed stays as typed.
  6. The results: entries without lyrics left out (LRCLIB marks some sung songs instrumental too), identical tidied texts merged, then the same title ("feat." parts, capitals
     and punctuation aside) with an artist credited in both first, the same title next, the rest last; the closest in length first within each.
What leaves the computer: the fingerprint and the length to AcoustID, the title and artist to LRCLIB.
"""
import json
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from app import titles
from pipeline.lyrics.tidy import tidy
from pipeline.song import ROOT

ACOUSTID = "https://api.acoustid.org/v2"
ACOUSTID_APP_KEY = "FFRsq6xNRd"                # Notebrook's application key: AcoustID says to ship it with the application. Each person's own key is kept apart
LRCLIB = "https://lrclib.net/api"
AGENT = "Notebrook/0.1"
FPCALC = ROOT / "tools" / "fpcalc" / "fpcalc.exe"
SETTINGS = ROOT / "tools" / "acoustid.json"
SILENT_DB, BLOCK_S = -40.0, 0.05
PREVIEW_LINES = 6


class AcoustIDError(Exception):
    """AcoustID refused: .code is its error code (4 invalid key, 14 too many requests, 21 a user key is needed)."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


# -- the person's AcoustID setting ------------------------------------------------------------------------------------------------------------------------------------
def settings() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save(**more):
    SETTINGS.parent.mkdir(exist_ok=True)
    SETTINGS.write_text(json.dumps({**settings(), **more}, indent=1), encoding="utf-8")


def acoustid_state() -> str:
    """"connected", "declined", or "ask" (neither yet)."""
    s = settings()
    return "connected" if s.get("user_key") else "declined" if s.get("declined") else "ask"


def decline():
    """"Search manually": AcoustID isn't offered again."""
    _save(declined=True, pending=None)


def _post(url: str, data: dict, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, data=urllib.parse.urlencode(data).encode(), headers={"User-Agent": AGENT, "Acoustid-App-Key": ACOUSTID_APP_KEY, **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:                       # its refusals come as JSON with a code
        try:
            out = json.loads(e.read().decode("utf-8"))
        except ValueError:
            raise AcoustIDError(None, f"AcoustID answered {e.code}") from e
    if out.get("status") != "ok":
        err = out.get("error") or {}
        raise AcoustIDError(err.get("code"), err.get("message", "AcoustID refused"))
    return out


def link_start() -> dict:
    """AcoustID's sign-in link for this person: {url, code, expires}. The key it names starts working once they approve; link_status() follows it."""
    out = _post(f"{ACOUSTID}/user/request_link", {"format": "json"})["user"]
    _save(pending={"key": out["apikey"], **out["link"]})
    return out["link"]


def link_status() -> str:
    """pending, approved (the key is kept from now on), declined, expired, revoked, unknown; "none" without a link asked for."""
    p = settings().get("pending")
    if not p:
        return "connected" if settings().get("user_key") else "none"
    state = _post(f"{ACOUSTID}/user/link_status", {"format": "json"}, {"Acoustid-User-Key": p["key"]})["key"]["state"]
    if state == "approved":
        _save(user_key=p["key"], pending=None, declined=False)
    elif state != "pending":
        _save(pending=None)
    return state


# -- 1. the file's own lyrics -------------------------------------------------------------------------------------------------------------------------------------------
def tag_lyrics(path: Path) -> str | None:
    """The longest lyrics text in the file's tags: ID3 USLT and SYLT (timed; its lines joined), MP4 ©lyr, Vorbis and APE LYRICS / UNSYNCEDLYRICS; else what ffprobe calls lyrics."""
    found = []
    try:
        import mutagen
        f = mutagen.File(str(path))
        tags = getattr(f, "tags", None) or {}
        for key in list(tags.keys()):
            v = tags[key]
            k = key.lower()
            if k.startswith("uslt"):
                found.append(str(v.text))
            elif k.startswith("sylt"):
                found.append("\n".join(t for t, _ in v.text))
            elif k in ("\xa9lyr", "lyrics", "unsyncedlyrics", "lyrics-eng"):
                found += [str(x) for x in (v if isinstance(v, list) else [v])]
    except Exception:  # noqa: BLE001, S110 - a file mutagen can't read may still have tags ffprobe reads
        pass
    try:
        info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format_tags:stream_tags", "-of", "json", str(path)],
                                         capture_output=True, text=True, encoding="utf-8", check=False).stdout or "{}")
        for tags in [info.get("format", {}).get("tags") or {}] + [s.get("tags") or {} for s in info.get("streams", [])]:
            found += [v for k, v in tags.items() if k.lower().startswith(("lyrics", "unsyncedlyrics"))]
    except (OSError, ValueError):
        pass
    found = [t for t in found if t and t.strip()]
    return max(found, key=len) if found else None


# -- 2. AcoustID ---------------------------------------------------------------------------------------------------------------------------------------------------------------
def sound(mix: Path) -> tuple[np.ndarray, int, float, float]:
    """(the sound as mono 16-bit, its rate, start, end): the silence at both ends trimmed, where 50 ms blocks are more than 40 dB below the loudest."""
    x, sr = sf.read(str(mix), dtype="float32", always_2d=True)
    m = x.mean(1)
    b = int(BLOCK_S * sr)
    n = len(m) // b
    db = 20 * np.log10(np.sqrt(np.mean(m[: n * b].reshape(n, b) ** 2, axis=1) + 1e-12))
    loud = np.flatnonzero(db > db.max() + SILENT_DB)
    a, e = (loud[0] * b, min(len(m), (loud[-1] + 1) * b)) if len(loud) else (0, len(m))
    return (np.clip(x[a:e], -1, 1) * 32767).astype(np.int16), sr, a / sr, e / sr


def identify(mix: Path) -> dict | None:
    """{title, artist, length, score, recording} from AcoustID, or None if it knows nothing. Raises AcoustIDError when it refuses (a key)."""
    pcm, sr, a, e = sound(mix)
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "trimmed.wav"
        sf.write(str(wav), pcm, sr, subtype="PCM_16")
        fp = json.loads(subprocess.run([str(FPCALC), "-json", str(wav)], capture_output=True, text=True, check=True).stdout)
    key = settings().get("user_key")
    out = _post(f"{ACOUSTID}/lookup", {"format": "json", "meta": "recordings releasegroups compress", "duration": round(e - a), "fingerprint": fp["fingerprint"]},
                {"Acoustid-User-Key": key} if key else None)
    for res in sorted(out.get("results", []), key=lambda r: -r.get("score", 0)):
        recs = [r for r in res.get("recordings", []) if r.get("title")]
        if recs:
            best = min(recs, key=lambda r: abs((r.get("duration") or 1e9) - (e - a)))
            return {"title": best["title"], "artist": ", ".join(x["name"] for x in best.get("artists", [])), "length": best.get("duration"),
                    "score": round(res["score"], 3), "recording": best.get("id")}
    return None


# -- 5., 6. LRCLIB -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _get(path: str, **q) -> object:
    req = urllib.request.Request(f"{LRCLIB}/{path}" + ("?" + urllib.parse.urlencode(q) if q else ""), headers={"User-Agent": AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def plain(text: str) -> str:
    """For comparing titles: lower case, no "feat./ft./featuring" part, letters and digits only."""
    return re.sub(r"[\W_]+", "", titles.FEAT.sub("", text or "").lower())


def search(title: str, artist: str, length: float | None) -> list[dict]:
    """LRCLIB's entries for a title and artist, ready for the results page (see the module's 5. and 6.)."""
    found = []
    for q in titles.queries(title, artist):
        found = _get("search", **q)
        if found:
            break
        time.sleep(0.3)
    want_t, want_a = plain(titles.bare_title(title)), titles.credited(artist)
    seen = {}                                              # tidied text -> its entry: identical words are one entry
    for r in found:
        if not r.get("plainLyrics"):
            continue                                       # no lyrics: instrumental, or marked so
        lines = tidy(r["plainLyrics"])[0]
        if not lines:
            continue
        same_t = plain(r["trackName"]) == want_t
        group = 1 if same_t and want_a & titles.credited(r.get("artistName")) else 2 if same_t else 3
        e = {"id": r["id"], "title": r["trackName"], "artist": r["artistName"], "album": r.get("albumName"), "length": r.get("duration"), "group": group,
             "preview": lines[:PREVIEW_LINES], "text": lines, "lines": len(lines), "timed": bool(r.get("syncedLyrics")), "same_as": []}
        text = "\n".join(lines)
        far = abs((e["length"] or 1e9) - length) if length else 0
        old = seen.get(text)
        if old is None:
            seen[text] = e
        elif (group, far) < (old["group"], abs((old["length"] or 1e9) - length) if length else 0):
            seen[text] = {**e, "same_as": old["same_as"] + [old["id"]]}           # the same words: shown as the copy that earns the place (its title, artist, number)
        else:
            old["same_as"].append(r["id"])
    far = lambda e: abs((e["length"] or 1e9) - length) if length else 0
    return sorted(seen.values(), key=lambda e: (e["group"], far(e)))


def entry_text(entry_id: int) -> str:
    """An LRCLIB entry's plain lyrics."""
    return _get(f"get/{int(entry_id)}").get("plainLyrics") or ""


# -- the whole flow ----------------------------------------------------------------------------------------------------------------------------------------------------------
def find(mix: Path, file: Path | None, video: dict | None) -> dict:
    """What "Find lyrics" does next for a song:
      {"page": "tags", "text"}                          the file's own lyrics: used at once
      {"page": "ask_acoustid"}                          the first time: connect AcoustID, or search manually
      {"page": "results", "query", "acoustid", "entries", "length"}   (entries may be empty: "No lyrics were found")
      {"page": "cannot_identify"}                       a file AcoustID doesn't know: type the title and artist (with Auto transcribe)
      {"page": "ask_title"}                             a file, AcoustID declined: type the title and artist (without Auto transcribe)
    file: the song's own file, if the app has it; video: {title, artist, channel} for a song from a video link."""
    if file and file.exists():
        text = tag_lyrics(file)
        if text and tidy(text)[0]:
            return {"page": "tags", "text": text}
    state = acoustid_state()
    if state == "ask":
        return {"page": "ask_acoustid"}
    _, _, a, e = sound(mix)
    length, guess = e - a, None                              # the song's length without its silence: for the order of the results
    if state == "connected":
        try:
            guess = identify(mix)
        except AcoustIDError as err:
            if err.code == 14:                               # too many requests: the page says to try again
                raise
            _save(user_key=None)                             # the key was disconnected or expired: ask again
            return {"page": "ask_acoustid", "reason": str(err)}
    if guess:
        return results(guess["title"], guess["artist"], length, acoustid=guess)
    if video and video.get("title"):
        t, a = titles.shown(video["title"], video.get("artist", ""), video.get("channel", False))
        return results(t, a, length)
    return {"page": "ask_title" if state == "declined" else "cannot_identify"}


def results(title: str, artist: str, length: float | None, acoustid: dict | None = None) -> dict:
    """The results page. "query" is shown in its search bar exactly as given (typed words stay as typed); what is sent is titles.queries'."""
    return {"page": "results", "query": {"title": title, "artist": artist}, "acoustid": acoustid, "length": length, "entries": search(title, artist, length)}
