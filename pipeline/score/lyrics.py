"""A part's sheet with the song's lyrics under its bars: each word goes on the note or rest of the part's first voice that sounds nearest to when the word is sung
(words that land on the same one share it). The sheet itself isn't changed: the result is written to score/lyrics/<part>.musicxml, made again when the sheet or the
lyrics are newer. Words close together are fitted where the sheet is drawn (words.js beside this file), not here.

Which words: the backing vocals' sheets get the backing words (those in parentheses), and none when the lyrics have no backing; every other sheet gets the lead's
words, and backing words only where no lead line is being sung (a backing phrase that starts outside every lead line).

    python -m pipeline.score.lyrics results/<folder> --parts bass,vocals_lead     # writes score/lyrics/; without --parts every sheet

The beats' times come from score/timing.json ([bar, place in the bar 0-1, ms] for every beat); the words' from lyrics/lyrics.json.
"""
import argparse
import bisect
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from pipeline.song import add_args, from_args

SUB = "lyrics"


def beats(root: ET.Element) -> list:
    """[(bar index, place in the bar 0-1, the note element)] for the first voice of the first staff: notes and rests that start a beat (not chord notes, not grace notes)."""
    out, divisions, length = [], 1, 4
    for i, measure in enumerate(root.iter("measure")):
        pos, mine, voice = 0, [], None
        for el in measure:
            if el.tag == "attributes":
                divisions = int(el.findtext("divisions") or divisions)
                t = el.find("time")
                if t is not None:
                    length = int(t.findtext("beats")) * 4 / int(t.findtext("beat-type"))
            elif el.tag == "backup":
                pos -= int(el.findtext("duration") or 0)
            elif el.tag == "forward":
                pos += int(el.findtext("duration") or 0)
            elif el.tag == "note":
                dur = int(el.findtext("duration") or 0)
                if el.find("chord") is not None or el.find("grace") is not None:
                    continue
                staff, v = el.findtext("staff") or "1", el.findtext("voice") or "1"
                if staff == "1" and voice in (None, v):
                    voice = v
                    mine.append((pos, el))
                pos += dur
        whole = length * divisions
        out += [(i, min(1.0, p / whole) if whole else 0.0, el) for p, el in mine]
    return out


def clock(timing: list):
    """(bar, place) -> seconds, along the beats the score step heard."""
    bars = {}
    for b, place, ms in timing:
        bars.setdefault(b, []).append((place, ms / 1000))
    keys = sorted(bars)

    def at(b: int, place: float) -> float:
        pts = bars.get(b) or bars[keys[min(bisect.bisect_left(keys, b), len(keys) - 1)]]
        nxt = bars.get(b + 1)
        pts = pts + ([(1.0, nxt[0][1])] if nxt else [])
        j = max(0, bisect.bisect_right([p for p, _ in pts], place) - 1)
        if j + 1 >= len(pts):
            (p0, t0), (p1, t1) = pts[-2] if len(pts) > 1 else pts[-1], pts[-1]
        else:
            (p0, t0), (p1, t1) = pts[j], pts[j + 1]
        return t0 + (place - p0) / (p1 - p0) * (t1 - t0) if p1 != p0 else t0
    return at


def with_lyrics(sheet: Path, words: list, timing: list) -> bytes:
    """The sheet's MusicXML with the words ([text, start s]) as lyrics on its first voice's beats."""
    tree = ET.parse(sheet)
    at, slots = clock(timing), beats(tree.getroot())
    if not slots:
        return ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)
    times = [at(b, p) for b, p, _ in slots]
    given = {}
    for text, start in words:
        j = bisect.bisect_left(times, start)
        k = min((x for x in (j - 1, j) if 0 <= x < len(times)), key=lambda x: abs(times[x] - start))
        given.setdefault(k, []).append(text)
    for k, texts in given.items():
        lyric = ET.SubElement(slots[k][2], "lyric", number="1")
        ET.SubElement(lyric, "syllabic").text = "single"
        ET.SubElement(lyric, "text").text = " ".join(texts)
    return ET.tostring(tree.getroot(), encoding="utf-8", xml_declaration=True)


def words_of(lyrics: Path) -> list:
    """[text, start s, backing] for every timed word."""
    return [[w["text"], w["start"], bool(w.get("backing") or line.get("backing"))]
            for line in json.loads(lyrics.read_text(encoding="utf-8"))["lines"] for w in line["words"] if w.get("start") is not None]


def for_part(part: str, lyrics: Path) -> list:
    """[text, start s] the part's sheet shows (see the top of this file)."""
    lines = json.loads(lyrics.read_text(encoding="utf-8"))["lines"]
    if part.startswith("vocals_backing"):
        return [[t, s] for t, s, back in words_of(lyrics) if back]
    sung = []                                                 # each lead line's span, from its first lead word to its last
    for line in lines:
        lead = [w for w in line["words"] if w.get("start") is not None and not (w.get("backing") or line.get("backing"))]
        if lead:
            sung.append((min(w["start"] for w in lead), max(w["end"] if w.get("end") is not None else w["start"] for w in lead)))
    out = []
    for line in lines:
        keep = False                                          # within a backing phrase: whether it started outside every lead line
        prev_back = False
        for w in line["words"]:
            back = bool(w.get("backing") or line.get("backing"))
            if w.get("start") is None:
                prev_back = back
                continue
            if back and not prev_back:
                keep = not any(a <= w["start"] <= b for a, b in sung)
            if not back or keep:
                out.append([w["text"], w["start"]])
            prev_back = back
    return out


def write(score: Path, lyrics: Path, parts: list) -> Path:
    """score/lyrics/<part>.musicxml for each part, made again only where the sheet or the lyrics are newer. Returns the folder."""
    out = score / SUB
    out.mkdir(exist_ok=True)
    timing = json.loads((score / "timing.json").read_text(encoding="utf-8"))
    for part in parts:
        src, dst = score / f"{part}.musicxml", out / f"{part}.musicxml"
        if not src.exists():
            continue
        if dst.exists() and dst.stat().st_mtime >= max(src.stat().st_mtime, lyrics.stat().st_mtime):
            continue
        part_file = dst.with_suffix(".part")
        part_file.write_bytes(with_lyrics(src, for_part(part, lyrics), timing))
        part_file.replace(dst)
        old_pdf = out / f"{part}.pdf"                        # a PDF of the earlier text would no longer match
        if old_pdf.exists():
            old_pdf.unlink()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--parts", help="comma-separated sheet names (default: every sheet)")
    args = ap.parse_args()
    for song in from_args(args):
        score, lyrics = song.out_dir / "score", song.folder / "lyrics" / "lyrics.json"
        if not lyrics.exists():
            raise SystemExit(f"{song.folder.name}: no lyrics/lyrics.json")
        parts = args.parts.split(",") if args.parts else [p.stem for p in score.glob("*.musicxml")]
        print(write(score, lyrics, parts))


if __name__ == "__main__":
    main()
