"""The chords of a song: their names over the parts, and a chord chart to strum -> midi/score/chords.musicxml (chords_full.musicxml: the names in detail)

Tsumugi-Chords names them, on the song map's beats (structure.py; kept in midi/score/harmony.json). Each starts on a counted beat. The page shows a simple chord (SIMPLE): what a learner can play, and
sounds right with the song; tensions and slash basses are in the detailed chart only.

The chart's rhythm is the guitar's: where two or more of its notes start together, on eighths; a sixteenth only where no strum is beside it. Without a guitar, one slash per beat.
"""
import json

import numpy as np

from pipeline import notes, tuning
from pipeline.score import poly, rhythm, song_map
from pipeline.score.musicxml import Part, Staff

UNIT = rhythm.UNIT
SIMPLE = {"": "", "5": "5", "-5": "", "m": "m", "dim": "dim", "aug": "aug", "sus2": "sus2", "sus4": "sus4", "6": "", "7": "7", "M7": "maj7", "m6": "m", "m7": "m7", "mM7": "m", "7-5": "7", "m7-5": "m7b5",
          "aug7": "7", "augM7": "aug", "7sus4": "sus4", "dim7": "dim7", "add9": "", "madd9": "m", "69": "", "m69": "m"}
KIND = {"": "major", "m": "minor", "7": "dominant", "maj7": "major-seventh", "m7": "minor-seventh", "m7b5": "half-diminished", "dim": "diminished", "dim7": "diminished-seventh", "aug": "augmented",
        "sus2": "suspended-second", "sus4": "suspended-fourth", "5": "power"}
TONES = {"": (0, 4, 7), "m": (0, 3, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "m7b5": (0, 3, 6, 10), "dim": (0, 3, 6), "dim7": (0, 3, 6, 9), "aug": (0, 4, 8),
         "sus2": (0, 2, 7), "sus4": (0, 5, 7), "5": (0, 7)}
# Ways to hold a chord, frets from the low E string up, "x" = not played. By the string of the root: moved up the neck with a barre. OPEN ones can't be moved.
MOVED = {6: {"": "022100", "m": "022000", "7": "020100", "maj7": "0x110x", "m7": "020000", "sus4": "022200", "5": "022xxx"},
         5: {"": "x02220", "m": "x02210", "7": "x02020", "maj7": "x02120", "m7": "x02010", "sus2": "x02200", "sus4": "x02230", "5": "x022xx", "m7b5": "x0101x", "dim": "x0121x", "dim7": "x01212", "aug": "x03221"},
         4: {"": "xx0232", "m": "xx0231", "7": "xx0212", "maj7": "xx0222", "m7": "xx0211", "sus2": "xx0230", "sus4": "xx0233", "m7b5": "xx0111", "dim": "xx0131", "dim7": "xx0101", "aug": "xx0332"}}
OPEN = {(0, ""): "x32010", (0, "7"): "x32310", (0, "maj7"): "x32000", (7, ""): "320003", (7, "7"): "320001", (7, "maj7"): "320002", (11, "7"): "x21202", (4, "maj7"): "021100"}
STRINGS = (40, 45, 50, 55, 59, 64)                            # low E first
BARRE, HIGH = 2.0, 0.3                                        # what a barre costs against an open chord, and each fret up the neck


def shape(root: int, kind: str) -> list:
    """[fret or None] from the low E string up: the easiest of the usual ways."""
    frets = lambda s, up: [None if c == "x" else int(c) + up for c in s]
    if (root, kind) in OPEN:
        return frets(OPEN[root, kind], 0)
    found = []
    for string, by in MOVED.items():
        if kind in by:
            up = (root - STRINGS[6 - string]) % 12
            found.append(((BARRE + HIGH * up if up else 0) + 0.1 * by[kind].count("x"), frets(by[kind], up)))
    return min(found, key=lambda f: f[0])[1]


def _name(quality: str) -> str:
    return quality.replace("M7", "maj7").replace("-5", "b5")


def named(song, m, again: bool = False) -> list:
    """[{"at": UNITs, "root": pc or None, "kind": simple, "text": detailed, "bass": pc}], rising."""
    kept, real = song_map.folder(song) / "harmony.json", song.midi / "score" / "harmony.json"
    if not again and not kept.exists() and real.exists():
        kept.write_bytes(real.read_bytes())
    if again or not kept.exists():
        from pipeline.score import structure
        heard = json.loads((song_map.folder(song) / "structure.json").read_text())
        kept.write_text(json.dumps(structure.chords(song.mix, tuning.measure(song), heard["beats"], [b["start"] for b in m.bars], heard["keys"])))
    beats = []
    for b in m.bars:
        beats += (round(b["at"] * UNIT) + np.cumsum([0] + rhythm.pulses(b["beats"], b["unit"])[:-1])).tolist()
    beats, by = np.array(beats), {}
    for c in json.loads(kept.read_text()):
        at = int(beats[np.argmin(abs(beats - float(m.position(c["start"])) * UNIT))])
        length = c["end"] - c["start"]
        if at not in by or length > by[at][0]:                 # two on one beat: the longer
            by[at] = (length, c)
    return [{"at": at, "root": c["root"], "kind": SIMPLE[c["quality"].split("(")[0]] if c["root"] is not None else None, "text": _name(c["quality"]) if c["root"] is not None else None,
             "bass": c["bass"] if c["bass"] is not None else c["root"]} for at, (_, c) in sorted(by.items())]


def marks(chords: list, detailed: bool = False, frames: bool = False) -> list:
    """What musicxml writes: [(at, {"root", "kind", "text", "bass", "frets"})], or None for no chord; only where the name changes."""
    out, last = [], "start"
    for c in chords:
        if c["root"] is None:
            x = None
        else:
            x = {"root": c["root"], "kind": KIND[c["kind"]], "text": c["text"] if detailed else c["kind"], "bass": c["bass"] if detailed and c["bass"] != c["root"] else None,
                 "frets": shape(c["root"], c["kind"]) if frames else None}
        if x != last and not (x is None and last == "start"):
            out.append((c["at"], x))
        last = x if x is not None or last != "start" else "start"
    return out


def strums(song, m) -> list:
    """Where the chart has a slash, in UNITs."""
    f = song.out_dir / "guitar_muscriptor_clean.mid"
    placed = poly.on_grid(m, notes.read(f)[0])[0] if f.exists() else []
    if not placed:
        return []
    count = {}
    for a, _, _ in placed:
        count[a] = count.get(a, 0) + 1
    chords = {a for a, n in count.items() if n >= 2}
    on = chords if len(chords) >= 0.25 * len(count) else set(count)
    return sorted(a for a in on if a % 6 == 0 or a % 3 == 0 and a - 3 not in on and a + 3 not in on)


def chart(song, m, chords: list) -> list:
    """[(file name, Part, log, the detailed one)]"""
    if not any(c["root"] is not None for c in chords):
        return []
    edges = [round(b["at"] * UNIT) for b in m.bars]
    groups = [(e + np.cumsum([0] + rhythm.pulses(b["beats"], b["unit"]))).tolist() for e, b in zip(edges, m.bars)]
    stop, own = groups[-1][-1], strums(song, m)
    lines = [a for a in own if a < stop] or [a for g in groups for a in g[:-1] if chords[0]["at"] <= a]
    events = []
    for i, a in enumerate(lines):
        k = int(np.searchsorted(edges, a, side="right")) - 1
        end = min(next(g for g in groups[k] if g > a), lines[i + 1] if i + 1 < len(lines) else stop)
        _, first = rhythm.cut(a - edges[k], end - edges[k], m.bars[k]["beats"], m.bars[k]["unit"])[0]
        events.append((a, a + first, [{"slash": True}]))
    simple, detailed = marks(chords, frames=True), marks(chords, detailed=True)
    part = lambda name, h: Part(name, "Ch.", 24, [Staff(("G", 2), [events])], harmony=h)
    return [("chords", part("Chords", simple), {"notes": len(lines), "written": len(events), "chords": len(simple), "kinds": len({(x["root"], x["kind"]) for _, x in simple if x}), "from": "guitar" if own else "beats"},
             part("Chords, in detail", detailed))]
