"""The bass part: notes and tab, one note at a time -> midi/score/bass.musicxml

From the bass MIDI: every note on the song map's grid; of notes on the same line of the grid the lowest; each lasts to the next one unless a real rest is heard; written an octave up, as
bass parts are; a string and a fret for each (tab.py).
"""
import numpy as np

from pipeline import notes
from pipeline.score import rhythm, tab
from pipeline.score.musicxml import Part, Staff

SOURCE = "bass_muscriptor_stem_clean.mid"


def line(m, ns) -> tuple[list, dict]:
    """Notes (start s, end s, pitch, ...) -> ([(start, end, pitch)] in UNITs, log)."""
    ns = sorted(ns)
    starts = [n[0] for n in ns]
    lag = rhythm.find_lag(m, starts)
    at = rhythm.place(m, starts, lag)
    first = {}
    for n, a in zip(ns, at):                                   # of the same pitch twice on one line, the longer
        key = first.get(a)
        if key is None or n[2] < key[2] or (n[2] == key[2] and n[1] > key[1]):
            first[a] = n
    at = np.array(sorted(first))
    kept = [first[a] for a in at]
    last = m.bars[-1]
    stop = round((last["at"] + last["beats"] * 4 / last["unit"]) * rhythm.UNIT)
    ends = rhythm.lengths(m, [n[0] for n in kept], [n[1] for n in kept], at, stop, lag)
    return [(int(a), int(min(z, stop)), int(n[2])) for a, z, n in zip(at, ends, kept) if a < stop], \
        {"notes": len(ns), "written": len(kept), "lag_ms": round(lag * 1000, 1)}


def make(song, m):
    """[(file name, Part, log, None)]; empty without a bass."""
    f = song.out_dir / SOURCE
    if not f.exists():
        return []
    written, log = line(m, notes.read(f)[0])
    if not written:
        return []
    tuning = tab.choose_tuning([p for _, _, p in written])
    moved = [tab.reachable(p, tuning) for _, _, p in written]
    edges = np.array([round(b["at"] * rhythm.UNIT) for b in m.bars])
    bar = np.searchsorted(edges, [a for a, _, _ in written], side="right") - 1
    places = tab.finger(moved, [a / rhythm.UNIT for a, _, _ in written], tuning, [(int(b), int(a - edges[b])) for b, (a, _, _) in zip(bar, written)])
    log |= {"tuning": tab.NAMES[tuning], "moved_an_octave": sum(p != q for p, (_, _, q) in zip(moved, written))}
    events = [(a, z, [{"pitch": p, "string": s, "fret": f}]) for (a, z, _), p, (s, f) in zip(written, moved, places)]
    part = Part("Bass", "Bass", 33, [Staff(("F", 4), [events]), Staff(("TAB", 5), [events], tuning=tuning)], shift=12,
                words=[(0, "Tune the E string down to D")] if tuning == tab.DROP_D else [(0, "5-string bass")] if tuning == tab.FIVE else [])
    return [("bass", part, log, None)]
