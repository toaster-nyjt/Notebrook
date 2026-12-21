"""The drum part: five lines, hands with stems up, feet with stems down -> midi/score/drums.musicxml

From the drum MIDI, every hit on the song map's grid. A hit is written up to the next one in its voice, or to the end of its beat: drums don't ring for a written length, and this way
no rest or tie hides the beat. Gaps in the feet's voice are left blank, not filled with rests. Places and noteheads are the usual ones (Percussive Arts Society): cymbals are crosses,
an open hi-hat a circled one.
"""
import numpy as np

from pipeline import notes, tempo
from pipeline.score import rhythm
from pipeline.score.musicxml import Part, Staff

KIT = {36: ("Kick", "F", 4, "normal"), 38: ("Snare", "C", 5, "normal"), 43: ("Low tom", "A", 4, "normal"), 47: ("Mid tom", "D", 5, "normal"), 50: ("High tom", "E", 5, "normal"),
       42: ("Hi-hat, closed", "G", 5, "x"), 46: ("Hi-hat, open", "G", 5, "circle-x"), 44: ("Hi-hat, pedal", "D", 4, "x"), 49: ("Crash", "A", 5, "x"), 51: ("Ride", "F", 5, "x")}
FEET = (36, 44)


def voice(m, hits: dict) -> list:
    """{line of the grid: drums} -> events, each as long as the gap to the next hit or the end of its beat allows."""
    edges = [round(b["at"] * rhythm.UNIT) for b in m.bars]
    out, lines = [], sorted(hits)
    for i, a in enumerate(lines):
        k = int(np.searchsorted(edges, a, side="right")) - 1
        ends = edges[k] + np.cumsum(rhythm.pulses(m.bars[k]["beats"], m.bars[k]["unit"]))
        end = int(min(ends[ends > a].min(), lines[i + 1] if i + 1 < len(lines) else 1 << 30))
        _, first = rhythm.cut(a - edges[k], end - edges[k], m.bars[k]["beats"], m.bars[k]["unit"])[0]                              # one note value: a hit is never tied
        out.append((a, a + first, [{"drum": d} for d in sorted(hits[a])]))
    return out


def make(song, m):
    """[(file name, Part, log, None)]; empty without hits."""
    ns = sorted(notes.read(tempo.drum_midi(song))[0])
    if not ns:
        return []
    starts = [n[0] for n in ns]
    lag = rhythm.find_lag(m, starts)
    last = m.bars[-1]
    stop = round((last["at"] + last["beats"] * 4 / last["unit"]) * rhythm.UNIT)
    hands, feet = {}, {}
    for n, a in zip(ns, rhythm.place(m, starts, lag)):
        if a < stop:
            (feet if n[2] in FEET else hands).setdefault(int(a), set()).add(n[2])
    written = sum(map(len, hands.values())) + sum(map(len, feet.values()))
    part = Part("Drums", "Dr.", 0, [Staff(("percussion", 0), [voice(m, hands), voice(m, feet)])], kit=KIT)
    return [("drums", part, {"notes": len(ns), "written": written, "lag_ms": round(lag * 1000, 1)}, None)]
