"""Writes a part as MusicXML 4.0, the format notation programs share. Everything a page needs is written out, because programs differ in what they work out themselves: beams, accidentals,
ties, tuplets, the tab's strings and frets.

A part's voices are lists of events (start, end, notes) in UNITs from bar 1, rising and not overlapping; rests are what lies between. A note is {"pitch": sounding}, on a tab staff also
"string" and "fret"; or {"drum": General MIDI number}; or {"slash": True}, a strum on the middle line.
"""
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from pipeline.score.rhythm import IN_TRIPLET, UNIT, VALUES, cut, pulses

LETTERS = "FCGDAEB"                                           # the line of fifths from F
PITCH_OF = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCIDENTAL = {-1: "flat", 0: "natural", 1: "sharp"}


@dataclass
class Staff:
    clef: tuple                                               # (sign, line[, octave change]); line 0: none
    voices: list                                              # the main one, and perhaps a second one, whose gaps are left blank instead of filled with rests
    above: bool = False                                       # the second voice lies above the main one
    tuning: tuple = ()                                        # a tab staff: its open strings, sounding, highest first


@dataclass
class Part:
    name: str
    short: str
    program: int                                              # General MIDI, from 0
    staves: list
    shift: int = 0                                            # written pitch - sounding pitch, in semitones
    words: list = field(default_factory=list)                 # [(bar index, text above the staff)]
    harmony: list = field(default_factory=list)               # [(UNITs, chord or None)] over the first staff, from harmony.marks
    kit: dict = field(default_factory=dict)                   # drums: {General MIDI number: (name, step, octave, notehead)}


def spell(pitch: int, fifths: int) -> tuple[str, int, int]:
    """(letter, alteration, octave) of a written pitch in a key: its scale, and the sharps and flats usual there (in C: F# C# G# and Bb Eb). Never a double sharp or
    flat: a learner reads G, not F double sharp."""
    for place in range(fifths - 3, fifths + 9):               # places on the line of fifths, C = 0
        place += 12 * ((place < -8) - (place > 12))
        letter, alter = LETTERS[(place + 1) % 7], (place + 1) // 7
        if (PITCH_OF[letter] + alter - pitch) % 12 == 0:
            return letter, alter, (pitch - PITCH_OF[letter] - alter) // 12 - 1
    raise AssertionError(pitch)


def in_key(letter: str, fifths: int) -> int:
    k = LETTERS.index(letter)
    return (1 if k < fifths else 0) if fifths >= 0 else (-1 if k >= 7 + fifths else 0)


def written_fifths(fifths: int, shift: int) -> int:
    n = fifths + shift * 7 % 12
    return (n + 5) % 12 - 5 if abs(n) > 6 else n


def _sub(parent, tag, text=None, **attributes):
    e = ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attributes.items()})
    if text is not None:
        e.text = str(text)
    return e


def _pieces(events, bars, at, ends, marks=()):
    """Per bar: [(start in the bar, length, notes or None, tied from before, tied on)]. Rests are cut at the marks, so that a chord's name has something to stand over."""
    out = [[] for _ in bars]
    def put(a, z, ns):
        first = True
        for i, b in enumerate(bars):
            lo, hi = max(a, at[i]), min(z, ends[i])
            if lo >= hi:
                continue
            for s, n in cut(lo - at[i], hi - at[i], b["beats"], b["unit"], rest=ns is None):
                out[i].append([s, n, ns, not first, at[i] + s + n < z])
                first = False
    def rest(a, z):
        for x in [x for x in marks if a < x < z] + [z]:
            put(a, x, None)
            a = x
    now = at[0]
    for a, z, ns in events:
        if a > now:
            rest(now, a)
        put(a, z, ns)
        now = z
    if now < ends[-1]:
        rest(now, ends[-1])
    return out


def _beams(row, beats, unit):
    """{piece index: [(level, "begin" | "continue" | "end" | "forward hook" | "backward hook")]}"""
    groups, edge = [], 0
    for p in pulses(beats, unit):
        groups.append((edge, edge + p))
        edge += p
    if unit == 4 and beats == 4:                              # four plain eighths in half a bar share one beam
        halves = [(0, 24), (24, 48)]
        plain = [all(n == 6 and ns is not None for s, n, ns, *_ in row if a <= s < z) for a, z in halves]
        groups = [g for (a, z), ok in zip(halves, plain) for g in ([(a, z)] if ok else [(a, a + 12), (a + 12, z)])]
    out, flags = {}, lambda n: 2 if n in (3, 2) else 1 if n in (6, 9, 4) else 0
    for a, z in groups:
        runs, run = [], []
        for i, (s, n, ns, *_) in enumerate(row):
            if a <= s < z and ns is not None and flags(n):
                run.append(i)
            elif a <= s < z:
                runs.append(run)
                run = []
        for run in runs + [run]:
            if len(run) < 2:
                continue
            for k, i in enumerate(run):
                marks = [(1, "begin" if k == 0 else "end" if k == len(run) - 1 else "continue")]
                if flags(row[i][1]) == 2:
                    before, after = k > 0 and flags(row[run[k - 1]][1]) == 2, k < len(run) - 1 and flags(row[run[k + 1]][1]) == 2
                    marks.append((2, "continue" if before and after else "end" if before else "begin" if after else "forward hook" if k == 0 else
                                  "backward hook" if k == len(run) - 1 or row[i][0] % UNIT else "forward hook"))
                out[i] = marks
    return out


def _triplets(row):
    """{piece index: "start" | "stop"} of the triplet brackets, one per beat."""
    out, by = {}, {}
    for i, (s, n, *_) in enumerate(row):
        if n in IN_TRIPLET:
            by.setdefault(s // UNIT, []).append(i)
    for v in by.values():
        out[v[0]] = "start"
        if len(v) > 1:
            out[v[-1]] = "stop"
    return out


def _chord(measure, chord, key: int, offset: int):
    h = _sub(measure, "direction" if chord is None else "harmony", placement="above")
    if chord is None:                                         # as words: a <harmony> needs a root, which alphaTab then shows
        _sub(_sub(h, "direction-type"), "words", "N.C.")
    else:
        def degree(tag, pitch):
            letter, alter, _ = spell(60 + pitch, key)
            p = _sub(h, tag)
            _sub(p, f"{tag}-step", letter)
            if alter:
                _sub(p, f"{tag}-alter", alter)
        degree("root", chord["root"])
        text = chord["text"]
        if chord["bass"] is not None:                         # a slash bass in the chord's text: alphaTab ignores <bass>, and other programs then show it once
            letter, alter, _ = spell(60 + chord["bass"], key)
            text += "/" + letter + ("#" * alter if alter > 0 else "b" * -alter)
        _sub(h, "kind", chord["kind"]).set("text", text)
        if chord["frets"]:
            held = [f for f in chord["frets"] if f]
            first = 1 if max(held, default=0) <= 4 else min(held)
            frame = _sub(h, "frame")
            _sub(frame, "frame-strings", 6)
            _sub(frame, "frame-frets", 4)
            if first > 1:
                _sub(frame, "first-fret", first)
            for string, fret in zip(range(6, 0, -1), chord["frets"]):
                if fret is not None:
                    n = _sub(frame, "frame-note")
                    _sub(n, "string", string)
                    _sub(n, "fret", fret)
    if offset:
        _sub(h, "offset", offset)


def _voice(measure, row, bar, key, part, voice: int, number: int, staff: int, altered: dict, others: bool, harmony: list):
    here, tab, staves = part.staves[staff - 1], bool(part.staves[staff - 1].tuning), len(part.staves)
    beams, brackets = _beams(row, bar["beats"], bar["unit"]), _triplets(row)
    full = round(bar["beats"] * 4 / bar["unit"] * UNIT)
    for i, (s, n, ns, tied, on) in enumerate(row):
        for x, chord in harmony:
            if s <= x < s + n:
                _chord(measure, chord, key, x - s)
        if ns is None and voice:
            _sub(_sub(measure, "forward"), "duration", n)
            continue
        for k, note in enumerate(sorted(ns, key=lambda x: x.get("pitch", 0)) if ns else [None]):
            # the main voice is never left out: alphaTab would take the second one for it, and lose the ties from bar to bar
            e = _sub(measure, "note", **({"print-object": "no"} if note is None and n == full and others else {}))
            if k:
                _sub(e, "chord")
            if note is None:
                _sub(e, "rest", **({"measure": "yes"} if n == full else {}))
            elif "slash" in note:
                p = _sub(e, "pitch")
                letter, alter, octave = "B", in_key("B", key), 4
                _sub(p, "step", letter)
                if alter:
                    _sub(p, "alter", alter)
                _sub(p, "octave", octave)
            elif part.kit:
                p = _sub(e, "unpitched")
                _sub(p, "display-step", part.kit[note["drum"]][1])
                _sub(p, "display-octave", part.kit[note["drum"]][2])
            else:
                letter, alter, octave = spell(note["pitch"] + part.shift, key)
                p = _sub(e, "pitch")
                _sub(p, "step", letter)
                if alter:
                    _sub(p, "alter", alter)
                _sub(p, "octave", octave)
            _sub(e, "duration", n)
            if note is not None:
                for flag, kind in ((tied, "stop"), (on, "start")):
                    if flag:
                        _sub(e, "tie", type=kind)
            if note is not None and part.kit:
                _sub(e, "instrument", id=f"P1-I{note['drum']}")
            _sub(e, "voice", number)
            if not (note is None and n == full):
                kind, dots = (VALUES | IN_TRIPLET)[n]
                _sub(e, "type", kind)
                for _ in range(dots):
                    _sub(e, "dot")
            if note is not None and not tab and not part.kit:
                before = altered.get((letter, octave), in_key(letter, key))
                if alter != before and not tied:
                    _sub(e, "accidental", ACCIDENTAL[alter])
                if not tied:
                    altered[letter, octave] = alter
            if n in IN_TRIPLET:
                m = _sub(e, "time-modification")
                _sub(m, "actual-notes", 3)
                _sub(m, "normal-notes", 2)
            if note is not None and (others or part.kit):
                _sub(e, "stem", "up" if bool(voice) == here.above else "down")
            if note is not None and part.kit:
                _sub(e, "notehead", part.kit[note["drum"]][3])
            if note is not None and "slash" in note:
                _sub(e, "notehead", "slash")
            if staves > 1:
                _sub(e, "staff", staff)
            for level, mark in beams.get(i, []) if not k else []:
                _sub(e, "beam", mark, number=level)
            bracket = brackets.get(i) if not k else None
            if note is not None and (tied or on or tab) or bracket:
                x = _sub(e, "notations")
                if note is not None:
                    for flag, kind in ((tied, "stop"), (on, "start")):
                        if flag:
                            _sub(x, "tied", type=kind)
                if bracket:
                    _sub(x, "tuplet", type=bracket, bracket="yes")
                    if bracket == "start" and sum(1 for j, r in enumerate(row) if r[1] in IN_TRIPLET and r[0] // UNIT == s // UNIT) == 1:
                        _sub(x, "tuplet", type="stop")
                if tab and note is not None:
                    t = _sub(x, "technical")
                    _sub(t, "string", note["string"])
                    _sub(t, "fret", note["fret"])


def write(part: Part, m, path: Path, title: str):
    """One part on the song map m."""
    bars = m.bars
    at = [round(b["at"] * UNIT) for b in bars]
    ends = at[1:] + [at[-1] + round(bars[-1]["beats"] * 4 / bars[-1]["unit"] * UNIT)]
    spots = [x for x, _ in part.harmony]
    rows = [[_pieces(v, bars, at, ends, spots if not k and not j else ()) for j, v in enumerate(staff.voices)] for k, staff in enumerate(part.staves)]
    staves = len(part.staves)
    root = ET.Element("score-partwise", version="4.0")
    _sub(_sub(root, "work"), "work-title", title)
    _sub(_sub(_sub(root, "identification"), "encoding"), "software", "Notebrook")
    entry = _sub(_sub(root, "part-list"), "score-part", id="P1")
    _sub(entry, "part-name", part.name)
    _sub(entry, "part-abbreviation", part.short)
    sounds = {f"P1-I{d}": (name, d) for d, (name, *_) in part.kit.items()} or {"P1-I1": (part.name, None)}
    for i, (name, _) in sounds.items():
        _sub(_sub(entry, "score-instrument", id=i), "instrument-name", name)
    for i, (_, drum) in sounds.items():
        midi = _sub(entry, "midi-instrument", id=i)
        _sub(midi, "midi-channel", 1 if drum is None else 10)
        _sub(midi, "midi-program", part.program + 1)
        if drum is not None:
            _sub(midi, "midi-unpitched", drum + 1)
    body = _sub(root, "part", id="P1")
    keys, key, meter = {} if part.kit else {k["bar"]: written_fifths(k["fifths"], part.shift) for k in m.keys}, 0, None
    for i, b in enumerate(bars):
        measure = _sub(body, "measure", number=b["number"], **({"implicit": "yes"} if b["number"] == 0 else {}))
        new_meter = (b["beats"], b["unit"]) != meter
        if i == 0 or i in keys or new_meter:
            a = _sub(measure, "attributes")
            if i == 0:
                _sub(a, "divisions", UNIT)
            if i == 0 or i in keys:
                key = keys.get(i, key)
                _sub(_sub(a, "key"), "fifths", key)
            if new_meter:
                meter = (b["beats"], b["unit"])
                t = _sub(a, "time")
                _sub(t, "beats", meter[0])
                _sub(t, "beat-type", meter[1])
            if i == 0:
                if staves > 1:
                    _sub(a, "staves", staves)
                for k, staff in enumerate(part.staves, 1):
                    sign, line, *octave = staff.clef
                    c = _sub(a, "clef", **({"number": k} if staves > 1 else {}))
                    _sub(c, "sign", sign)
                    if line:
                        _sub(c, "line", line)
                    if octave and octave[0]:
                        _sub(c, "clef-octave-change", octave[0])
                for k, staff in enumerate(part.staves, 1):
                    if not staff.tuning:
                        continue
                    d = _sub(a, "staff-details", number=k)
                    _sub(d, "staff-lines", len(staff.tuning))
                    for line, open_string in enumerate(reversed(staff.tuning), 1):
                        letter, alter, octave = spell(open_string, 0)
                        t = _sub(d, "staff-tuning", line=line)
                        _sub(t, "tuning-step", letter)
                        if alter:
                            _sub(t, "tuning-alter", alter)
                        _sub(t, "tuning-octave", octave)
                if part.shift:
                    octaves, rest = int(part.shift / 12), part.shift - 12 * int(part.shift / 12)
                    t = _sub(a, "transpose")
                    _sub(t, "diatonic", -round(rest * 7 / 12))
                    _sub(t, "chromatic", -rest)
                    if octaves:
                        _sub(t, "octave-change", -octaves)
        if i == 0:
            d = _sub(measure, "direction", placement="above")
            beat = _sub(_sub(d, "direction-type"), "metronome")
            dotted = b["unit"] == 8 and b["beats"] % 3 == 0
            _sub(beat, "beat-unit", "quarter")
            if dotted:
                _sub(beat, "beat-unit-dot")
            bpm = 60 / m.quarter_s()
            _sub(beat, "per-minute", round(bpm / (1.5 if dotted else 1)))
            _sub(d, "sound", tempo=round(bpm, 2))
        for where, text in part.words:
            if where == i:
                d = _sub(measure, "direction", placement="above")
                _sub(_sub(d, "direction-type"), "words", text)
        length, first = ends[i] - at[i], True
        for k, staff in enumerate(rows, 1):
            altered, sounding = {}, [any(ns is not None for _, _, ns, *_ in row[i]) for row in staff]
            for v, row in enumerate(staff):
                if v and not sounding[v]:
                    continue
                if not first:
                    _sub(_sub(measure, "backup"), "duration", length)
                first = False
                _voice(measure, row[i], b, key, part, v, 1 + v + (k - 1) * 4, k, altered, any(x for j, x in enumerate(sounding) if j != v),
                       [(x - at[i], c) for x, c in part.harmony if at[i] <= x < ends[i]] if k == 1 and not v else [])
    ET.indent(root, " ")
    head = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">\n'
    path.write_text(head + ET.tostring(root, encoding="unicode") + "\n", encoding="utf-8")
