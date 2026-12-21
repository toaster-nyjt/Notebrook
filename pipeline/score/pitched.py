"""The guitar, the piano, every instrument in `other`, and the vocals, from their MIDI. Where a part leaves notes out so that it can be played or read, a second file, <part>_full, has them all.

guitar    chords one hand can hold, notes and tab; each chord lasts to the next
piano     two hands, each with a held voice where notes ring on
other     one part per instrument, the way its player reads it (instruments.py)
vocals    lead: one line, simple rhythms, rap marked; backing: chords
"""
import json

import mido
import numpy as np

from pipeline import notes
from pipeline.score import chords, instruments, poly, rhythm
from pipeline.score.instruments import BASS, TREBLE, TREBLE_8
from pipeline.score.musicxml import Part, Staff

FEW = 0.03
ONE_STAFF = 0.92                                              # a part with this share of its notes on one staff's side of middle C stays on that staff
LOW_VOICE = 58                                                # a singer whose middle note is lower reads a treble clef with an 8 below


def _in_bars(m, starts) -> list:
    edges = np.array([round(b["at"] * rhythm.UNIT) for b in m.bars])
    return [(int(i), int(a - edges[i])) for a, i in zip(starts, np.searchsorted(edges, starts, side="right") - 1)]


def _log(ns, written, lag, **more) -> dict:
    return {"notes": len(ns), "written": written, "lag_ms": round(lag * 1000, 1), **more}


def _count(*voices) -> int:
    return sum(len(n) for v in voices for _, _, n in v)


def _staff(placed, clef) -> Staff:
    return Staff(clef, *poly.voices(placed))


def _two_staves(placed) -> list:
    right, left = poly.hands(placed)
    share = len(right) / max(1, len(placed))
    if share >= ONE_STAFF or share <= 1 - ONE_STAFF:
        return [_staff(placed, TREBLE if np.median([p for _, _, p in placed]) >= 60 else BASS)]
    return [_staff(right, TREBLE), _staff(left, BASS)]


def guitar(song, m) -> list:
    f = song.out_dir / "guitar_muscriptor_clean.mid"
    if not f.exists():
        return []
    ns = notes.read(f)[0]
    placed, lag = poly.on_grid(m, ns)
    if not placed:
        return []
    low = np.mean([p < chords.GUITAR[-1] for _, _, p in placed])
    tuning = chords.DROP_D if low >= FEW else chords.GUITAR
    events = poly.one_voice(placed)
    kept = [(a, z, chords.playable([x["pitch"] for x in n], tuning)) for a, z, n in events]
    kept = [e for e in kept if e[2]]
    places = chords.finger([tuple(p) for _, _, p in kept], [a / rhythm.UNIT for a, _, _ in kept], tuning, _in_bars(m, [a for a, _, _ in kept]))
    shown = [(a, z, [{"pitch": p, "string": s, "fret": t} for p, (s, t) in zip(ps, where)]) for (a, z, ps), where in zip(kept, places)]
    part = Part("Guitar", "Gtr.", 26, [Staff(TREBLE_8, [shown]), Staff(("TAB", 5), [shown], tuning=tuning)], words=[(0, "Tune the low E string down to D")] if tuning == chords.DROP_D else [])
    return [("guitar", part, _log(ns, _count(shown), lag, tuning="drop D" if tuning == chords.DROP_D else "standard"),
             Part("Guitar, all notes", "Gtr.", 26, [Staff(TREBLE_8, [events])]) if _count(shown) < _count(events) else None)]


def piano(song, m) -> list:
    f = song.out_dir / "piano_muscriptor_clean.mid"
    if not f.exists():
        return []
    ns = notes.read(f)[0]
    placed, lag = poly.on_grid(m, ns)
    if not placed:
        return []
    staves = _two_staves(placed)
    return [("piano", Part("Piano", "Pno.", 0, staves), _log(ns, _count(*[v for s in staves for v in s.voices]), lag), None)]


def other(song, m) -> list:
    f = song.out_dir / "other_dettato.mid"
    if not f.exists():
        return []
    names = [next(x.name for x in t if x.type == "track_name") for t in mido.MidiFile(f).tracks if any(x.type == "track_name" for x in t)]
    programs = [next(x.program for x in t if x.type == "program_change") for t in mido.MidiFile(f).tracks if any(x.type == "track_name" for x in t)]
    everything, out = notes.read(f)[0], []
    for name, program in zip(names, programs):
        label, ns = name.replace(" (dettato)", ""), [n for n in everything if n[4] == program]
        placed, lag = poly.on_grid(m, ns)
        if not placed:
            continue
        kind, shift, clef = instruments.of(label)
        full, title = None, instruments.title(label)
        if kind == "keys":
            staves = _two_staves(placed)
        elif kind == "hits":
            staves = [Staff(("percussion", 0), [[(a, z, [{"drum": 0}]) for a, z, _ in poly.one_voice(placed)]])]
        elif kind == "many":
            staves = [_staff(placed, clef)]
        else:
            by = {}
            for n in placed:
                by.setdefault(n[0], []).append(n)
            top = [n for v in by.values() for n in sorted(v, key=lambda n: (n[2] if "bass" in label else -n[2]))[:1 if kind == "line" else 2]]
            staves = [Staff(clef, [poly.one_voice(sorted(top))])]
            if len(top) < len(placed):
                full = Part(title + ", all notes", instruments.short(label), program, _two_staves(placed) if kind == "two" else [Staff(clef, [poly.one_voice(placed)])], shift=0 if kind == "two" else shift)
        count = _count(*[v for s in staves for v in s.voices])
        part = Part(title, instruments.short(label), program, staves, shift=shift, **({"kit": {0: (title, "B", 4, "normal")}} if kind == "hits" else {}))
        out.append(("other_" + label.replace(" ", "_"), part, _log(ns, count, lag), full))
    return out


def _rap(song, m) -> list:
    """"Rap" where the sheet's rap bars begin and "Sung" after they end. A bar is rap when rap fills at least half of it (the app hatches the same bars): the rap's own edges
    can be a second or two off, and an edge just before a bar line would otherwise put the word a bar early."""
    f = song.out_dir / "rap_regions.json"
    if not f.exists():
        return []
    spans, starts = json.loads(f.read_text()).get("rap_s", []), [b["start"] for b in m.bars]
    ends = starts[1:] + [starts[-1] + (starts[-1] - starts[-2] if len(starts) > 1 else 2.0)]
    rap = {i for i, (s, e) in enumerate(zip(starts, ends)) if sum(max(0.0, min(e, b) - max(s, a)) for a, b in spans) >= (e - s) / 2}
    out = []
    for i in sorted(rap):
        if i - 1 not in rap:
            out.append((i, "Rap"))
        if i + 1 not in rap and i + 1 < len(starts):
            out.append((i + 1, "Sung"))
    return out


def vocals(song, m) -> list:
    """Lead and backing, and the spare (GAME, made only when asked for) where there is one: vocals_<part>_spare, one line like the lead."""
    out = []
    for which, name, f in (("lead", "vocals_lead", "vocals_lead.mid"), ("backing", "vocals_backing", "vocals_backing.mid"),
                           ("lead", "vocals_lead_spare", "vocals_lead_aux_game_medium.mid"), ("backing", "vocals_backing_spare", "vocals_backing_aux_game_medium.mid")):
        f = song.out_dir / "vocals" / f
        if not f.exists():
            continue
        spare = name.endswith("_spare")
        ns = notes.read(f)[0]
        placed, lag = poly.on_grid(m, ns, simple=True)
        if not placed:
            continue
        if which == "lead" or spare:
            top = {}
            for n in placed:
                if n[0] not in top or n[2] > top[n[0]][2]:
                    top[n[0]] = n
            placed = sorted(top.values())
        voice = poly.one_voice(placed)
        clef = TREBLE_8 if np.median([p for _, _, p in placed]) < LOW_VOICE else TREBLE
        out.append((name, Part(f"Vocals, {which}" + (", spare" if spare else ""), "Voc.", 52, [Staff(clef, [voice])], words=_rap(song, m) if which == "lead" else []), _log(ns, _count(voice), lag), None))
    return out

