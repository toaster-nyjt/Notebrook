"""Notes and MIDI files. A note is (start s, end s, pitch, velocity, GM program, is_drum); times are the recording's, from its first sample."""
import io
from pathlib import Path

import mido

TICKS = 960                                                   # per beat
BAR_OFFSET_MARKER = "muscriptor:bar_offset="                  # MuScriptor delays every note so that bar 1 starts on a downbeat; a DAW ignores the marker


def read(src) -> tuple[list, float]:
    """Notes of a MIDI file (path or bytes), and MuScriptor's bar offset in seconds (0 without its marker)."""
    t, prog, on, out, offset = 0.0, {}, {}, [], 0.0
    for msg in mido.MidiFile(file=io.BytesIO(src)) if isinstance(src, bytes) else mido.MidiFile(src):
        t += msg.time
        if msg.is_meta and msg.type == "marker" and msg.text.startswith(BAR_OFFSET_MARKER):
            offset = float(msg.text[len(BAR_OFFSET_MARKER):])
        elif msg.type == "program_change":
            prog[msg.channel] = msg.program
        elif msg.type == "note_on" and msg.velocity > 0:
            on.setdefault((msg.channel, msg.note), []).append((t, msg.velocity))
        elif msg.type in ("note_on", "note_off") and on.get((msg.channel, msg.note)):
            start, vel = on[(msg.channel, msg.note)].pop(0)
            out.append((start, max(t, start + 1e-3), msg.note, vel, prog.get(msg.channel, 0), msg.channel == 9))
    return out, offset


def write(notes, path: Path, tempo_us: int, names: dict) -> list:
    """One track per (program, is_drum), named by names[(program, is_drum)]: a DAW shows track names, not program numbers. Returns the notes read back."""
    mf = mido.MidiFile(ticks_per_beat=TICKS)
    mf.tracks.append(mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=tempo_us, time=0),
                                     mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0)]))
    tick = lambda s: round(s * 1e6 / tempo_us * TICKS)
    groups = {}
    for n in notes:
        groups.setdefault((n[4], n[5]), []).append(n)
    for i, ((program, drum), ns) in enumerate(sorted(groups.items())):
        ch = 9 if drum else [c for c in range(16) if c != 9][i % 15]
        ev = []
        for s, e, p, v, _, _ in ns:
            a, b = tick(s), max(tick(e), tick(s) + 1)
            ev += [(a, 1, p, v), (b, 0, p, 0)]
        ev.sort(key=lambda x: (x[0], x[1]))                    # note-offs before note-ons at the same tick
        track = mido.MidiTrack([mido.Message("program_change", channel=ch, program=program, time=0)])
        if (program, drum) in names:
            track.insert(0, mido.MetaMessage("track_name", name=names[(program, drum)], time=0))
        last = 0
        for at, _, p, v in ev:
            track.append(mido.Message("note_on", channel=ch, note=p, velocity=v, time=at - last))
            last = at
        mf.tracks.append(track)
    mf.save(str(path))
    back = read(path)[0]
    assert len(back) == len(notes), f"{path}: {len(notes)} notes written, {len(back)} read back"
    return back


def tempo_of(path: Path) -> int:
    """Microseconds per beat."""
    return next(m.tempo for m in mido.MidiFile(path).tracks[0] if m.type == "set_tempo")


# ---------------------------------------------------------------- merges: after the silence gate, per track and pitch

DUPLICATE_S = 0.020
BURST_SIXTEENTHS = 0.85


def burst_limit(tempo_us: int) -> float:
    return BURST_SIXTEENTHS * tempo_us / 1e6 / 4


def merge(notes, limit: float) -> tuple[list, int]:
    """Same-pitch notes starting less than limit apart become one: first start, latest end, first velocity; each note is compared with the previous one's
    start, so chains join. Returns (notes, how many disappeared)."""
    groups, out = {}, []
    for n in notes:
        groups.setdefault((n[4], n[5], n[2]), []).append(n)
    for ns in groups.values():
        ns.sort()
        cur, last = list(ns[0]), ns[0][0]
        for n in ns[1:]:
            if n[0] - last < limit:
                cur[1] = max(cur[1], n[1])
            else:
                out.append(tuple(cur))
                cur = list(n)
            last = n[0]
        out.append(tuple(cur))
    return sorted(out), len(notes) - len(out)


def merge_repeats(notes, tempo_us: int) -> tuple[list, int, int]:
    """Duplicates (under 20 ms: MuScriptor writing one note under two labels), then bursts (under 0.85 of a sixteenth: one chord struck again and again).
    The burst limit follows the tempo, so real sixteenths stay apart. Returns (notes, duplicates, burst notes removed)."""
    one, dups = merge(notes, DUPLICATE_S)
    out, bursts = merge(one, burst_limit(tempo_us))
    return out, dups, bursts


def close_repeats_left(notes, limit: float, tol=0.001) -> int:
    groups = {}
    for n in notes:
        groups.setdefault((n[4], n[5], n[2]), []).append(n[0])
    return sum(1 for v in groups.values() for x, y in zip(sorted(v), sorted(v)[1:]) if y - x < limit - tol)
