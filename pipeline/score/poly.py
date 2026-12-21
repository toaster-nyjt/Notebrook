"""Several notes at once on one staff: chords, and a second voice where notes are really held while others move. And the two hands of a keyboard part."""
import numpy as np

from pipeline.score import rhythm

HELD = 12                                                     # a note that goes on this long (a quarter) after the next one starts belongs to the held voice
REACH = 14                                                    # semitones one hand spans with ease
SIDE, MOVE, STRETCH = 0.02, 0.02, 3.0                         # per semitone on the other hand's side of middle C; per semitone a hand moves; per semitone beyond REACH
MIDDLE = 60


def on_grid(m, ns, simple: bool = False) -> tuple[list, float]:
    """Notes (start s, end s, pitch, ...) -> ([(start, end, pitch)] in UNITs, delay s). The same pitch twice on one line is one note."""
    ns = sorted(ns)
    starts = [n[0] for n in ns]
    lag = rhythm.find_lag(m, starts)
    at = rhythm.place(m, starts, lag, simple)
    ends = m.written(np.array([n[1] for n in ns]), lag) * rhythm.UNIT
    last = m.bars[-1]
    stop = round((last["at"] + last["beats"] * 4 / last["unit"]) * rhythm.UNIT)
    out = {}
    for n, a, e in zip(ns, at, ends):
        a = int(a)
        if a >= stop:
            continue
        z = min(stop, max(a + (3 if a % 3 == 0 else 4), int(np.round(e / 6)) * 6))
        out[a, n[2]] = max(z, out.get((a, n[2]), 0))
    return sorted((a, z, p) for (a, p), z in out.items()), lag


def _close(a: int, z: int, nxt: int) -> int:
    """The written end of something that starts at a, really stops at z, and is followed at nxt."""
    if a % 3 or nxt % 3 and nxt - a < rhythm.UNIT:             # inside a triplet: to the next note, or the end of the beat
        return min(nxt, (a // rhythm.UNIT + 1) * rhythm.UNIT)
    return nxt if z >= nxt - rhythm.CLOSE else z


def one_voice(notes: list, make=lambda p: {"pitch": p}) -> list:
    """Every chord lasts to the next one (or to its own end, if a rest follows)."""
    by = {}
    for a, z, p in notes:
        by.setdefault(a, {})[p] = z
    starts = sorted(by)
    return [(a, _close(a, max(by[a].values()), starts[i + 1] if i + 1 < len(starts) else max(by[a].values())), [make(p) for p in sorted(by[a])]) for i, a in enumerate(starts)]


def voices(notes: list) -> tuple[list, bool]:
    """([what moves, what is held, if anything], whether the held voice lies above)."""
    starts = sorted({a for a, _, _ in notes})
    following = dict(zip(starts, starts[1:] + [1 << 30]))
    held = [n for n in notes if n[1] - following[n[0]] >= HELD and n[0] % 3 == 0]
    if len(held) < 4:
        return [one_voice(notes)], False
    taken = set(held)
    moving = [n for n in notes if n not in taken]
    if not moving:
        return [one_voice(notes)], False
    return [one_voice(moving), one_voice(held)], bool(np.median([p for _, _, p in held]) > np.median([p for _, _, p in moving]))


def hands(notes: list) -> tuple[list, list]:
    """(right, left): for every moment the split that keeps each hand within reach, near its side and near where it was."""
    groups = {}
    for n in notes:
        groups.setdefault(n[0], []).append(n)
    starts = sorted(groups)
    best, back = {(None, None): 0.0}, []                       # state: (middle of the left hand, of the right hand)
    for a in starts:
        ps = sorted(groups[a], key=lambda n: n[2])
        pitch = [n[2] for n in ps]
        new, trace = {}, {}
        for k in range(len(ps) + 1):
            low, high = pitch[:k], pitch[k:]
            cost = SIDE * (sum(max(0, p - MIDDLE) for p in low) + sum(max(0, MIDDLE - p) for p in high))
            cost += STRETCH * sum(max(0, h[-1] - h[0] - REACH) for h in (low, high) if h)
            for (left, right), total in best.items():
                c = total + cost
                to = [left, right]
                for i, h in enumerate((low, high)):
                    if h:
                        middle = (h[0] + h[-1]) / 2
                        c += MOVE * abs(middle - to[i]) if to[i] is not None else 0
                        to[i] = middle
                state = tuple(to)
                if c < new.get(state, 1e18):
                    new[state], trace[state] = c, ((left, right), k)
        keep = sorted(new, key=new.get)[:24]
        best = {s: new[s] for s in keep}
        back.append((trace, ps))
    right, left, state = [], [], min(best, key=best.get) if best else None
    for trace, ps in reversed(back):
        state, k = trace[state]
        left += ps[:k]
        right += ps[k:]
    return sorted(right), sorted(left)
