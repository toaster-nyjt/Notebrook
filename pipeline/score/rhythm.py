"""From played notes to written ones: which line of the grid each note starts on, how long it is written, and into which note values it is cut.

Start: every beat is divided into sixteenths or triplets, whichever explains its notes better. "Better" weighs how far a note is from the line against how often people write one there
(LINES, counted in 6,000 bass tabs): a note halfway between an eighth and a sixteenth is an eighth. In x/8 bars the eighth is divided in two.
Positions are quarters from bar 1, kept as whole numbers of UNIT (1/12 quarter), so sixteenths and triplets are both exact.
"""
import numpy as np

UNIT = 12                                                     # per quarter
LINES = {0: 0.42, 6: 0.355, 3: 0.095, 9: 0.106}                                              # place in the beat (in UNITs): share of notes written there
SIMPLE_LINES = {0: 0.50, 6: 0.44, 3: 0.03, 9: 0.03}                                           # for singing: sixteenths only where nothing simpler is near
TRIPLET_LINES = {0: 0.40, 4: 0.30, 8: 0.30}                                                  # the same inside a beat of triplets
TRIPLET_BEAT = 3.5                                            # what calling a beat triplets costs, once: few beats are
SIGMA_MS = (8.0, 30.0)                                        # how far notes are from their lines: measured per part, within these limits
FAR = 6.0                                                     # the distance of one note costs no more than this: one bad note must not turn a beat into triplets
TRIPLET_NOTES = 2                                             # a beat becomes triplets only with this many notes off the beat's start
MAX_LAG_S = 0.06
CLOSE = 3                                                     # a rest this short (a sixteenth) after a note is closed
STRAIGHT, TRIPLET = (0, 3, 6, 9, 12), (0, 4, 8, 12)


def find_lag(m, starts) -> float:
    """The constant delay of a part against the song map, in seconds."""
    if len(starts) < 20:
        return 0.0
    q, cell = m.quarter_s(), 0.25
    def off(lag):
        w = m.written(starts, lag)
        return np.mean(np.minimum(abs(w / cell - np.round(w / cell)) * cell * q, 0.03))
    lags = np.arange(-MAX_LAG_S, MAX_LAG_S + 1e-9, 0.0025)
    scores = np.array([off(x) for x in lags])
    best = scores.min()
    return float(lags[np.argmin(np.where(scores <= best + 5e-4, abs(lags), 9))])                     # of equally good ones the smallest


def place(m, starts, lag: float, simple: bool = False) -> np.ndarray:
    """The written start of each note, in UNITs from bar 1. simple: prefer eighths (voices)."""
    w = m.written(np.asarray(starts), lag) * UNIT
    ms = m.quarter_s() * 1000 / UNIT                           # per UNIT
    near = abs(w / 3 - np.round(w / 3)) * 3 * ms
    sigma = float(np.clip(1.4826 * np.median(near), *SIGMA_MS)) if len(w) else SIGMA_MS[1]
    edges, unit = np.array([b["at"] for b in m.bars]) * UNIT, np.array([b["unit"] for b in m.bars])
    bar = np.clip(np.searchsorted(edges, np.round(w / 3) * 3 + 1e-6, side="right") - 1, 0, len(edges) - 1)
    beat = np.where(unit[bar] == 4, edges[bar] + np.floor((w - edges[bar]) / UNIT) * UNIT, np.floor(w / 6) * 6)
    out = np.zeros(len(w), int)
    for b in np.unique(beat):
        idx = np.flatnonzero(beat == b)
        x = w[idx] - b
        if unit[bar[idx[0]]] == 8:
            out[idx] = b + np.round(x / 3) * 3
            continue
        def fit(lines, share):
            cost = (((x[:, None] - np.array(lines)) * ms / sigma) ** 2) / 2 - np.log([share[k % UNIT] for k in lines])
            pick = cost.argmin(1)
            return np.minimum(cost[np.arange(len(x)), pick], FAR).sum(), np.array(lines)[pick]
        straight, triplet = fit(STRAIGHT, SIMPLE_LINES if simple else LINES), fit(TRIPLET, TRIPLET_LINES)
        off = len({int(v) for v in triplet[1] if v % UNIT})
        out[idx] = b + (triplet[1] if off >= TRIPLET_NOTES and triplet[0] + TRIPLET_BEAT < straight[0] else straight[1])
    return out


def lengths(m, starts, ends, at, stop: int, lag: float) -> np.ndarray:
    """Written ends in UNITs for notes of one voice (at = written starts, rising): a note lasts to the next one unless a rest longer than CLOSE is really heard."""
    w = m.written(np.asarray(ends), lag) * UNIT
    nxt = np.r_[at[1:], stop]
    out = np.zeros(len(at), int)
    for i, (a, e, n) in enumerate(zip(at, w, nxt)):
        in_triplet = (a % 3 != 0) or (n % 3 != 0 and n - a < UNIT)
        step = 4 if in_triplet else 6 if n - a > 6 else 3
        z = a + max(step, int(np.round((e - a) / step)) * step)
        if step == 6 and a % 6:                                # a note that starts on a sixteenth ends on an eighth line
            z = int(np.round(e / 6)) * 6
            z = z if z > a else a + 3
        out[i] = n if n - z <= CLOSE + in_triplet else z
    return out


# ---------------------------------------------------------------- note values

VALUES = {48: ("whole", 0), 36: ("half", 1), 24: ("half", 0), 18: ("quarter", 1), 12: ("quarter", 0), 9: ("eighth", 1), 6: ("eighth", 0), 3: ("16th", 0)}
IN_TRIPLET = {8: ("quarter", 0), 4: ("eighth", 0), 2: ("16th", 0)}


def pulses(beats: int, unit: int) -> list[int]:
    """The counted groups of a bar, in UNITs: quarters in x/4; dotted quarters in 6/8, 9/8, 12/8; in 5/8, 7/8 ... pairs of eighths with a three at the end."""
    if unit == 4:
        return [UNIT] * beats
    if beats % 3 == 0:
        return [18] * (beats // 3)
    if beats % 2 == 0:
        return [UNIT] * (beats // 2)
    return [UNIT] * ((beats - 3) // 2) + [18] if beats >= 3 else [6] * beats


def cut(a: int, z: int, beats: int, unit: int, rest: bool = False) -> list[tuple[int, int]]:
    """[a, z) inside one bar (UNITs from its start) -> [(start, length)], each one a note value that shows where the beats are."""
    groups = np.cumsum([0] + pulses(beats, unit)).tolist()
    full = groups[-1]
    out = []
    while a < z:
        if a == 0 and z >= full and (rest or full in VALUES):
            return out + [(0, full)]
        here = next(i for i in range(len(groups) - 1) if groups[i] <= a < groups[i + 1])
        left, right = groups[here], groups[here + 1]
        triplet = unit == 4 and ((a - left) % 3 != 0 or ((z - left) % 3 != 0 and z < right))
        if triplet:
            e = min(z, right)
            n = next(v for v in (8, 4, 2) if v <= e - a)
        elif a == left:
            limit = full if unit == 4 and a == 0 else z
            if unit == 4 and beats == 4 and a != 0:            # the middle of a 4/4 bar stays visible, but a half note on 2 is common
                limit = 24 if a == 12 and z > 36 else z
            ends = [g for g in groups if a < g <= min(z, limit)]
            whole = [g - a for g in ends if (g - a) in VALUES]
            if rest:
                whole = [v for v in whole if v == right - a or (unit == 4 and v == 24 and a % 24 == 0)]
            n = max(whole) if whole else 0
            if unit == 4 and not rest and z - a == 18 and a % 24 in (0, 12) and (a % 48 != 12 or beats != 4):
                n = 18                                         # dotted quarter on a strong beat
            if not n:
                n = next(v for v in (18, 12, 9, 6, 3) if v <= min(z, right) - a)
            if rest and n == 9:
                n = 6
        else:
            inside = a - left
            e = min(z, right)
            if unit == 4 and not rest and inside == 6 and z - a >= 12 and here + 1 < len(groups) - 1 and not (beats == 4 and right == 24):
                n = 12                                         # eighth, quarter, eighth: the plain syncopation
            else:
                n = next(v for v in (12, 9, 6, 3) if v <= e - a and (v != 9 or inside % 6 == 3 and not rest) and (v != 6 or inside % 3 == 0) and (v != 12 or unit == 8 and inside % 6 == 0))
        out.append((a, n))
        a += n
    return out
