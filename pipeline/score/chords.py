"""Tablature for chords and lines on a fretted instrument (the guitar): which notes of a chord one hand can hold, and on which strings.

A way to play a chord puts every note on its own string, with the fretted ones under four frets (five from the 7th fret up). Every way has a cost, and so has getting from one to the next; the
cheapest way through the part is taken. The weights (W) were fitted on guitar tabs people wrote.
"""
import itertools
from collections import Counter
from functools import lru_cache

import numpy as np

GUITAR = (64, 59, 55, 50, 45, 40)                             # string 1 first, sounding
DROP_D = (64, 59, 55, 50, 45, 38)
FRETS, WAYS = 20, 40
W = {"fret": 0.01, "open": 0.0, "span": 0.0, "skip": 0.833, "high": 0.017, "fingers": 0.157, "any move": 0.067, "move": 0.3, "string": 0.0, "rest": 2.1}
DIFFERENT = 2.0                                               # a bar that returns, played in another way than it usually is


@lru_cache(None)
def ways(pitches: tuple, tuning: tuple) -> list:
    """[(((string from 0, fret), ...) in the pitches' order, features, hand positions)]; empty if one hand can't play them together."""
    options = [[(s, p - o) for s, o in enumerate(tuning) if 0 <= p - o <= FRETS] for p in pitches]
    out = []
    for way in itertools.product(*options) if len(pitches) <= len(tuning) else []:
        strings = [s for s, _ in way]
        if len(set(strings)) < len(strings):
            continue
        held = sorted(f for _, f in way if f)
        low, high = (held[0], held[-1]) if held else (0, 0)
        if high - low > (4 if low >= 7 else 3):
            continue
        fingers = len(held) - (held.count(low) - 1 if held else 0)                            # the first finger can lie across the lowest fret
        if fingers > 4:
            continue
        features = np.array([sum(held), len(way) - len(held), high - low, max(strings) - min(strings) + 1 - len(strings), max(0, low - 9), max(0, fingers - 3)], float)
        hands = range(max(1, high - 3), low + 1) if held else range(1, 16)
        out.append((way, features, tuple(hands) or (low,)))
    out.sort(key=lambda w: w[1] @ (1, 0, 3, 2, 3, 5))
    return out[:WAYS]


def playable(pitches, tuning) -> list:
    """The notes of a chord one hand can hold: the lowest and the highest stay, doubled octaves go first, then the inner notes that make it impossible."""
    ps = sorted({p for p in pitches if tuning[-1] <= p <= tuning[0] + FRETS})
    while ps and not ways(tuple(ps), tuning):
        inner = ps[1:-1] or ps[:1]
        doubled = [p for p in inner if any(q != p and (q - p) % 12 == 0 for q in ps)]
        left = [[q for q in ps if q != p] for p in (doubled or inner)]
        ps = next((x for x in left if ways(tuple(x), tuning)), left[len(left) // 2])
    return ps


def finger(chords: list, starts, tuning, bars=None, weights=None) -> list:
    """[[(string from 1, fret) per pitch]] for playable chords [(pitches rising)]; starts in quarters; bars as in tab.finger."""
    w = weights or W
    emission = np.array([w["fret"], w["open"], w["span"], w["skip"], w["high"], w["fingers"]])
    states = {}
    def of(chord):
        if chord not in states:
            ws = ways(chord, tuning)
            k = [(i, h) for i, (_, _, hands) in enumerate(ws) for h in hands]
            cost = np.array([ws[i][1] @ emission for i, _ in k])
            states[chord] = (ws, np.array([i for i, _ in k]), np.array([h for _, h in k], float), np.array([np.mean([s for s, _ in ws[i][0]]) for i, _ in k]), cost)
        return states[chord]
    def cheapest(extra):
        layers, back, total = [of(tuple(c)) for c in chords], [], None
        for i, (_, which, hand, middle, cost) in enumerate(layers):
            here = cost + (DIFFERENT * (which != extra[i]) if extra is not None else 0)
            if i:
                _, _, hand0, middle0, _ = layers[i - 1]
                gap = abs(hand0[:, None] - hand[None])
                ease = w["rest"] if starts[i] - starts[i - 1] >= 2 else 1.0
                way = total[:, None] + ease * ((gap > 0) * w["any move"] + gap * w["move"]) + w["string"] * abs(middle0[:, None] - middle[None])
                back.append(way.argmin(0))
                here = here + way.min(0)
            total = here
        at, picks = int(total.argmin()), []
        for i in range(len(layers) - 1, -1, -1):
            picks.append(int(layers[i][1][at]))
            if i:
                at = int(back[i - 1][at])
        return picks[::-1]
    if not chords:
        return []
    picks = cheapest(None)
    if bars is not None:
        content = {}
        for (bar, at), c in zip(bars, chords):
            content.setdefault(bar, []).append((at, tuple(c)))
        where = [(tuple(content[bar]), at) for bar, at in bars]
        for _ in range(2):
            votes = {}
            for x, p in zip(where, picks):
                votes.setdefault(x, Counter())[p] += 1
            picks = cheapest([votes[x].most_common(1)[0][0] for x in where])
    return [[(s + 1, f) for s, f in of(tuple(c))[0][p][0]] for c, p in zip(chords, picks)]
