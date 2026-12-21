"""Tablature for a single line on a bass: a string and a fret for every note.

The hand covers four frets and is moved as little as possible; open strings cost it nothing to reach but break its position. The cheapest way through the whole part is taken. The
weights were fitted on 500 bass tabs people wrote and tested on 1,500 others, by other artists: it picks the same string as the person for 64% of the notes that have a choice. Two
people who tab the same song agree on 65%.
"""
from collections import Counter

import numpy as np

STANDARD = (43, 38, 33, 28)                                   # string 1 first (G D A E), sounding pitch
DROP_D = (43, 38, 33, 26)
FIVE = (43, 38, 33, 28, 23)
NAMES = {STANDARD: "standard", DROP_D: "drop D", FIVE: "5 strings"}
FRETS, HANDS = 20, 17                                         # the hand's first finger is on fret 1-17
FEW = 0.03                                                    # notes below the E string, if fewer than this, go up an octave instead of asking for another tuning

OPEN, FRET = 0.448, 0.015
MOVE, MOVE_FRET, MOVE_IN_REST = 0.157, 0.282, 0.738           # per move, per fret moved; times this after a rest of two quarters or more
STRING = 0.309                                                # per string crossed
STRETCH = 0.663                                               # four frets in the lowest positions
HIGH, LOW_STRING = 0.019, 0.039                               # per fret above the 9th; per fret above the 4th on any string but the highest
DIFFERENT = 2.0                                               # a bar that returns, played on other strings than it usually is
OPEN_WHILE_HIGH, ELSEWHERE = 0.038, 0.3                       # per fret the hand is above the 5th; the same pitch again on another string


def choose_tuning(pitches) -> tuple:
    """What most players have, if the part allows it: a standard 4-string; one string tuned down; then a 5-string."""
    p = np.asarray(pitches)
    if not len(p) or np.mean(p < STANDARD[-1]) < FEW:
        return STANDARD
    return DROP_D if np.mean(p < DROP_D[-1]) < FEW else FIVE


def reachable(pitch: int, tuning) -> int:
    """The pitch, or the same note in the nearest octave the instrument has."""
    while pitch < tuning[-1]:
        pitch += 12
    while pitch > tuning[0] + FRETS:
        pitch -= 12
    return pitch


def finger(pitches, starts, tuning, bars=None) -> list[tuple[int, int]]:
    """[(string from 1, fret)] for a line; starts in quarters. With bars (the bar each note starts in, and where in it): bars with the same notes get the same places, so a riff is learned once."""
    p, t = np.asarray(pitches, int), np.asarray(starts, float)
    if not len(p):
        return []
    places = _cheapest(p, t, tuning, np.zeros((len(p), len(tuning))))
    if bars is None:
        return places
    content, where = {}, []
    for (bar, at), pitch in zip(bars, p):
        content.setdefault(bar, []).append((at, int(pitch)))
    for (bar, at), pitch in zip(bars, p):
        where.append((tuple(content[bar]), at, int(pitch)))
    for _ in range(2):
        votes = {}
        for w, (string, _) in zip(where, places):
            votes.setdefault(w, Counter())[string] += 1
        usual = [votes[w].most_common(1)[0][0] - 1 for w in where]
        places = _cheapest(p, t, tuning, DIFFERENT * (np.arange(len(tuning))[None] != np.array(usual)[:, None]))
    return places


def _cheapest(p, t, tuning, extra) -> list[tuple[int, int]]:
    """extra: more cost per note and string."""
    hands, n = np.arange(1, HANDS + 1), len(tuning)
    string, hand = np.repeat(np.arange(n), HANDS), np.tile(hands, n)
    moved, crossed = abs(hand[:, None] - hand[None]), abs(string[:, None] - string[None])
    def place(i):
        fret = p[i] - np.array(tuning)[string]
        finger_at = fret - hand
        held = FRET * fret + HIGH * np.maximum(fret - 9, 0) + np.where(string > 0, LOW_STRING * np.maximum(fret - 4, 0), 0) + np.where((finger_at == 3) & (hand < 5), STRETCH, 0)
        cost = np.where(fret == 0, OPEN + OPEN_WHILE_HIGH * np.maximum(hand - 5, 0), np.where((finger_at >= 0) & (finger_at <= 3), held, np.inf))
        return np.where((fret < 0) | (fret > FRETS), np.inf, cost + extra[i, string])
    total, back = place(0), []
    for i in range(1, len(p)):
        ease = MOVE_IN_REST if t[i] - t[i - 1] >= 2 else 1.0
        step = ease * np.where(moved > 0, MOVE + MOVE_FRET * moved, 0) + STRING * crossed + (ELSEWHERE * (crossed > 0) if p[i] == p[i - 1] else 0)
        way = total[:, None] + step
        back.append(way.argmin(0))
        total = way.min(0) + place(i)
    at, out = int(total.argmin()), []
    for i in range(len(p) - 1, -1, -1):
        out.append((int(string[at]) + 1, int(p[i] - tuning[string[at]])))
        if i:
            at = int(back[i - 1][at])
    return out[::-1]
