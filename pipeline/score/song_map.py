"""The song map: the bars, beats, swing and keys that every part of the score is written on -> midi/score/song_map.json

Made from what SheetSage2-Refined hears (structure.py; kept in midi/score/structure.json), tidied so that it reads well:
  1. beats and bars follow the recording, also where its tempo moves;
  2. a bar as long as the song's main bar, but counted at half or double speed, is a main bar; two bars of 4/8 are one of 4/4. 6/8 or 12/8, between which the
     model wavers: 12/8 if a 6/8 bar would last under SHORT_BAR_S;
  3. if one time signature covers MAIN_SHARE of the song: odd bars, up to MAX_ODD bars' worth, that together last a whole number of main bars become main bars;
  4. bar 1 is the first full bar: a shorter one before it is a pickup (bar 0), a short last one is filled up;
  5. swing: sixteenths that lie, in the middle, beyond SWING of their eighth are written straight, with "swing" on the page;
  6. key signature: the model's, or the one that fits the notes KEY_BETTER better; the spelling with the fewest sharps or flats.

A position in the score is counted in quarters from bar 1 (negative in the pickup).
"""
import json
from collections import Counter

import numpy as np

from pipeline import notes, tempo, tuning

MAIN_SHARE, MAX_ODD, WHOLE, SAME_LENGTH = 0.75, 4.2, 0.12, 0.04
SHORT_BAR_S = 1.5                                             # 6/8 bars shorter than this are written in pairs, as 12/8
SWING, SWING_HITS = 0.62, 30                                  # 0.5 = straight, 0.67 = full swing
KEY_BETTER, KEY_NOTES = 0.05, 50                              # fewer notes than that don't overrule the model
PITCHED = ("bass_muscriptor_stem_clean.mid", "piano_muscriptor_clean.mid", "guitar_muscriptor_clean.mid", "other_dettato.mid", "vocals/vocals_lead.mid")
MAJOR = (0, 2, 4, 5, 7, 9, 11)
STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
MODE = {"major": 0, "dorian": 2, "phrygian": 4, "lydian": 5, "mixolydian": 7, "minor": 9, "locrian": 11}      # the tonic's place in the major scale with the same notes


# ---------------------------------------------------------------- bars

def _share_by_meter(bars, end) -> Counter:
    total = Counter()
    for b, nxt in zip(bars, [b[0] for b in bars[1:]] + [end]):
        total[tuple(b[1:])] += nxt - b[0]
    return total


def tidy(heard: list, end: float) -> tuple[list, dict]:
    """The bars as heard -> ([[start s, beats, unit]] after rules 2 and 3, what was done)."""
    bars, done = [[b["start"], b["beats"], b["unit"]] for b in heard], Counter()
    size = lambda b: b[1] / b[2]
    by = _share_by_meter(bars, end)
    total, long_bars = sum(by.values()), {round(b[0], 3) for b in bars if b[1:] == [12, 8]}
    compound = by[6, 8] + by[12, 8] >= MAIN_SHARE * total      # the model wavers between the two: first everything in 6/8
    if compound:
        stops = [b[0] for b in bars[1:]] + [end]
        bars = [half for b, e in zip(bars, stops) for half in ([[b[0], 6, 8], [(b[0] + e) / 2, 6, 8]] if b[1:] == [12, 8] else [b])]
    main = (6, 8) if compound else max(by, key=by.get)
    steady = compound or by[main] >= MAIN_SHARE * total
    spans = lambda: list(zip(bars, [b[0] for b in bars[1:]] + [end]))
    length = float(np.median([e - b[0] for b, e in spans() if tuple(b[1:]) == main]))
    if steady:
        out = []
        for b, e in spans():
            n, like = (e - b[0]) / length, size(b) * main[1] / main[0]
            if tuple(b[1:]) != main and abs(n - 1) < SAME_LENGTH and like in (0.5, 2):
                out.append([b[0], *main])
                done["counted at another speed"] += 1
            elif like == 1 and abs(n / 2 - 1) < SAME_LENGTH:
                out += [[b[0], *main], [(b[0] + e) / 2, *main]]
                done["counted at another speed"] += 1
            else:
                out.append(b)
        bars = out
    bars = _join(bars, [4, 8], [4, 4], done)
    k, double = 1, 2 if compound else 1                        # the limits are in full bars
    while steady and k < len(bars):
        j = k
        while j < len(bars) and tuple(bars[j][1:]) != main:
            j += 1
        if j == k or j == len(bars):
            k = j + 1
            continue
        n = (bars[j][0] - bars[k][0]) / length
        whole = round(n)
        if 1 <= whole and n < MAX_ODD * double and abs(n - whole) < WHOLE * double:
            done["odd bars evened"] += j - k
            bars[k:j] = [[bars[k][0] + q * (bars[j][0] - bars[k][0]) / whole, *main] for q in range(whole)]
            k += whole
        else:
            k = j
    if compound and length < SHORT_BAR_S:                      # pairs of 6/8 start where the model heard 12/8 start
        votes = [i % 2 for i, b in enumerate(bars) if round(b[0], 3) in long_bars]
        first = int(np.mean(votes) > 0.5) if votes else 0
        bars = bars[:first] + _join(bars[first:], [6, 8], [12, 8], done, forward=True)
    return bars, dict(done)


def _join(bars, half, whole, done, forward: bool = False) -> list:
    """Two half bars in a row -> one; a run's odd one out stays at its start (so pairs end at the next full bar), or at its end."""
    out, i = [], 0
    while i < len(bars):
        j = i
        while j < len(bars) and bars[j][1:] == half:
            j += 1
        run = bars[i:j]
        if not run:
            out.append(bars[i])
            i += 1
            continue
        odd = 0 if forward else len(run) % 2
        out += run[:odd]
        for k in range(odd, len(run) - 1, 2):
            out.append([run[k][0], *whole])
            done["half bars joined"] += 1
        if (len(run) - odd) % 2:
            out.append(run[-1])
        i = j
    return out


def quarters(bar) -> float:
    return bar[1] * 4 / bar[2]


def lay_out(bars: list, beats, first: float, last: float) -> tuple[list, list]:
    """(bars as {"number", "start", "beats", "unit", "at"}, points [[second, position]]); first and last: where the notes begin and end, which the bars are made to cover."""
    beats, bars = np.asarray(beats), [list(b) for b in bars]
    if len(bars) > 2 and quarters(bars[-1]) < quarters(bars[-2]):
        bars[-1][1:] = bars[-2][1:]
    pace = float(np.median(np.diff(beats)))                    # s per counted beat
    per_quarter = lambda bar: pace * (2 if bar[2] == 8 else 1)
    inner = [(bars[i + 1][0] - bars[i][0]) / quarters(bars[i]) for i in range(len(bars) - 1)]
    per_quarter_at = lambda i: float(np.median(inner[max(0, i - 4): i + 5])) if inner else per_quarter(bars[i])
    ends = [b[0] for b in bars[1:]] + [bars[-1][0] + quarters(bars[-1]) * per_quarter_at(len(inner) - 1)]
    while ends[-1] < last:
        bars.append([ends[-1], *bars[-1][1:]])
        ends.append(ends[-1] + quarters(bars[-1]) * per_quarter_at(len(inner) - 1))
    pickup = len(bars) > 1 and quarters(bars[0]) < quarters(bars[1])
    head, full = per_quarter_at(0), quarters(bars[1 if pickup else 0])
    while first < bars[0][0] - head / 8:                       # notes before the first bar line
        if pickup:                                             # first fill the pickup up to a whole bar
            bars[0] = [bars[1][0] - full * head, *bars[1][1:]]
            pickup = False
            continue
        unit = 4 / bars[0][2]
        need = np.ceil((bars[0][0] - first) / head / unit - 1 / 8)
        if need * unit < full:
            bars.insert(0, [bars[0][0] - need * unit * head, int(need), bars[0][2]])
            ends.insert(0, bars[1][0])
            pickup = True
            break
        bars.insert(0, [bars[0][0] - full * head, *bars[0][1:]])
        ends.insert(0, bars[1][0])
    at, points, out = -quarters(bars[0]) if pickup else 0.0, [], []
    for i, (b, e) in enumerate(zip(bars, ends)):
        out.append({"number": i if pickup else i + 1, "start": round(b[0], 4), "beats": b[1], "unit": b[2], "at": at})
        points.append([b[0], at])
        inside = beats[(beats > b[0] + 0.02) & (beats < e - 0.02)]
        for n in (b[1], 2 * b[1]):                             # the beats heard inside the bar, where their number is right
            if len(inside) == n - 1:
                points += [[float(t), at + quarters(b) * (k + 1) / n] for k, t in enumerate(inside)]
        at += quarters(b)
    points.append([ends[-1], at])
    return out, [[round(t, 4), q] for t, q in points]


# ---------------------------------------------------------------- swing and keys

def find_swing(hits, points, bars) -> dict:
    """{"ratio": the middle position of the sixteenths between the eighths, "hits", "swing": whether it is written as swing}."""
    t, q = np.array(points).T
    hits = np.asarray(hits)
    p = np.interp(hits[(hits > t[0]) & (hits < t[-1])], t, q)
    grid = lambda lag: np.mean(np.min([abs((p - lag) * k - np.round((p - lag) * k)) / k for k in (4, 3)], axis=0))
    lag = min(np.linspace(-0.08, 0.08, 33), key=grid)
    inside = ((p - lag) * 2) % 1
    off = inside[(inside > 0.3) & (inside < 0.8)]
    ratio = float(np.median(off)) if len(off) else 0.5
    simple = np.mean([b["unit"] == 4 for b in bars]) > 0.5
    return {"ratio": round(ratio, 3), "hits": len(off), "swing": bool(simple and len(off) >= SWING_HITS and ratio >= SWING)}


def fifths(tonic: int) -> int:
    """Sharps (+) or flats (-) of the major scale on this pitch class."""
    n = tonic * 7 % 12
    return n - 12 if n > 6 else n


def key_signatures(heard: list, pitched: list, bars: list) -> list:
    """[{"bar": index, "fifths", "heard", "in_scale"}]; a new entry only where the signature changes."""
    t, pc = np.array([n[0] for n in pitched]), np.array([n[2] % 12 for n in pitched])
    starts, out = np.array([b["start"] for b in bars]), []
    for k in heard:
        root, mode = k["key"].split(":")
        tonic = (STEP[root[0]] + root.count("#") - root.count("b") - MODE.get(mode, 0)) % 12
        here = pc[(t >= k["start"]) & (t < k["end"])] if len(t) else pc
        share = [float(np.isin(here, [(r + s) % 12 for s in MAJOR]).mean()) if len(here) else 0.0 for r in range(12)]
        best = int(np.argmax(share))
        if len(here) >= KEY_NOTES and share[best] >= share[tonic] + KEY_BETTER:
            tonic = best
        bar = 0 if not out else int(np.argmin(abs(starts - k["start"])))
        if not out or out[-1]["fifths"] != fifths(tonic):
            out.append({"bar": bar, "fifths": fifths(tonic), "heard": k["key"], "in_scale": round(share[tonic], 3)})
    return out


# ---------------------------------------------------------------- the file

class SongMap:
    """song_map.json, and the way from seconds to positions."""

    def __init__(self, data: dict):
        self.data, self.bars, self.keys = data, data["bars"], data["keys"]
        self.t, self.q = np.array(data["points"]).T
        self.ratio = data["swing"]["ratio"] if data["swing"]["swing"] else 0.5

    def position(self, seconds):
        """Quarters from bar 1, as played."""
        s = np.asarray(seconds, dtype=float)
        before, after = (self.q[1] - self.q[0]) / (self.t[1] - self.t[0]), (self.q[-1] - self.q[-2]) / (self.t[-1] - self.t[-2])
        p = np.interp(s, self.t, self.q)
        return p + np.minimum(s - self.t[0], 0) * before + np.maximum(s - self.t[-1], 0) * after

    def written(self, seconds, lag: float = 0.0):
        """The same as it is written: a constant lag (s) taken off, swung sixteenths straightened."""
        p = self.position(np.asarray(seconds, dtype=float) - lag) * 2
        eighth, r = np.floor(p), self.ratio
        x = p - eighth
        return (eighth + np.where(x < r, x / (2 * r), 0.5 + (x - r) / (2 * (1 - r)))) / 2

    def seconds(self, position):
        """When a played position sounds."""
        return np.interp(position, self.q, self.t)

    def quarter_s(self) -> float:
        return float(np.median(np.diff(self.t) / np.diff(self.q)))


def folder(song):
    return song.out_dir / "score"


def load(song) -> SongMap:
    f = folder(song) / "song_map.json"
    if not f.exists():
        raise SystemExit(f"{song.name}: no {f.relative_to(song.folder)}; run pipeline.score first")
    return SongMap(json.loads(f.read_text()))


def make(song, again: bool = False) -> SongMap:
    folder(song).mkdir(parents=True, exist_ok=True)
    kept, real = folder(song) / "structure.json", song.midi / "score" / "structure.json"
    if not again and not kept.exists() and real.exists():
        kept.write_bytes(real.read_bytes())                    # --out, stem aux: the mix is the same
    if again or not kept.exists():
        from pipeline.score import structure
        kept.write_text(json.dumps(structure.listen(song.mix, tuning.measure(song))))
    heard = json.loads(kept.read_text())
    drums = [n[0] for n in notes.read(tempo.drum_midi(song))[0]]
    pitched = [n for f in PITCHED if (song.out_dir / f).exists() for n in notes.read(song.out_dir / f)[0]]
    everything = drums + [n[0] for n in pitched]
    if len(heard["beats"]) < 8 or len(heard["bars"]) < 2 or not everything:
        raise SystemExit(f"{song.name}: no beats to write a score on")
    bars, done = tidy(heard["bars"], heard["beats"][-1])
    bars, points = lay_out(bars, heard["beats"], min(everything), max(everything))
    swing = find_swing(drums if len(drums) >= 4 * SWING_HITS else everything, points, bars)
    data = {"model": "SheetSage2-Refined 0.5.2", "bars": bars, "points": points, "swing": swing, "keys": key_signatures(heard["keys"], pitched, bars), "tidied": done}
    (folder(song) / "song_map.json").write_text(json.dumps(data))
    return SongMap(data)


def text(m: SongMap) -> str:
    runs = []
    for b in m.bars:
        s = f"{b['beats']}/{b['unit']}"
        if runs and runs[-1][0] == s:
            runs[-1][1] += 1
        else:
            runs.append([s, 1])
    sign = lambda n: f"{abs(n)} {'sharp' if n > 0 else 'flat'}{'s' if abs(n) != 1 else ''}" if n else "no sharps or flats"
    return (", ".join(f"{n} x {s}" for s, n in runs[:6]) + (f" ... ({len(runs)} stretches)" if len(runs) > 6 else "") + ("; pickup" if m.bars[0]["number"] == 0 else "")
            + ("; swing" if m.data["swing"]["swing"] else "") + "; " + ", ".join(f"{sign(k['fifths'])} from m{m.bars[k['bar']]['number']}" for k in m.keys))
