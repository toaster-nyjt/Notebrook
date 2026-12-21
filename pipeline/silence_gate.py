"""Silent-region gate (rule v2; user, 2026-12-17): no notes where the instrument's own stem is silent. Every pitched instrument uses it.

  1. The stem's level in 50 ms steps. Silent = more than 45 dB below its loud level (95th percentile of the steps), so a quiet stem gets its own threshold.
  2. A blip of at most 0.25 s between two silent stretches is bridged if it stays more than 10 dB below the loud level. A louder one is real playing
     and ends the silence.
  3. Only stretches of 0.75 s or more count.
  4. Notes starting in one are cut (also on a bridged blip), except in its last 50 ms, because MuScriptor's onsets are 10-40 ms early. Notes held into one stop there.
It looks only at the note's own stem, so playing together with other instruments never matters.
"""
import numpy as np
import soundfile as sf

STEP_S = 0.05
LOUD_PERCENTILE = 95
SILENT_DB = 45.0
BLIP_S, BLIP_MAX_DB = 0.25, 10.0
MIN_S = 0.75
END_TOLERANCE_S = 0.05


def silent_regions(stem_wav) -> tuple[list, float]:
    """([(start s, end s)], threshold dBFS)."""
    x, sr = sf.read(stem_wav, dtype="float32", always_2d=True)
    m = x.mean(axis=1)
    hop = int(round(STEP_S * sr))
    n = len(m) // hop
    db = 10 * np.log10((m[: n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(axis=1) + 1e-20)
    loud = float(np.percentile(db, LOUD_PERCENTILE))
    d = np.diff(np.r_[0, (db < loud - SILENT_DB).astype(int), 0])
    merged = []
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if merged and (a - merged[-1][1]) * STEP_S <= BLIP_S + 1e-9 and db[merged[-1][1]:a].max() < loud - BLIP_MAX_DB:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(float(a * STEP_S), float(b * STEP_S)) for a, b in merged if (b - a) * STEP_S >= MIN_S - 1e-9], loud - SILENT_DB


def _inside(start, regions) -> bool:
    return any(a <= start < b - END_TOLERANCE_S for a, b in regions)


def gate(notes, regions) -> tuple[list, list, list]:
    """(kept notes, cut notes, [(note, new end)] stopped)."""
    kept, cut, stopped = [], [], []
    for n in notes:
        if _inside(n[0], regions):
            cut.append(n)
            continue
        into = [a for a, _ in regions if n[0] < a < n[1]]
        if into:
            stopped.append((n, min(into)))
            n = (n[0], min(into)) + tuple(n[2:])
        kept.append(n)
    return kept, cut, stopped


def problems(notes, regions, tol=0.001) -> int:
    """Notes of a written file that still start in silence or sound into it."""
    return sum(_inside(n[0], regions) or any(n[0] < a < n[1] - tol for a, _ in regions) for n in notes)
