"""Vocal step 2a: where the lead raps. Acts on the lead only -> rap_regions.json.

A song with at least 10 s of certain rap and 10 s of certain singing teaches itself which is which (learn.py). Every other song uses the fixed rule, on the FULL MIX:
  1. score = log-odds(rapping) - log-odds(singing), averaged over 4 s. A region starts above -3.5 and continues above -4.5; 5 s or more; gaps are not joined;
  2. the rap chance must reach 2% somewhere in it: where the detector hears neither, 1 compares two tiny numbers;
  3. edges: cut back to where the score averaged over 2 s crosses -3.5; the start then moves to the end of a pause of the lead within 1.5 s;
  4. the lead must have voice in it: within 30 dB of its loud level, pauses up to 3 s joined, 3 s or more.
In the file: blocked_s = regions without lead notes; rap_s / rap_bars = blocked and voice, the reported times; clips_s = the sung stretches (learned method only).
"""
import json

import numpy as np
import soundfile as sf

from pipeline import tempo
from pipeline.vocals import learn
from pipeline.vocals.detector import STEP, join, listen, true_runs
from pipeline.vocals.split import plan

START, CONTINUE, SMOOTH_S = -3.5, -4.5, 4.0
MIN_RAP = 0.02
EDGE_SMOOTH_S, SNAP_S, PAUSE_MIN_S = 2.0, 1.5, 0.25
MIN_REGION_S = 5.0
VOICE_DB, PAUSE_S, MIN_VOICE_S = 30.0, 3.0, 3.0


def score(t, p, smooth):
    """(times, score, rap chance) from 0 s on."""
    from scipy.ndimage import uniform_filter1d
    a, b = (np.clip(uniform_filter1d(p[:, i], round(smooth / STEP), mode="nearest"), 1e-5, 1 - 1e-5)[t >= 0] for i in (0, 1))
    return t[t >= 0], np.log(a / (1 - a)) - np.log(b / (1 - b)), a


def voice_spans(wav) -> tuple[list, float]:
    """(stretches with voice, length of the file)."""
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    h = int(0.1 * sr)
    n = len(y) // h
    lv = 10 * np.log10((y.mean(1)[:n * h].reshape(n, h).astype(float) ** 2).mean(1) + 1e-12)
    runs = [[a * .1, b * .1] for a, b in true_runs(lv > np.percentile(lv, 95) - VOICE_DB)]
    return [s for s in join(runs, PAUSE_S) if s[1] - s[0] >= MIN_VOICE_S], len(y) / sr


def _pause_ends(wav) -> list:
    from scipy.ndimage import uniform_filter1d
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    h = int(0.02 * sr)
    n = len(y) // h
    lv = 10 * np.log10(uniform_filter1d((y.mean(1)[:n * h].reshape(n, h).astype(float) ** 2).mean(1), 5) + 1e-12)
    return [b * .02 for a, b in true_runs(lv <= np.percentile(lv, 95) - VOICE_DB) if (b - a) * .02 >= PAUSE_MIN_S]


def fixed_rule(heard, wav) -> tuple[list, list]:
    """(blocked, rap)."""
    t, v, chance = score(*heard, SMOOTH_S)
    sharp, ends, (voice, dur), half = score(*heard, EDGE_SMOOTH_S)[1], _pause_ends(wav), voice_spans(wav), STEP / 2
    blocked, rap = [], []
    for i, j in true_runs(v > CONTINUE):
        a, b = t[i] - half, t[j - 1] + half
        if v[i:j].max() <= START or b - a < MIN_REGION_S or chance[(t >= a) & (t < b)].max() < MIN_RAP:
            continue
        k = np.flatnonzero((t >= a) & (t < b) & (sharp > START))
        if len(k):
            a, b = (a if a <= 0 else t[k[0]] - half), t[k[-1]] + half
            near = [e for e in ends if abs(e - a) <= SNAP_S]
            if near and a > 0:
                a = min(near, key=lambda e: abs(e - a))
        inside = [[max(a, x), min(b, y)] for x, y in voice if min(b, y) - max(a, x) >= MIN_VOICE_S]
        if inside:
            blocked.append([round(float(max(0, a)), 2), round(float(min(dur, b)), 2)])
            rap += [[round(float(x), 2), round(float(y), 2)] for x, y in inside]
    return blocked, rap


def load(song) -> dict:
    return json.loads(song.made("rap_regions.json").read_text())


def run(song, detector):
    parts = plan(song)["parts"]
    if "lead" not in parts:
        return
    wav = parts["lead"]["wav"]
    heard = listen(song.mix, detector)
    t, voiced, is_rap, sure_rap, sure_sung = learn.learn(heard, listen(wav, detector), wav)
    out = {"method": "fixed" if is_rap is None else "learned", "certain_rap_s": round(float(sure_rap), 1), "certain_sung_s": round(float(sure_sung), 1)}
    if is_rap is None:
        blocked, rap = fixed_rule(heard, wav)
    else:
        voice, dur = voice_spans(wav)
        blocked = [[max(0.0, a), min(dur, b)] for a, b in learn.spans(t, is_rap)]
        rap = [[round(max(a, x), 2), round(min(b, y), 2)] for a, b in blocked for x, y in voice if min(b, y) - max(a, x) >= learn.MIN_VOICE_S]
        out["clips_s"] = learn.sung_clips(t, voiced, is_rap, dur)
    bar = tempo.bar_s(song)
    out |= {"rap_s": rap, "rap_bars": [[round(1 + a / bar, 1), round(1 + b / bar, 1)] for a, b in rap], "blocked_s": blocked}
    (song.out_dir / "rap_regions.json").write_text(json.dumps(out))
    print(f"{song.name}: rap ({out['method']}): " + (", ".join(f"m{a:.0f}-{b:.0f}" for a, b in out["rap_bars"]) or "none"), flush=True)
