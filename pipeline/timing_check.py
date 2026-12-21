"""Does a transcription sit on the audio? Looks for a constant delay between the notes and their stem (the user's rule: for every transcription).

The notes' starts are slid over the stem's onset strength, -2 to +2 s in 5 ms steps; the best fit is the lag (> 0 = notes late). Also for each half: a wrong time
scale would show as a drift. Normal: 10-45 ms early. Rhythmic music also fits a beat away, so the next best are kept too. It needs sharp attacks: on slow
strings or pads the answer means nothing. Report only.
"""
import numpy as np

RANGE_S, STEP_S = 2.0, 0.005
MIN_NOTES = 20                                                # fewer distinct starts: no answer


def lag(stem_wav, starts) -> dict:
    """{"lags_ms": [[lag, score] x 3], "halves_ms": [first, second]}; empty list / None where there are too few notes."""
    import librosa
    sr, hop = 22050, 64
    y, _ = librosa.load(stem_wav, sr=sr, mono=True)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    env = (env - env.mean()) / max(env.std(), 1e-12)
    t = np.arange(len(env)) * hop / sr
    lags = np.arange(-RANGE_S, RANGE_S + STEP_S / 2, STEP_S)
    starts = np.unique(np.round(np.asarray(starts, float), 4))

    def best(on, top):
        if len(on) < MIN_NOTES:
            return []
        c = np.array([np.mean(np.interp(on - s, t, env)) for s in lags])
        peaks = [i for i in range(1, len(c) - 1) if c[i] >= c[i - 1] and c[i] >= c[i + 1]]
        return [[round(float(lags[i]) * 1000), round(float(c[i]), 2)] for i in sorted(peaks, key=lambda i: -c[i])[:top]]

    mid = len(y) / sr / 2
    halves = [best(starts[q], 1) for q in (starts < mid, starts >= mid)]
    return {"lags_ms": best(starts, 3), "halves_ms": [h[0][0] if h else None for h in halves]}


def text(r: dict) -> str:
    return f"{r['lags_ms'][0][0]:+d} ms" if r["lags_ms"] else "too few notes"
