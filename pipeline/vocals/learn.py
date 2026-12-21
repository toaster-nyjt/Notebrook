"""Rap or singing, learned from the song itself (user, 2026-12-19): one fixed cut can't fit every song. Used by rap.py.

Certain moments, where the lead has voice and both inputs agree (chances averaged over 1 s):
  rap      full mix: score above -1.0 (rap odds 37% of singing's), and on the lead alone rap or speech beats singing;
  singing  full mix: score below -3.5 (3%), and on the lead alone singing beats both.
With 10 s of each: 45 numbers describe every moment (1 s of the lead: mean and spread of 20 MFCCs, and the pitch's height, spread, steadiness, movement and voiced share). A
logistic regression is taught on the certain moments and judges all of them every 0.1 s; each change between rap and singing costs 0.3, so blips don't count.
"""
import numpy as np
import soundfile as sf

from pipeline.vocals.detector import true_runs

SURE_RAP, SURE_SUNG, NEED_S = -1.0, -3.5, 10.0
CHANGE_COST = 0.3
MIN_VOICE_S = 0.4                                             # a sung clip needs this much voice
VOICE_DB = 30.0


def _features(wav):
    """(times every 0.1 s, voice?, the 45 numbers)."""
    import librosa
    import parselmouth
    from scipy.ndimage import uniform_filter1d
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    dur, y = len(y) / sr, y.mean(1).astype(float)
    p = parselmouth.Sound(y, sr).to_pitch_ac(0.01, 75, pitch_ceiling=800)
    f, tt = p.selected_array["frequency"], p.xs()
    m = np.where(f > 0, 69 + 12 * np.log2(np.maximum(f, 1) / 440), np.nan)
    h = int(0.01 * sr)
    n = len(y) // h
    lv = 10 * np.log10(np.convolve((y[:n * h].reshape(n, h) ** 2).mean(1), np.ones(4) / 4, "same") + 1e-12)
    lv = np.interp(tt, (np.arange(n) + .5) * .01, lv)
    loud = lv > np.percentile(lv, 95) - VOICE_DB
    v = np.isfinite(m) & loud
    move = np.ptp(np.lib.stride_tricks.sliding_window_view(np.pad(m, 5, constant_values=np.nan), 11), axis=1)
    move, m = np.where(np.isfinite(move), move, 9.0), np.nan_to_num(m)
    C = librosa.feature.mfcc(y=librosa.resample(y, orig_sr=sr, target_sr=16000), sr=16000, n_mfcc=20, hop_length=160, n_fft=512, n_mels=64)
    ft = np.arange(C.shape[1]) * .01
    on = np.interp(ft, tt, loud.astype(float)) > .5
    avg = lambda a: uniform_filter1d(a.astype(float), 100)
    t, cols = np.arange(.05, dur, .1), []
    w = avg(on) + 1e-3
    for c in C:
        a, b = avg(c * on) / w, avg(c * c * on) / w
        cols += [np.interp(t, ft, a), np.interp(t, ft, np.sqrt(np.maximum(b - a * a, 0)))]
    w = avg(v) + 1e-3
    a, b = avg(m * v) / w, avg(m * m * v) / w
    cols += [np.interp(t, tt, q) for q in (a, np.sqrt(np.maximum(b - a * a, 0)), avg(v & (move < .5)) / w, avg(np.minimum(move, 9) * v) / w, w)]
    return t, np.interp(t, ft, on.astype(float)) > .5, np.array(cols).T


def _teach(X, rap, sung):
    """Score per moment, > 0 = rap."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    i = np.r_[np.flatnonzero(rap)[::2], np.flatnonzero(sung)[::2]]
    net = make_pipeline(StandardScaler(), LogisticRegression(C=1e-2, class_weight="balanced", max_iter=800)).fit(X[i], rap[i])
    return net.decision_function(X)


def _decide(z, voiced):
    """Rap? per moment, with a cost per change (Viterbi)."""
    e = np.where(voiced, np.clip(z, -3, 3), 0) * .1
    c, back = np.zeros(2), np.zeros((len(e), 2), int)
    for i, x in enumerate(e):
        new = np.empty(2)
        for k in (0, 1):
            j = k if c[k] >= c[1 - k] - CHANGE_COST else 1 - k
            back[i, k], new[k] = j, c[j] - (CHANGE_COST if j != k else 0) + (x if k else -x)
        c = new
    out, k = np.empty(len(e), bool), int(c.argmax())
    for i in range(len(e) - 1, -1, -1):
        out[i], k = k, back[i, k]
    return out


def learn(mix_heard, lead_heard, wav):
    """(times, voice?, rap? or None with too few certain moments, certain rap s, certain singing s)."""
    from scipy.ndimage import uniform_filter1d
    logit = lambda q: np.log(np.clip(q, 1e-5, 1 - 1e-5) / (1 - np.clip(q, 1e-5, 1 - 1e-5)))
    t, voiced, X = _features(wav)
    smooth = lambda heard: (heard[0], [uniform_filter1d(heard[1][:, i], 10) for i in range(3)])
    tt, (a, b, _) = smooth(mix_heard)
    mix = np.interp(t, tt, logit(a) - logit(b))
    tt, (a, b, c) = smooth(lead_heard)
    own = np.interp(t, tt, logit(np.maximum(a, c)) - logit(b))
    rap, sung = voiced & (mix > SURE_RAP) & (own > 0), voiced & (mix < SURE_SUNG) & (own < 0)
    r, s = rap.sum() * .1, sung.sum() * .1
    return t, voiced, _decide(_teach(X, rap, sung), voiced) if min(r, s) >= NEED_S else None, r, s


def spans(t, on) -> list:
    return [[float(t[a] - .05), float(t[b - 1] + .05)] for a, b in true_runs(on)]


def sung_clips(t, voiced, rap, dur) -> list:
    """Sung stretches with enough voice, cut to where the voice is."""
    out = []
    for a, b in spans(t, ~rap):
        k = np.flatnonzero(voiced & (t >= a) & (t < b))
        if len(k) * .1 >= MIN_VOICE_S:
            out.append([max(0.0, a, float(t[k[0]]) - .15), min(dur, b, float(t[k[-1]]) + .3)])
    return out
