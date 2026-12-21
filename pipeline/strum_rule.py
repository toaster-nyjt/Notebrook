"""Strum rule, guitar only (user, 2026-12-17): notes in bars that hold only near-silent, noisy strumming are removed.

A bar (4 beats at the song's tempo, from 0 s) counts when the stem there is at least 19 dB below its loud level (95th percentile of its 50 ms steps) AND pitched energy is
more than 9 dB below percussive energy (harmonic-percussive separation). Neither alone works: real choppy strumming is as noisy but loud, quiet real guitar is as
quiet but pitched.
"""
import numpy as np

QUIET_DB = 19.0
NOISY_DB = -9.0
SR, HOP = 22050, 512


def strum_bars(stem_wav, tempo_us: int) -> list[int]:
    """Bar numbers from 1."""
    import librosa
    import soundfile as sf
    x, sr = sf.read(stem_wav, always_2d=True)
    g = librosa.resample(x.mean(axis=1), orig_sr=sr, target_sr=SR)
    H, P = librosa.decompose.hpss(np.abs(librosa.stft(g, hop_length=HOP)))
    db = lambda y: 10 * np.log10(np.mean(y ** 2) + 1e-20)
    h = int(0.05 * SR)
    loud = np.percentile([db(g[i:i + h]) for i in range(0, len(g) - h, h)], 95)
    bar, fps, out = 4 * tempo_us / 1e6, SR / HOP, []
    for b in range(int(len(g) / SR / bar)):
        fa, fc = int(b * bar * fps), int((b + 1) * bar * fps)
        level = db(g[int(b * bar * SR):int((b + 1) * bar * SR)]) - loud
        with np.errstate(divide="ignore"):                     # a bar of digital silence: -inf, so flagged
            pitched = 10 * np.log10((H[:, fa:fc] ** 2).sum() / ((P[:, fa:fc] ** 2).sum() + 1e-20))
        if level <= -QUIET_DB and pitched < NOISY_DB:
            out.append(b + 1)
    return out


def apply(notes, bars, tempo_us: int) -> list:
    bar, bars = 4 * tempo_us / 1e6, set(bars)
    return [n for n in notes if int(n[0] // bar) + 1 not in bars]
