"""Stem aux, the alternative to the stem default (user, 2026-12-17): the stereo run's stems with the bass taken back from where it was misfiled.

    python -m pipeline.stem_aux results/<folder> [...]          # -> stems/tests/stem_aux/, six stems + unassigned.wav

For songs where the default's stems bleed into each other and sound unclear. To transcribe from it, give the other steps --stems aux.
Per 1 s block where P's bass is louder than the stereo run's bass (middle, by any amount) and within 30 dB of the mix, the missing bass
D = P's bass - the stereo run's is looked for in every other stem j: j's middle and side are each fitted on D and P's j, and the part following D moves to
bass (blocks crossfaded with a 1 s Hann). Where D explains 15% or more of that side fit, the side that neither explains goes to unassigned.
Only the stereo run's own audio moves: stems + unassigned add up exactly to its six stems. Runs on the CPU.
"""
import argparse
import sys

import numpy as np
import soundfile as sf
import torch

from pipeline.rebuild import REM_FLOOR
from pipeline.song import SIX, STEM_SETS, Song
from pipeline.spectral import HOP, fit_frames, fit_hann, istft, pooled_share, stft

AUDIBLE_DB = -30.0
CHUNK_S = 30


def build(song: Song):
    read = lambda p: sf.read(p, dtype="float32", always_2d=True)
    mix, sr = read(song.mix)
    six = {k: read(song.stereo_run(k))[0] for k in SIX}
    p = {k: read(song.mono_run(k))[0].mean(1) for k in SIX}
    n = min(len(mix), *(len(v) for v in six.values()), *(len(v) for v in p.values()))
    six, p, mix = {k: v[:n] for k, v in six.items()}, {k: v[:n] for k, v in p.items()}, mix[:n]
    S = lambda x: stft(x, "cpu")
    w, bl = fit_frames(sr), int(round(sr / HOP))
    Pb, Sb, M = S(p["bass"]), S(six["bass"].mean(1)), S(mix.mean(1))
    F, T = Pb.shape
    nb = T // bl
    eP, eS, eM = ((X.abs() ** 2)[:, :nb * bl].reshape(F, nb, bl).sum((0, 2)) for X in (Pb, Sb, M))
    fire = (eP > eS) & (10 * torch.log10(eP.clamp_min(1e-20) / eM.clamp_min(1e-20)) > AUDIBLE_DB)
    on = torch.zeros(T)
    on[:nb * bl] = fire.float().repeat_interleave(bl)
    k = torch.hann_window(bl + 2, periodic=False)[1:-1]
    k = k / k.sum()
    weight = torch.nn.functional.conv1d(on.view(1, 1, -1), k.view(1, 1, -1), padding=bl // 2)[0, 0, :T]
    D = Pb - Sb
    power = float(torch.stack([S(p[j]).abs().pow(2).mean() for j in SIX]).mean())
    lr = lambda m, s: np.stack([m + s, m - s], 1)
    bass_mid, bass_side, unassigned, out = torch.zeros_like(D), torch.zeros_like(D), torch.zeros_like(D), {}
    for j in [j for j in SIX if j != "bass"]:
        Sm, Ss, Pj = S(six[j].mean(1)), S((six[j][:, 0] - six[j][:, 1]) / 2), S(p[j])
        Em, Es, rest, share = torch.zeros_like(D), torch.zeros_like(D), torch.zeros_like(D), torch.zeros(F, T)
        for f0 in range(0, T, CHUNK_S * bl):                                # the fits are local: exact per piece
            f1 = min(T, f0 + CHUNK_S * bl)
            a, b = max(0, f0 - bl), min(T, f1 + bl)
            keep, regs = slice(f0 - a, f1 - a), torch.stack([D[:, a:b], Pj[:, a:b]])
            Em[:, f0:f1] = fit_hann(regs, Sm[:, a:b], w, power)[0][:, keep]
            E = fit_hann(regs, Ss[:, a:b], w, power)
            eD, eJ = E[0].abs() ** 2, E[1].abs() ** 2
            Es[:, f0:f1] = E[0][:, keep]
            rest[:, f0:f1] = (Ss[:, a:b] - E[0] - E[1])[:, keep]
            share[:, f0:f1] = pooled_share(eD, eD + eJ, sr)[:, keep]
        mid, side, loose = Em * weight, Es * weight, rest * (share >= REM_FLOOR).float() * weight
        bass_mid, bass_side, unassigned = bass_mid + mid, bass_side + side, unassigned + loose
        x = istft(loose, n)
        out[j] = six[j] - lr(istft(mid, n), istft(side, n)) - lr(np.zeros_like(x), x)
    out["bass"] = six["bass"] + lr(istft(bass_mid, n), istft(bass_side, n))
    x = istft(unassigned, n)
    out["unassigned"] = lr(np.zeros_like(x), x)
    d = song.audio / "tests" / STEM_SETS["aux"]
    d.mkdir(exist_ok=True)
    for name, x in out.items():
        sf.write(d / f"{name}.wav", x, sr, subtype="FLOAT")
    level = lambda x: 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-30)
    print(f"{song.name}: stem aux: bass taken back in {int(fire.sum())} of {nb} s; sum vs the stereo run's stems "
          f"{level(sum(out.values()) - sum(six.values())) - level(mix):.0f} dB; unassigned {level(out['unassigned']) - level(mix):.0f} dB vs the mix", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_grad_enabled(False)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    for s in ap.parse_args().songs:
        build(Song(s))


if __name__ == "__main__":
    main()
