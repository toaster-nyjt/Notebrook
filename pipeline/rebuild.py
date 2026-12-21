"""Step 1, second half: the stem default (separate.py runs it). P's middles + the stereo run's sides, so no instrument ends up in the wrong stem.

    python -m pipeline.rebuild results/<folder> [...]

The stereo run sometimes files a whole instrument in the wrong stem (a "switch", mostly the bass into `other`); the mono run P doesn't, but has no stereo
image. Any signal = middle (L + R) / 2 + side (L - R) / 2, so per stem:
  1. middle   P's, except where P lost part of a guitar / piano / bass, and the whole vocal (width_rule.py);
  2. side     the stereo run's, except in cells (1 s x band, BANDS) flagged as a switch from stem j to stem k:
       A        counting only bins where both runs clearly give one stem the most: of the energy the stereo run gives to j, P gives at least half to k;
       budget   j's share of the cell is 10 points or more above P's, and k's 10 points or more below;
       lenient  only k = bass, and only pairs that A / budget flag in 3 cells and 5 seconds or more: where j's side follows P's bass at least 5x better
                than it follows P's bass shifted in time (the chance level). Catches bass notes the other two miss.
     "P" here and in 3 = the finished middles from 1;
  3. routing  in a flagged cell j's side is fitted on P's j and P's k. The part that follows k goes to k. Of the rest, k gets its share if that is 15%
              or more; everything else leaves j for the unassigned stem.
The six stems + unassigned.wav add up to the mix as well as P does.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from pipeline import width_rule
from pipeline.song import SIX, STEM_SETS, find
from pipeline.spectral import HOP, N_FFT, fit_frames, fit_hann, istft, mean_power, pooled_share, stft, stft_stack

BANDS = [120, 250, 500, 1000, 2000, 4000, 8000]               # band edges, Hz
OWNER = 0.7                                                   # A: a stem owns a bin above this share of it
FLAG_SHARE = 0.5                                              # A: flag j -> k at this share
EVIDENCE = 0.05                                               # A: least evidence, share of the median cell
BUDGET_POINTS, BUDGET_RANGE_DB = 10.0, 30.0                   # budget: only bands within 30 dB of the second's loudest
ANCHOR_CELLS, ANCHOR_SECONDS = 3, 5
LENIENT_RATIO, LENIENT_SHARE = 5.0, 0.05                      # lenient: x chance, and at least 5% of j's side
LENIENT_FLOOR_DB = -35.0                                      # lenient: j's side within 35 dB of the mix
SHIFTS_S = np.linspace(3.0, 15.0, 16)                         # chance level: 16 time shifts, earlier and later
SHIFT_SILENT_DB, MIN_SHIFTS = -35.0, 4                        # a shift counts if P's bass isn't silent there; a cell needs 4
REM_FLOOR = 0.15                                              # k's share of the rest below this: unassigned
CHUNK_S = 30                                                  # routing in pieces of 30 s (GPU memory; exact)


class Grid:
    """Cells of band x 1 s: which cell each STFT bin belongs to, and sums per cell."""

    def __init__(self, T, sr, dev):
        f = torch.fft.rfftfreq(N_FFT, 1 / sr).to(dev)
        self.dev = dev
        self.band = torch.bucketize(f, torch.tensor(BANDS, device=dev, dtype=f.dtype))
        self.block = torch.arange(T, device=dev) // int(round(sr / HOP))
        self.nb, self.nt = len(BANDS) + 1, int(self.block.max()) + 1
        self.idx = (self.band[:, None] * self.nt + self.block[None, :]).reshape(-1)

    def sum(self, x, idx=None):
        return torch.zeros(self.nb * self.nt, device=self.dev).index_add_(0, self.idx if idx is None else idx, x.reshape(-1)).view(self.nb, self.nt)

    def spread(self, cells, frames=slice(None)):
        """(bands, seconds) -> (F, T)."""
        return cells[self.band][:, self.block[frames]]


def _not_self(J, dev):
    return ~torch.eye(J, dtype=torch.bool, device=dev)[:, :, None, None]


def detect_owner(sS, sP, e, grid):
    """Detector A. sS, sP: powers (6, F, T) of the stereo run's and P's middles; e: the stereo run's mix. Returns flags (j, k, band, second)."""
    J = sS.shape[0]
    own_s, own_p = sS.argmax(0), sP.argmax(0)
    e = e * ((sS.max(0).values > OWNER * sS.sum(0)) & (sP.max(0).values > OWNER * sP.sum(0)))
    C = torch.stack([torch.stack([grid.sum(e * (own_s == j) * (own_p == k)) for k in range(J)]) for j in range(J)])
    rows = C.sum(1, keepdim=True)
    return (C / rows.clamp_min(1e-20) >= FLAG_SHARE) & (rows > EVIDENCE * rows[rows > 0].median()) & _not_self(J, e.device)


def detect_budget(sS, sP, grid):
    ES, EP = (torch.stack([grid.sum(x) for x in s]) for s in (sS, sP))
    tS, tP = ES.sum(0), EP.sum(0)
    d = 100 * (ES / tS.clamp_min(1e-20) - EP / tP.clamp_min(1e-20))
    ok = (tS > tS.max(0, keepdim=True).values * 10 ** (-BUDGET_RANGE_DB / 10)) & (tP > 0)
    return (d[:, None] >= BUDGET_POINTS) & (d[None, :] <= -BUDGET_POINTS) & ok[None, None] & _not_self(len(sS), sS.device)


def anchors_into_bass(flags):
    """Pairs j -> bass that are flagged solidly. If bass -> j is solid too, only the stronger direction counts: a song rarely confuses two stems both ways."""
    strength = lambda j, k: (int(flags[j, k].any(0).sum()), int(flags[j, k].sum()))           # seconds, cells
    solid = lambda j, k: strength(j, k)[0] >= ANCHOR_SECONDS and strength(j, k)[1] >= ANCHOR_CELLS
    b = SIX.index("bass")
    return [(j, b) for j in range(6) if j != b and solid(j, b) and not (solid(b, j) and strength(b, j) > strength(j, b))]


def detect_lenient(Pm, S, pairs, grid, w, sr):
    J, F, T = S.shape
    out = torch.zeros(J, J, grid.nb, grid.nt, dtype=torch.bool, device=S.device)
    power = mean_power(Pm)
    mix = grid.sum(Pm.sum(0).abs() ** 2 + S.sum(0).abs() ** 2)
    per_second = torch.zeros(grid.nt, device=S.device).index_add_(0, grid.block, torch.ones(T, device=S.device))
    earlier = [int(round(s * sr / HOP)) for s in sorted(SHIFTS_S, reverse=True)]
    shifts, n = earlier + [-s for s in reversed(earlier)], len(SHIFTS_S)                    # far earlier ... near earlier, near later ... far later

    def shifted(x, s):                                                                      # s > 0 reads earlier P; zeros outside the song
        y = torch.zeros_like(x)
        if s >= 0:
            y[..., s:] = x[..., :T - s]
        else:
            y[..., :T + s] = x[..., -s:]
        return y

    def usable(s, k):
        inside = torch.zeros(grid.nt, device=S.device).index_add_(0, grid.block, shifted(torch.ones(T, device=S.device), s)) >= per_second
        return inside[None, :] & (grid.sum(shifted(Pm[k], s).abs() ** 2) >= 10 ** (SHIFT_SILENT_DB / 10) * mix)

    def explained(j, k, s, cells):
        """Energy of j's side that follows P's k shifted by s, per cell. Fitted only on the cells' bands and their seconds plus the window."""
        res, runs = torch.zeros(grid.nb, grid.nt, device=S.device), []
        for b in torch.nonzero(cells.any(0)).flatten().tolist():
            if runs and b - runs[-1][1] <= 2:
                runs[-1][1] = b
            else:
                runs.append([b, b])
        for b0, b1 in runs:
            f0 = max(0, int(torch.nonzero(grid.block == b0)[0]) - w)
            f1 = min(T, int(torch.nonzero(grid.block == b1)[-1]) + 1 + w)
            bins = torch.isin(grid.band, torch.nonzero(cells[:, b0:b1 + 1].any(1)).flatten())
            regs = torch.stack([shifted(Pm[j], s)[bins, f0:f1], shifted(Pm[k], s)[bins, f0:f1]])
            ex = fit_hann(regs, S[j][bins, f0:f1], w, power)[1].abs() ** 2
            m = torch.zeros_like(cells)
            m[:, b0:b1 + 1] = cells[:, b0:b1 + 1]
            res += grid.sum(ex, (grid.band[bins][:, None] * grid.nt + grid.block[None, f0:f1]).reshape(-1)) * m
        return res

    for j, k in pairs:
        side = grid.sum(S[j].abs() ** 2)
        e = grid.sum(fit_hann(torch.stack([Pm[j], Pm[k]]), S[j], w, power)[1].abs() ** 2)
        # chance level: the 16 neighbouring shifts with the most usable ones (ties: the earliest), without the gap below 3 s
        use = torch.stack([usable(s, k) for s in shifts])
        cs = torch.cat([torch.zeros_like(use[:1], dtype=torch.float), use.float().cumsum(0)])
        first = (cs[n:] - cs[:-n]).argmax(0)
        pos = torch.arange(2 * n, device=S.device)[:, None, None]
        use = use & (pos >= first[None]) & (pos < first[None] + n)
        count = use.sum(0)
        can = (count >= MIN_SHIFTS) & (e >= LENIENT_SHARE * side) & (side > 0) & (side >= 10 ** (LENIENT_FLOOR_DB / 10) * mix)
        chance = torch.zeros_like(side)
        for i, s in enumerate(shifts):
            chance += explained(j, k, s, use[i] & can) * (use[i] & can)
        hit = can & (e >= LENIENT_RATIO * (chance / count.clamp_min(1)))
        h, near = hit.float(), torch.zeros_like(side)                                       # a neighbouring band or second must agree
        near[1:] += h[:-1]
        near[:-1] += h[1:]
        near[:, 1:] += h[:, :-1]
        near[:, :-1] += h[:, 1:]
        out[j, k] = hit & (near > 0)
    return out


def _route_piece(Pm, S, flags, grid, frames, w, sr, power):
    J = S.shape[0]
    out, U = torch.zeros_like(S), torch.zeros_like(S[0])
    for j in range(J):
        to = [k for k in range(J) if bool(flags[j, k].any())]
        if not to:
            out[j] += S[j]
            continue
        cells = [grid.spread(flags[j, k], frames).float() for k in to]
        E = fit_hann(torch.stack([Pm[j]] + [Pm[k] * c for k, c in zip(to, cells)]), S[j], w, power)
        rest = S[j] - E.sum(0)
        en = E.abs() ** 2
        q = [pooled_share(en[i], en.sum(0), sr) * c for i, c in enumerate(cells, start=1)]
        flagged = torch.stack(cells).max(0).values
        left = 1 - torch.stack(q).sum(0)
        out[j] += E[0] + left * (1 - flagged) * rest                                        # j keeps its share only where nothing is flagged
        U += left * flagged * rest
        for i, k in enumerate(to):
            rk, low = q[i] * rest, (q[i] < REM_FLOOR).float()
            U += low * rk
            out[k] += E[i + 1] + rk * (1 - low)
    return out, U


def route(Pm, S, flags, grid, w, sr):
    """Sides (6, F, T) and the unassigned side (F, T). In pieces with a second of margin each side: the fit and the sums are local, so it's exact."""
    T, second = S.shape[-1], int(round(sr / HOP))
    power, out, U = mean_power(Pm), torch.zeros_like(S, device="cpu"), torch.zeros_like(S[0], device="cpu")       # kept off the GPU: 1.5 GB
    for f0 in range(0, T, CHUNK_S * second):
        f1 = min(T, f0 + CHUNK_S * second)
        a, b = max(0, f0 - second), min(T, f1 + second)
        o, u = _route_piece(Pm[..., a:b], S[..., a:b], flags, grid, slice(a, b), w, sr, power)
        out[..., f0:f1], U[..., f0:f1] = o[..., f0 - a:f1 - a], u[..., f0 - a:f1 - a]
    return out, U


def rebuild(folder: Path):
    t = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stems, out_dir = folder / "stems", folder / "stems" / "tests" / STEM_SETS["default"]
    read = lambda p: sf.read(p, dtype="float32", always_2d=True)[0]
    mix, sr = sf.read(stems / "00_original_mix.wav", dtype="float32", always_2d=True)
    n = len(mix)
    p_mid = {k: read(stems / "tests" / "P" / f"{k}.wav").mean(1) for k in SIX}
    s_mid, side = {}, {}
    for k in SIX:
        x = read(next(stems.glob(f"*_6stem_{k}.wav")))
        s_mid[k], side[k] = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    mid, u_mid, taken = width_rule.apply(s_mid, p_mid, dev)
    torch.cuda.empty_cache()

    Pm = stft_stack([mid[k] for k in SIX], dev)
    grid, w = Grid(Pm.shape[-1], sr, dev), fit_frames(sr)
    sS, total = [], 0
    for k in SIX:                                                                           # one at a time, powers only (GPU memory)
        X = stft(s_mid[k], dev)
        sS.append(X.abs() ** 2)
        total = total + X
    sS, sP = torch.stack(sS), Pm.abs() ** 2
    flags = detect_owner(sS, sP, total.abs() ** 2, grid) | detect_budget(sS, sP, grid)
    del sS, sP, total, X
    torch.cuda.empty_cache()
    S = stft_stack([side[k] for k in SIX], dev)                                             # not before: the detectors need the memory
    lenient = detect_lenient(Pm, S, anchors_into_bass(flags), grid, w, sr)
    torch.cuda.empty_cache()
    sides, U = route(Pm, S, flags | lenient, grid, w, sr)

    out_dir.mkdir(exist_ok=True)
    for i, k in enumerate(SIX):
        s = istft(sides[i].to(dev), n)
        sf.write(out_dir / f"{k}.wav", np.stack([mid[k] + s, mid[k] - s], axis=1), sr, subtype="FLOAT")
    u = istft(U.to(dev), n)
    sf.write(out_dir / "unassigned.wav", np.stack([u_mid + u, u_mid - u], axis=1), sr, subtype="FLOAT")
    seconds = lambda fl: {f"{SIX[j]} -> {SIX[k]}": torch.nonzero(fl[j, k].any(0)).flatten().tolist()
                          for j in range(6) for k in range(6) if fl[j, k].any()}
    (stems / "tests" / "rebuild.json").write_text(json.dumps({
        "middle_from_stereo_run_s": taken, "switched_s": seconds(flags), "lenient_s": seconds(lenient),
        "unassigned_side_db_vs_mix": round(float(10 * np.log10(2 * (u ** 2).mean() / (mix ** 2).sum(1).mean() + 1e-20)), 1),
        "seconds": round(time.perf_counter() - t, 1)}, indent=1))
    print(f"  stem default: {time.perf_counter() - t:.1f} s; middle from the stereo run: vocals"
          + "".join(f", {k} {len(v)} s" for k, v in taken.items()), flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    for s in ap.parse_args().songs:
        rebuild(find(s))


if __name__ == "__main__":
    main()
