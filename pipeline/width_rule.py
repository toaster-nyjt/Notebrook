"""Where the mono run P lost part of a guitar, piano or bass, take that stem's middle from the stereo run (part of rebuild.py).

Per 1 s Hann block (0.5 s steps) and stem k in TARGETS, with D = the stereo run's middle of k - P's k:
  trigger   P's stem at least TRIGGER_DB below the stereo run's, which is within ACTIVE_DB of the mix;
  found     the share of D that sits in P's other stems. CUT or more: P has the sound elsewhere, the two runs filed it differently: keep P.
            Less: P really lost it: take the stereo run's.
Taken stretches at most GAP_S apart are joined. Bookkeeping: both runs add up to the same mono mix, so what k gains is taken out of P's other stems
where a fit on D finds it; what the fit can't place goes to the unassigned stem, so the sum stays exact.
"""
import numpy as np
import torch

from pipeline.song import SIX
from pipeline.spectral import HOP, N_FFT, SR, fit_frames, hann_sum, istft, stft_stack

TARGETS = ("guitar", "piano", "bass")        # in this order; not `other`, where the stereo run files its switches
TRIGGER_DB, ACTIVE_DB, CUT = 3.0, -30.0, 0.5
GAP_S = 4.0                                  # 1 s until 2026-10-28; 4 s by blind A/B
BLOCK = SR // HOP                            # 1 s
STEP = BLOCK // 2
POOL = 2                                     # neighbouring bins pooled either side
RIDGE = 1e-3
CELLS = 300_000                              # bins x frames per batch (GPU memory; no effect on the result)


def _blocks(X):
    """(..., F, T) -> (..., F, blocks, BLOCK), Hann-weighted."""
    nb = max(1, (X.shape[-1] - BLOCK) // STEP + 1)
    return X[..., :(nb - 1) * STEP + BLOCK].unfold(-1, BLOCK, STEP) * torch.hann_window(BLOCK, periodic=False, device=X.device)


def _pool(x):
    """Sum over +-POOL neighbouring bins along dim 0."""
    xp = torch.nn.functional.pad(x.movedim(0, -1), (POOL, POOL))
    return sum(xp[..., i:i + x.shape[0]] for i in range(2 * POOL + 1)).movedim(-1, 0)


def _found_elsewhere(Xs, Xp):
    """(6, blocks): share of D_k that follows P's other stems. Per bin and block, D is fitted as a weighted sum of P's six stems."""
    F, n, dev = Xp.shape[1], Xp.shape[-1], Xp.device
    chunk = max(8, min(128, CELLS // n))
    w2 = (torch.hann_window(BLOCK, periodic=False, device=dev) ** 2).sum()
    floor = 1e-6 * (Xp.abs() ** 2).mean() * w2 * (2 * POOL + 1)
    E = R = None
    for f0 in range(0, F, chunk):
        lo, hi = max(0, f0 - POOL), min(F, f0 + chunk + POOL)
        P, O = _blocks(Xp[:, lo:hi]), _blocks(Xs[:, lo:hi].to(dev) - Xp[:, lo:hi])    # (6, f, B, L)
        G = _pool(torch.einsum("jfbl,ifbl->fbji", P.conj(), P))
        c = _pool(torch.einsum("kfbl,jfbl->fbkj", O, P.conj()))
        diag = torch.diagonal(G, dim1=-2, dim2=-1).real.mean(-1, keepdim=True)
        G = G + (RIDGE * diag[..., None] + floor) * torch.eye(6, device=dev)
        A = torch.linalg.solve(G, c.transpose(-1, -2)).transpose(-1, -2)    # (f, B, k, j)
        a, b = f0 - lo, f0 - lo + min(chunk, F - f0)
        A, P, O = A[a:b], P[:, a:b], O[:, a:b]
        part = torch.einsum("fbkj,jfbl->kjfbl", A, P)                       # what of D_k follows P_j
        e, r = (part.abs() ** 2).sum((2, 4)), ((O - part.sum(1)).abs() ** 2).sum((1, 3))
        E, R = (e, r) if E is None else (E + e, R + r)
    E, R = E.cpu().numpy(), R.cpu().numpy()
    total = E.sum(1) + R
    return np.stack([(E[k].sum(0) - E[k, k]) / np.maximum(total[k], 1e-20) for k in range(6)])


def _levels(X, dev):
    """(6, blocks) energy below half the sample rate."""
    below = torch.fft.rfftfreq(N_FFT, 1 / SR).to(dev) < SR / 2
    return torch.stack([_blocks((x.to(dev).abs() ** 2)[None])[0][below].sum((0, 2)) for x in X]).cpu().numpy()


def _taken_blocks(Xs, Xp):
    es, ep = _levels(Xs, Xp.device), _levels(Xp, Xp.device)
    db = lambda a, b: 10 * np.log10(np.maximum(a, 1e-20) / np.maximum(b, 1e-20))
    target = np.array([k in TARGETS for k in SIX])[:, None]
    take = (db(es, ep) >= TRIGGER_DB) & (db(es, es.sum(0)) >= ACTIVE_DB) & target & (_found_elsewhere(Xs, Xp) < CUT)
    gap = int(round(GAP_S / (STEP * HOP / SR)))
    out = take.copy()
    for k in range(6):
        idx = np.where(take[k])[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= gap + 1:
                out[k, a:b] = True
    return out


def _frame_weight(take_k, T):
    """Per-frame weight 0-1 from the block decisions, crossfaded with the blocks' Hann windows."""
    w = torch.hann_window(BLOCK, periodic=False).numpy()
    num, den = np.zeros(T), np.zeros(T)
    for b, on in enumerate(take_k):
        seg = slice(b * STEP, min(T, b * STEP + BLOCK))
        num[seg] += w[:seg.stop - seg.start] * float(on)
        den[seg] += w[:seg.stop - seg.start]
    return num / np.maximum(den, 1e-9)


def _take(Xs, Xp, M, k, w):
    """Move stem k of the middles M (in place) to the stereo run's, with weight w per frame. Returns the unassigned part."""
    frames = fit_frames(SR)
    D = Xs[k].to(Xp.device) - Xp[k]
    M[k] = M[k] + w * D
    den = _pool(hann_sum(D.abs() ** 2, frames))
    floor = RIDGE * den.mean()
    placed = torch.zeros_like(D)
    for j in [j for j in range(6) if j != k]:
        c = _pool(hann_sum(D.conj() * (Xp[j] - Xs[j].to(Xp.device)), frames)) / (den + floor)
        M[j] = M[j] - w * c * D
        placed = placed + c * D
    return -w * (D - placed)


def apply(s_mid, p_mid, dev):
    """The stereo run's and P's middles {stem: mono} -> (middles with the width rule and the stereo run's vocal, unassigned middle, seconds taken).

    The vocal middle is the stereo run's for the whole song (user, 2026-10-28: P's vocal bleeds, the stereo run's basically never), with the same
    bookkeeping. It comes second: done first, its bookkeeping hides part of a lost guitar from the 3 dB trigger."""
    n = min(len(s_mid["vocals"]), len(p_mid["vocals"]))
    stack = lambda mids: stft_stack([mids[k][:n] for k in SIX], dev)
    back = lambda M, U: ({k: istft(M[i], n).astype(np.float32) for i, k in enumerate(SIX)}, istft(U, n).astype(np.float32))
    Xs, Xp = stack(s_mid).cpu(), stack(p_mid)                  # Xs waits in RAM: with it the GPU would need over 6 GB for a 5-minute song
    take = _taken_blocks(Xs, Xp)
    torch.cuda.empty_cache()
    M, U, seconds = Xp.clone(), torch.zeros_like(Xp[0]), {}
    for name in TARGETS:
        k = SIX.index(name)
        if take[k].any():
            U = U + _take(Xs, Xp, M, k, torch.as_tensor(_frame_weight(take[k], Xp.shape[-1]), dtype=torch.float32, device=dev))
            seconds[name] = sorted({int(b * STEP * HOP / SR) for b in np.where(take[k])[0]})
    mid, u_width = back(M, U)
    del Xp, M, U                                               # before the next ones are made
    Xp = stack(mid)
    M = Xp.clone()
    U = _take(Xs, Xp, M, SIX.index("vocals"), torch.ones(Xp.shape[-1], device=dev))
    mid, u_vocal = back(M, U)
    return mid, u_width + u_vocal, seconds
