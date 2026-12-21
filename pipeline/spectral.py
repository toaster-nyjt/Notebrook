"""STFT helpers and the sliding least-squares fit shared by the rebuild, the width rule and stem aux."""
import numpy as np
import torch

SR = 44100                                                     # the separation models' rate, so every stem's
N_FFT, HOP = 2048, 512
EPS = 1e-12
FIT_WINDOW_S = 0.5                                             # Hann window of every sliding fit
FIT_BINS = 128                                                 # frequency bins per batch (memory)


def stft(x, dev):
    x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
    return torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT, device=dev), return_complex=True)


def stft_stack(signals, dev):
    """(signals, F, T). Each goes straight into its place: 1.3 GB for six stems of a 5-minute song, and torch.stack would need that twice."""
    out = None
    for i, x in enumerate(signals):
        X = stft(x, dev)
        out = torch.empty((len(signals), *X.shape), dtype=X.dtype, device=dev) if out is None else out
        out[i] = X
    return out


def istft(X, n):
    return torch.istft(X, N_FFT, HOP, window=torch.hann_window(N_FFT, device=X.device), length=n).cpu().numpy()


def mean_power(X) -> float:
    return float(X.abs().square_().mean())                     # in place: X can be 1.3 GB


def fit_frames(sr):
    return max(1, int(round(FIT_WINDOW_S * sr / HOP)))


def hann_sum(x, w):
    """Hann-weighted sliding sum over time (dim 1) of x (f, T, ...), ~w frames long, same total weight as a flat window."""
    f, T = x.shape[:2]
    rest = x.shape[2:]
    y = x.reshape(f, T, -1).permute(0, 2, 1).reshape(-1, 1, T)
    L = w | 1
    k = torch.hann_window(L + 2, periodic=False, device=x.device)[1:-1]
    k = (k * (L / k.sum())).view(1, 1, L)
    conv = lambda z: torch.nn.functional.conv1d(z, k, padding=L // 2)
    out = torch.complex(conv(y.real.contiguous()), conv(y.imag.contiguous())) if y.is_complex() else conv(y)
    return out.reshape(f, -1, T).permute(0, 2, 1).reshape(f, T, *rest)


def fit_hann(regs, S, w, floor_power, ridge=0.05):
    """S (F, T) as a sum of the regressors (K, F, T), one complex weight per bin and moment, fitted over a Hann window of w frames.
    Returns each regressor's part (K, F, T). floor_power: mean bin power of all of P's stems; without it a near-silent regressor gets huge weights."""
    K, F, T = regs.shape
    E = torch.zeros_like(regs)
    floor = 1e-6 * floor_power * w
    I = torch.eye(K, device=regs.device, dtype=regs.dtype)
    for a in range(0, F, FIT_BINS):
        p = regs[:, a:a + FIT_BINS].permute(1, 2, 0)                       # (f, T, K)
        G = hann_sum(p.conj()[..., :, None] * p[..., None, :], w)
        C = hann_sum(p.conj() * S[a:a + FIT_BINS][..., None], w)
        lam = ridge * G.diagonal(dim1=-2, dim2=-1).real.mean(-1) + floor
        A = torch.linalg.solve(G + lam[..., None, None] * I, C[..., None])[..., 0]
        E[:, a:a + FIT_BINS] = (A * p).permute(2, 0, 1)
    return E


def pooled_share(num, den, sr):
    """num / den, both energies (F, T) first summed per third-octave band x 1 s block."""
    F, T = num.shape
    dev = num.device
    f = torch.fft.rfftfreq(N_FFT, 1 / sr).to(dev)
    edges = torch.tensor([40 * 2 ** (i / 3) for i in range(29)], device=dev, dtype=f.dtype)
    band = torch.bucketize(f, edges)
    nb = len(edges) + 1
    block = torch.arange(T, device=dev) // int(round(1.0 * sr / HOP))
    nt = int(block.max()) + 1
    idx = (band[:, None] * nt + block[None, :]).reshape(-1)
    pn = torch.zeros(nb * nt, device=dev).index_add_(0, idx, num.reshape(-1))
    pd = torch.zeros(nb * nt, device=dev).index_add_(0, idx, den.reshape(-1))
    return (pn / pd.clamp_min(EPS))[idx].view(F, T)
