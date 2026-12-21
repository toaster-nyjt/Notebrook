"""The rap / singing detector: PretrainedSED (BEATs_strong_1), the chance of Rapping, Singing and Speech at every moment of a file.

10 s windows every second, averaged, in 0.1 s steps. It needs voice and music together to hear rap: on vocals alone it calls rap "speech".
"""
import sys

import numpy as np

from pipeline.song import MODELS, THIRD_PARTY

STEP, WINDOW = 0.1, 10
SR = 16000
CLASSES = (("Rapping",), ("Singing", "Male singing", "Female singing"), ("Speech", "Male speech, man speaking", "Female speech, woman speaking"))


def load():
    """A function: batch of 10 s windows on the GPU -> (windows, frames, all classes), and the column numbers of CLASSES."""
    import torch
    sys.path.insert(0, str(THIRD_PARTY / "PretrainedSED"))
    import config                                              # PretrainedSED's own
    config.RESOURCES_FOLDER = str(MODELS / "rap")
    from data_util import audioset_classes
    from models import prediction_wrapper as pw
    from models.beats.BEATs_wrapper import BEATsWrapper
    pw.RESOURCES_FOLDER = str(MODELS / "rap")
    net = pw.PredictionsWrapper(BEATsWrapper(), checkpoint="BEATs_strong_1").to("cuda").eval()
    labels = list(audioset_classes.as_strong_train_classes)
    return lambda x: torch.sigmoid(net(net.mel_forward(x))[0]).transpose(1, 2), [[i for i, l in enumerate(labels) if l in c] for c in CLASSES]


def listen(wav, detector) -> tuple[np.ndarray, np.ndarray]:
    """(times, chances (moments, 3)); times before 0 and after the end belong to the padding."""
    import librosa
    import soundfile as sf
    import torch
    net, columns = detector
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    y = librosa.resample(y.mean(1), orig_sr=sr, target_sr=SR)
    dur = len(y) / SR
    y = np.pad(y, (WINDOW * SR // 2, WINDOW * SR))
    starts, per = np.arange(0, int(dur) + 1), np.arange(round(WINDOW / STEP))
    n = int((dur + 2 * WINDOW) / STEP)
    total, count = np.zeros((n, 3)), np.zeros(n)
    with torch.no_grad():
        for i in range(0, len(starts), 8):
            q = net(torch.from_numpy(np.stack([y[m * SR:(m + WINDOW) * SR] for m in starts[i:i + 8]])).to("cuda")).float().cpu().numpy()
            q = np.stack([q[..., k].max(-1) for k in columns], -1)
            q = q[:, np.minimum((per + .5) / len(per) * q.shape[1], q.shape[1] - 1).astype(int)]
            for m, w in zip(starts[i:i + 8], q):
                a = round(m / STEP)
                total[a:a + len(per)] += w
                count[a:a + len(per)] += 1
    k = count > 0
    return (np.arange(n)[k] + .5) * STEP - WINDOW / 2, total[k] / count[k, None]


# ---------------------------------------------------------------- spans, shared by the rap and the backing rules

def true_runs(on) -> list:
    """[(first, after last)] index pairs."""
    d = np.diff(np.r_[0, on.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def join(spans, gap: float) -> list:
    out = []
    for a, b in sorted(spans):
        if out and a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out
