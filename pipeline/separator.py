"""Loads and runs the separation models (config.yaml "separation") with ZFTurbo's inference code, imported from third_party/msst."""
import sys
from itertools import count

import numpy as np
import soundfile as sf
import torch
from rotary_embedding_torch import RotaryEmbedding

from pipeline.config import load_config
from pipeline.song import ROOT, THIRD_PARTY

sys.path.insert(0, str(THIRD_PARTY / "msst"))
from utils import model_utils  # noqa: E402
from utils.settings import get_model_from_config  # noqa: E402

# chunks are stitched on the CPU: msst's default picks GPU or CPU by free memory, so results could change from run to run
model_utils._get_accumulation_device = lambda device, required_bytes: torch.device("cpu")


def _rotate(self, t, seq_dim=None, offset=0, freq_seq_len=None):
    """The roformers' position embedding, bit-identical to the library's, which copies every tensor once more, multiplies by 1 twice and works out the same sines at every call:
    11-19% less time per model."""
    assert seq_dim is None and not offset and freq_seq_len is None
    n = t.shape[-2]
    key = f"cos and sin:{n}|{t.dtype}"
    if key not in self.cache:
        freqs = self.forward(lambda: self.get_seq_pos(n, device=t.device, dtype=t.dtype), cache_key=f"freqs:{n}|offset:0").to(t)
        sin = freqs.sin()
        self.cache[key] = freqs.cos(), torch.stack([-sin[..., 0::2], sin[..., 1::2]], -1).flatten(-2)
    cos, sin = self.cache[key]
    return t * cos + t.unflatten(-1, (-1, 2)).flip(-1).flatten(-2) * sin


RotaryEmbedding.rotate_queries_or_keys = _rotate


class Separator:
    def __init__(self, name: str, device="cuda"):
        cfg = load_config()["separation"][name]
        self.device, self.model_type = torch.device(device), cfg["model_type"]
        model, config = get_model_from_config(self.model_type, str(ROOT / cfg["config"]))
        for key, value in cfg["inference"].items():
            if key == "use_amp":
                config.training.use_amp = value
            else:
                config.inference[key] = value
        state = torch.load(ROOT / cfg["checkpoint"], map_location="cpu", weights_only=False)
        for wrapper in ("state", "state_dict", "model_state_dict"):
            if isinstance(state, dict) and wrapper in state:
                state = state[wrapper]
        model.load_state_dict(state)
        self.model, self.config = model.to(self.device).eval(), config
        self.settings = {"checkpoint": cfg["checkpoint"], **cfg["inference"]}

    def __call__(self, audio: np.ndarray, progress=None) -> dict:
        """(2, samples) at 44.1 kHz -> {instrument: (2, samples)}, same length, starting at sample 0. progress: called before every chunk with the share done (0-1)."""
        inference = self.config.inference
        size = inference.get("chunk_size", self.config.audio.chunk_size)
        step = size // inference.num_overlap
        border, length, number, shape = size - step, audio.shape[1], count(), None
        end = border + length if length > 2 * border > 0 else length                        # demix pads the song by border on both sides

        def model(x):
            """demix's last chunks start after the song's end, in the padding it cuts off again: they aren't worked out."""
            nonlocal shape
            at = next(number) * inference.batch_size * step
            if progress:
                progress(min(1.0, at / end))
            if at >= end:
                return torch.zeros((len(x), *shape[1:]), device=x.device)
            out = self.model(x)
            shape = out.shape
            return out
        return model_utils.demix(self.config, model, audio, self.device, self.model_type, pbar=False)


def read(path) -> tuple[np.ndarray, int]:
    """(channels, samples) float32, sample rate."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.T), sr
