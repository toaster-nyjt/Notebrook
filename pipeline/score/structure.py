"""What SheetSage2-Refined hears in a song: every beat, every bar with its time signature, and the keys; and the chords, from Tsumugi-Chords. No rules here; they are in song_map.py and harmony.py.

The beats come from the mix as it is. The keys come from the mix retuned like the stems (tuning.py): a song almost a quarter tone off would otherwise be given a key a
semitone away from its MIDI. Only the model's small heads run, not its decoder. Its matrix weights are kept in bf16, which its own autocast turns them into anyway: 1.4 GB
instead of 2.7, the same beats and bars.
"""
import json
import sys
from functools import lru_cache

import numpy as np

from pipeline.song import MODELS, THIRD_PARTY

MODEL = MODELS / "sheetsage2-refined"
SR = 24000


@lru_cache(1)
def _model():
    import torch
    sys.path.insert(0, str(THIRD_PARTY / "SheetSage2-Refined"))
    from sheetsage2_refined import keys
    from sheetsage2_refined.sections import HeadSections
    cuda, cfg = torch.device("cuda"), json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    encoder = keys.load_encoder(MODEL / cfg["base_weights"], "cpu")                          # on the CPU first: the file also holds a decoder
    for m in encoder.layers.modules():                                                       # not encoder.stages: their type sets that of everything after them
        if isinstance(m, (torch.nn.Linear, torch.nn.Conv1d)):
            m.to(torch.bfloat16)
    head = lambda name: keys.load_head(MODEL / name, cuda)
    beats = keys.HeadBeats(encoder.to(cuda), head(cfg["beat_tracker"]["head"]), cuda)
    model, how = keys.load_keys(MODEL / cfg["key_tracker"]["head"], cuda), cfg["key_tracker"]["decoding"]
    if how.get("local_weight") is not None:
        model.config["local_weight"] = how["local_weight"]
    modes = keys.mode_bias(how.get("mode_tau", 0.0), cfg.get("mode_counts"))
    bias = None if modes is None else np.array([modes[keys.MODES.index(m)] for _, m in keys.KEYS])
    return beats, keys.HeadKeys(HeadSections(beats, head(cfg["melody_tracker"]["head"]), None, None, cuda), head(cfg["rescoring"]["quality"]["head"]), model, cuda,
                                how.get("boundary_weight", 1.0), bias, int(how.get("min_bars") or 1))


@lru_cache(1)
def _chord_model():
    import torch
    sys.path[:0] = [str(THIRD_PARTY / "SheetSage2-Refined"), str(THIRD_PARTY / "Tsumugi-Chords")]
    from tsumugi_chords.tracker import HeadChords
    with torch.no_grad():
        return HeadChords.load(MODELS / "tsumugi-chords")


def chords(mix, tuning, beats, bars, keys) -> list:
    """[{"start", "end", "root": pitch class or None, "quality", "bass"}]; all times are the recording's. The mix is retuned, as for the keys."""
    import soundfile as sf
    import soxr
    import torch
    tracker = _chord_model()
    from tsumugi_chords.axis import RATE
    from tsumugi_chords.note_chords import song_logits
    K = tuning.K
    info = {"beats": [b / K for b in beats], "downbeats": [b / K for b in bars], "keys": [{"start": k["start"] / K, "end": k["end"] / K, "key": k["key"]} for k in keys]}
    x = sf.read(mix, dtype="float32", always_2d=True)[0]
    wave = torch.from_numpy(soxr.resample(x if x.shape[1] > 1 else np.repeat(x, 2, 1), tuning.declared_sr, RATE).astype(np.float32).T.copy())
    with torch.no_grad():
        o = song_logits(tracker.model, wave, info)
    soft = lambda k: torch.softmax(o[k], -1).cpu().numpy()
    found = tracker.decoder(soft("detail"), soft("bass"), torch.sigmoid(o["chord_boundary"]).cpu().numpy(), info["beats"], info["downbeats"], info["keys"])
    return [{"start": c.start * K, "end": c.end * K, "root": c.root, "quality": c.quality, "bass": c.bass} for c in found]


def listen(mix, tuning) -> dict:
    """{"beats": [s], "bars": [{"start", "beats", "unit"}], "keys": [{"start", "end", "key"}], "duration"}; all times are the recording's."""
    import soundfile as sf
    import soxr
    import torch
    import torchaudio
    x, sr = sf.read(mix, dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    beats, keys = _model()
    found = beats.track_probabilities(beats.probabilities(torchaudio.functional.resample(torch.from_numpy(mono), sr, SR)))           # the model's own resampling
    retuned = torch.from_numpy(soxr.resample(mono, tuning.declared_sr, SR).astype(np.float32))                                       # an odd rate: torchaudio's filter would be huge
    heard = keys.keys(keys.heads.frames(retuned, keys.chord))["keys"]
    return {"duration": len(mono) / sr, "beats": found["beats"], "bars": [{k: b[k] for k in ("start", "beats", "unit")} for b in found["bars"]],
            "keys": [{"start": k["start"] * tuning.K, "end": k["end"] * tuning.K, "key": k["key"]} for k in heard]}
