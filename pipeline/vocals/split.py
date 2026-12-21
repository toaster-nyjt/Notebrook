"""Vocal step 1: the vocal stem -> lead and backing, and which audio each part is transcribed from.

Two "karaoke" models (aufr33 and Gabox v2) each predict the lead. Per frequency and moment the larger one counts: mask = min(1, max(lead A, lead B) / vocals) on the vocal
stem (Hann 2048, hop 512, per channel); backing = vocals - lead, so the two add up exactly.

Flags, in this order:
  vocal stem "no instrument"       nothing is transcribed;
  vocal stem "likely extraneous"   transcribed; the flag carries over to both parts, which get no further flags of this kind;
  backing "no instrument"          no backing MIDI; "likely extraneous" is noted;
  "likely bad split"               the backing is louder than the lead minus 3 dB (wide, doubled leads): both parts are then transcribed from the whole vocal stem.
"""
import json

import numpy as np
import soundfile as sf

from pipeline import flags

MODELS = ("aufr33", "gabox2")
N_FFT, HOP, EPS = 2048, 512, 1e-10
BAD_SPLIT_DB = -3.0


def split(songs):
    import librosa
    import torch
    from pipeline.separator import Separator, read
    stft = lambda x: librosa.stft(x, n_fft=N_FFT, hop_length=HOP, window="hann", center=True)
    largest = {}
    for name in MODELS:
        model = Separator(name)
        for song in songs:
            v, _ = read(song.stem("vocals"))
            lead = np.asarray(model(v)["Vocals"], dtype=np.float32)[:, :v.shape[1]]
            m = [np.abs(stft(lead[c])) for c in range(2)]
            largest[song] = m if song not in largest else [np.maximum(a, b) for a, b in zip(largest[song], m)]
        del model
        torch.cuda.empty_cache()
    for song in songs:
        v, sr = read(song.stem("vocals"))
        lead = np.zeros_like(v)
        for c, m in enumerate(largest.pop(song)):
            x = stft(v[c])
            lead[c] = librosa.istft(np.minimum(1.0, m / (np.abs(x) + EPS)) * x, hop_length=HOP, window="hann", center=True, length=v.shape[1]).astype(np.float32)
        backing = v - lead
        song.split_dir.mkdir(parents=True, exist_ok=True)
        sf.write(song.split_dir / "lead.wav", lead.T, sr, subtype="FLOAT")
        sf.write(song.split_dir / "backing.wav", backing.T, sr, subtype="FLOAT")
        level = lambda x: 10 * np.log10(max(float(np.mean(x ** 2)), 1e-20))
        db = round(level(backing) - level(lead), 1)
        (song.split_dir / "split.json").write_text(json.dumps({"backing_minus_lead_db": db}))
        print(f"{song.name}: backing {db:+.1f} dB against the lead" + ("  likely bad split" if db > BAD_SPLIT_DB else ""), flush=True)


def plan(song) -> dict:
    """{"vocal_flag", "backing_flag", "bad_split", "bad_split_db", "parts": {"lead" | "backing": {"wav", "flags"}}}; a part that gets no MIDI is missing."""
    vocals, folder = song.stem("vocals"), song.made_split()
    flag, db = flags.flag(song.mix, vocals), json.loads((folder / "split.json").read_text())["backing_minus_lead_db"]
    bad = db > BAD_SPLIT_DB
    out = {"vocal_flag": flag, "backing_flag": None, "bad_split": bad, "bad_split_db": db, "parts": {}}
    if flag["no_instrument"]:
        return out
    common = (["likely_extraneous (vocal stem)"] if flag["likely_extraneous"] else []) + (["likely_bad_split"] if bad else [])
    out["parts"]["lead"] = {"wav": vocals if bad else folder / "lead.wav", "flags": list(common)}
    if not flag["likely_extraneous"]:
        b = out["backing_flag"] = flags.flag(song.mix, folder / "backing.wav")
        if b["no_instrument"] and not bad:
            return out
        if b["likely_extraneous"] and not b["no_instrument"]:
            common.append("likely_extraneous (backing)")
    out["parts"]["backing"] = {"wav": vocals if bad else folder / "backing.wav", "flags": common}
    return out
