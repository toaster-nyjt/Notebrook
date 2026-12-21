"""The spare vocal part, an option (user, 2026-12-20): never run by itself, because it takes a while. After the vocals:

    python -m pipeline.vocals.game results/<folder> [...] [--stems aux] [--out NAME]          # or run.py ... --spare

  a spare backing   midi/vocals/vocals_backing_aux_game_medium.mid: a last resort when a lot of the backing is missing. Silence gate and duplicates only: on purpose not
                    limited to where singing is heard, so ad-libs get notes too;
  a spare lead      on "likely bad split" songs instead, where both parts are the whole vocal stem: vocals_lead_aux_game_medium.mid, for when MuScriptor's lead is wrong
                    (it writes chords there). No notes in rap.

GAME medium writes one note at a time, on the CPU. The input is retuned like everything else, folded to mono, cut into pieces at silences (40 dB below its loud level, 0.2 s or more; pieces of 1-30 s), then per piece: encoder -> segmenter (8 steps) -> pitch
per segment. Sung notes of 60 ms or more are kept, at the nearest semitone, velocity 100 -> midi/vocals_raw/vocals_game_medium_lead.mid or ..._backing.mid.
"""
import argparse
import json
import sys

import numpy as np
import soundfile as sf

from pipeline import flags, notes, silence_gate, tempo, timing_check, tuning
from pipeline import song as songs
from pipeline.song import MODELS
from pipeline.vocals import rap
from pipeline.vocals.clean import without_rap
from pipeline.vocals.split import plan
from pipeline.vocals.transcribe import PROGRAM

SR = 44100
HOP_S, WIN_HOPS = 0.02, 4
SILENT_DB, MIN_GAP, KEEP_SILENCE, MIN_PIECE, MAX_PIECE = -40.0, 0.2, 0.1, 1.0, 30.0
STEPS, SEG_THRESHOLD, RADIUS, EST_THRESHOLD, ENGLISH = 8, 0.2, 2, 0.2, 1
MIN_NOTE_S, VELOCITY = 0.06, 100


def pieces(y, sr) -> list:
    """[(first sample, last sample)]."""
    hop = int(HOP_S * sr)
    win = WIN_HOPS * hop
    n = max(1, (len(y) - win) // hop + 1)
    db = 10 * np.log10(np.mean(np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:n].astype(np.float64) ** 2, axis=1) + 1e-12)
    loud = db > float(np.percentile(db, 95)) + SILENT_DB
    found, start, quiet = [], None, 0
    for i, on in enumerate(loud):
        if on:
            start, quiet = i if start is None else start, 0
        elif start is not None:
            quiet += 1
            if quiet * hop >= MIN_GAP * sr:
                found.append((start, i - quiet + 1))
                start, quiet = None, 0
    if start is not None:
        found.append((start, len(loud)))
    keep, merged = int(KEEP_SILENCE * sr / hop), []
    for a, b in ((max(0, a - keep) * hop, min(len(y), (b + keep) * hop + win)) for a, b in found):
        if merged and (b - a < MIN_PIECE * sr or merged[-1][1] - merged[-1][0] < MIN_PIECE * sr) and a - merged[-1][1] < MIN_GAP * sr * 5:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    rms = 10 ** (db / 20)

    def short(a, b):                                           # too long: cut at the quietest point of the middle half
        if b - a <= MAX_PIECE * sr:
            return [(a, b)]
        lo, hi = (a + int(0.25 * (b - a))) // hop, (a + int(0.75 * (b - a))) // hop
        c = (lo + int(np.argmin(rms[lo:hi]))) * hop
        return short(a, c) + short(c, b)
    return [p for a, b in merged for p in short(a, b)]


class Game:
    def __init__(self):
        import onnxruntime as ort
        ort.set_seed(0)                                        # the segmenter draws random numbers: a fresh start per song
        self.s = {m: ort.InferenceSession(str(MODELS / "game" / "GAME-1.0.3-medium-onnx" / f"{m}.onnx"), providers=["CPUExecutionProvider"])
                  for m in ("encoder", "dur2bd", "segmenter", "bd2dur", "estimator")}

    def __call__(self, w) -> list:
        """[(start s, end s, pitch with fraction, sung?)] within the piece."""
        dur = np.array([len(w) / SR], np.float32)
        x_seg, x_est, mask = self.s["encoder"].run(None, {"waveform": w[None].astype(np.float32), "duration": dur})
        known = bounds = self.s["dur2bd"].run(None, {"durations": dur[None], "maskT": mask})[0]
        for t in np.linspace(0, 1, STEPS, endpoint=False):
            bounds = self.s["segmenter"].run(None, {
                "x_seg": x_seg, "language": np.array([ENGLISH], np.int64), "known_boundaries": known, "prev_boundaries": bounds, "t": np.array([t], np.float32),
                "maskT": mask, "threshold": np.array(SEG_THRESHOLD, np.float32), "radius": np.array(RADIUS, np.int64)})[0]
        durs, mask_n = self.s["bd2dur"].run(None, {"boundaries": bounds, "maskT": mask})
        sung, pitch = self.s["estimator"].run(None, {"x_est": x_est, "boundaries": bounds, "maskT": mask, "maskN": mask_n,
                                                     "threshold": np.array(EST_THRESHOLD, np.float32)})
        out, t0 = [], 0.0
        for d, ok, on, p in zip(durs[0], mask_n[0], sung[0], pitch[0]):
            if ok:
                out.append((t0, t0 + float(d), float(p), bool(on)))
                t0 += float(d)
        return out


def spare(song):
    """The part GAME listens to: "lead" (bad split), "backing", or None."""
    if flags.of(song, "vocals")["no_instrument"]:
        return None
    p = plan(song)
    return "lead" if p["bad_split"] else "backing" if "backing" in p["parts"] else None


def run(song):
    import librosa
    part = spare(song)
    if part is None:
        print(f"{song.name}: no backing vocals: no spare", flush=True)
        return
    game, t, wav = Game(), tuning.measure(song), plan(song)["parts"][part]["wav"]
    y, sr = sf.read(wav, dtype="float32", always_2d=True)
    assert sr == t.sr == SR
    y = y.mean(axis=1)
    y = librosa.resample(y, orig_sr=t.declared_sr, target_sr=SR, res_type="soxr_hq") if t.declared_sr != SR else y
    segments = [(round((a / SR + s) * t.K, 4), round((a / SR + e) * t.K, 4), round(p, 3), on) for a, b in pieces(y, SR) for s, e, p, on in game(y[a:b])]
    ns = [(s, e, int(round(p)), VELOCITY, PROGRAM, False) for s, e, p, on in segments if on and e - s >= MIN_NOTE_S]
    out = song.out_dir / "vocals_raw"
    out.mkdir(parents=True, exist_ok=True)
    notes.write(ns, out / f"vocals_game_medium_{part}.mid", tempo.tempo_us(song), {(PROGRAM, False): f"{part} vocals (GAME medium)"})
    lag = timing_check.lag(wav, [n[0] for n in ns])
    (out / f"vocals_game_medium_{part}_raw.json").write_text(json.dumps({**t.log(), "timing": lag, "segments": segments}))      # start, end, pitch, sung?
    print(f"{song.name}: GAME on the {part}: {len(ns)} notes; timing {timing_check.text(lag)}", flush=True)
    finish(song, part, wav)


def finish(song, part, wav):
    """The raw notes -> midi/vocals/."""
    raw = notes.read(song.out_dir / "vocals_raw" / f"vocals_game_medium_{part}.mid")[0]
    if part == "lead":
        ns = without_rap(raw, rap.load(song)["blocked_s"])
    else:
        regions = silence_gate.silent_regions(wav)[0] + [(sf.info(str(wav)).duration - 0.05, 1e9)]
        ns = notes.merge(silence_gate.gate(raw, regions)[0], notes.DUPLICATE_S)[0]
    out = song.out_dir / "vocals"
    out.mkdir(parents=True, exist_ok=True)
    notes.write(ns, out / f"vocals_{part}_aux_game_medium.mid", tempo.tempo_us(song), {(PROGRAM, False): f"{part} aux vocals (GAME medium)"})
    print(f"{song.name}: spare {part}: {len(ns)} notes", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for one in songs.from_args(songs.add_args(argparse.ArgumentParser()).parse_args()):
        run(one)
