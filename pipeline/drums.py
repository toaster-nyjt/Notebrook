"""Drums ("boost_c"): the stereo run's drum stem -> General MIDI drums. ADTOF finds the hits, DrumSep's kit stems say which drum and how hard.

    python -m pipeline.drums results/<folder> [...] [--out-name drums_boost_c2.mid]       # -> midi/drums_boost_c.mid

  1. Hits: one ADTOF pass per kit stem, on the whole drum stem with that stem made louder (PASSES), keeping only that drum's hits. Crash and ride both give cymbals.
     Nothing is ever dropped because another drum hits at the same time (user).
       snare   hits more than 50 ms from every hit of a plain pass must rise by more than 6 dB in the snare stem: drops bumps in a loud snare's reverb tail;
       ride    hits only the ride pass finds are always ride, and stay only if the ride stem is more than 2 dB louder than the crash stem there.
  2. Which one: hi-hat closed / open / pedal (split_hats), up to three toms by pitch (split_toms), ride or crash by the louder stem (split_ride).
  3. Velocity: learned models for hi-hat and cymbals, level against the drum's loudest hit for kick, snare and toms.
  4. Near-silence check: a hit goes when its own drum's stem is nearly silent at that moment (CUTS).
  5. Written 10 ms later than ADTOF's times, which are that much early, at the detected tempo (librosa's without one).
A stem flagged "no instrument" gets a file without hits, because the other steps can read the tempo from it.

models/drums/velocity.pkl is drum2midi's velocity model (MIT; trained on the Groove MIDI Dataset, Magenta / Google, CC BY 4.0). It is a pickle, and
unpickling runs code, so it is only loaded when its checksum matches config.yaml.

Portions are copied from drum2midi (https://github.com/miraer/drum2midi, commit ef2a36c) under the MIT License:

Copyright (c) 2026 drum2midi contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the
Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""
import argparse
import hashlib
import io
import json
import pickle
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from pipeline import flags, tempo
from pipeline.song import MODELS, Song

SR = 44100
OFFSET_S = 0.010                                              # ADTOF's times are a median 10 ms early
NOTE_S = 0.06
SAME_HIT_S = 0.05

# ADTOF's five classes, and the kit stem each is read from
KICK, SNARE, TOM, HAT, CYMBAL = 35, 38, 47, 42, 49
STEM_OF = {KICK: "kick", SNARE: "snare", TOM: "toms", HAT: "hihat", CYMBAL: "crash"}
DRUM_OF = {35: "kick", 36: "kick", 38: "snare", 43: "toms", 47: "toms", 50: "toms", 42: "hihat", 44: "hihat", 46: "hihat", 49: "cymbals", 51: "cymbals"}
NAMES = {36: "kick", 38: "snare", 43: "tom low", 47: "tom mid", 50: "tom high", 42: "hi-hat closed", 44: "hi-hat pedal", 46: "hi-hat open", 49: "crash", 51: "ride"}
RIDE = 51

# The passes. Chosen by the user's ears on the songs; ADTOF's scores depend on the input level, hence the three ways to set it:
#   orig   stem + gain_db, then everything scaled back to the drum stem's own level (typical hit, typical_hit_db)
#   loud   the whole kit raised to LOUD_DB first, the stem + gain_db on top, nothing turned down
#   fixed  the same levels on every song: kit at kit_db, the stem added at kit_db + stem_db
LOUD_DB, MAX_GAIN_DB = -1.0981063842773438, 24.0
PASSES = [
    {"stem": "kick", "class": KICK, "level": "orig", "gain_db": 6.0},
    {"stem": "snare", "class": SNARE, "level": "loud", "gain_db": 9.0, "attack_db": 6.0},
    {"stem": "toms", "class": TOM, "level": "loud", "gain_db": 0.0, "tom_floor": 0.20},
    {"stem": "hihat", "class": HAT, "level": "orig", "gain_db": 6.0},
    {"stem": "crash", "class": CYMBAL, "level": "orig", "gain_db": 3.0},
    {"stem": "ride", "class": CYMBAL, "level": "fixed", "kit_db": -22.4, "stem_db": 3.0, "margin_db": 2.0},
]
CUTS = {"kick": -20.0, "snare": -41.0, "toms": -27.0, "hihat": -45.0, "cymbals": None}      # dB below the drum stem's typical hit; None = keep all

THRESHOLDS = [0.22, 0.14, 0.32, 0.22, 0.30]                   # ADTOF's peak picking: kick, snare, tom, hi-hat, cymbal
TOM_PERCENTILE, TOM_FLOOR, TOM_CEILING = 98.5, 0.25, 0.45     # the tom threshold adapts: this percentile of the song's tom score, within these limits

USABLE_DB = -55.0                                             # a kit stem this far below the drum stem is empty: no sorting, level from the drum stem
MAX_TOMS, TOM_PITCH_RATIO = 3, 1.10
TOM_PITCHES = {2: [43, 47], 3: [43, 47, 50]}
RIDE_MARGIN = 1.2
OPEN_DB, OPEN_FLOOR_DB, OPEN_TAIL_S, NEXT_HAT_S = -9.1, -14.0, 0.15, 0.01
PEDAL_CENTROID, PEDAL_LEVEL = 0.80, 0.50

RANGE_DB = {"kick": 18.0, "snare": 36.0, "toms": 36.0, "hihat": 36.0, "crash": 48.0}        # below the loudest hit = velocity VEL_MIN
VEL_MIN, VEL_MAX = 15, 127
LEARNED = {"hihat": "hihat", "crash": "cymbals"}              # kit stem -> model in velocity.pkl
N_MEL = 16


# ---------------------------------------------------------------- hits

def mono(x):
    return x.mean(axis=0) if x.ndim > 1 else x


def peak_at(sig, t, pre=0.005, post=0.035) -> float:
    a, b = max(0, int((t - pre) * SR)), min(len(sig), int((t + post) * SR))
    return float(np.max(np.abs(sig[a:b]))) if b > a else 0.0


def typical_hit_db(x) -> float:
    """99th percentile of the 10 ms peaks: how loud the real hits are, ignoring silence and single spikes."""
    sig, n = np.abs(mono(x)), int(0.01 * SR)
    return float(20.0 * np.log10(max(np.percentile(sig[:len(sig) // n * n].reshape(-1, n).max(axis=1), 99.0), 1e-9)))


def gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


@lru_cache(1)
def _adtof():
    from adtof_pytorch import calculate_n_bins, create_frame_rnn_model, get_default_weights_path, load_pytorch_weights
    from adtof_pytorch.audio import create_adtof_processor
    model = create_frame_rnn_model(calculate_n_bins())
    model.eval()
    weights = get_default_weights_path()
    if not weights or not Path(weights).exists():
        raise SystemExit("ADTOF's weights are missing: they come with third_party/adtof-pytorch")
    return load_pytorch_weights(model, weights, strict=False).to("cuda"), create_adtof_processor()


def adtof(audio, tom_floor=TOM_FLOOR) -> dict:
    """{class: [times]} of a (channels, samples) array at 44.1 kHz."""
    import librosa
    import torch
    from adtof_pytorch import LABELS_5, PeakPicker
    model, proc = _adtof()
    y = librosa.to_mono(np.asarray(audio, dtype=np.float32))
    spec = proc.apply_filterbank(proc.compute_stft(y)).T.astype(np.float32, copy=False)[:, :, np.newaxis]
    with torch.no_grad():
        act = model(torch.from_numpy(spec).float().unsqueeze(0).to("cuda")).cpu().numpy()
    thr = list(THRESHOLDS)
    thr[2] = min(max(float(np.percentile(act[0][:, 2], TOM_PERCENTILE)), tom_floor), TOM_CEILING)
    return PeakPicker(thresholds=thr, fps=100).pick(act, labels=LABELS_5, label_offset=0)[0]


def attack_rise_db(sig, t) -> float:
    """Peak within 5 ms of the stem's own peak near t (20 ms either side), against the peak 10-60 ms before it."""
    a, b = max(0, int((t - 0.02) * SR)), min(len(sig), int((t + 0.02) * SR))
    if b <= a:
        return 0.0
    t0 = (a + int(np.argmax(np.abs(sig[a:b])))) / SR

    def peak(lo, hi):
        i, j = max(0, int(lo * SR)), min(len(sig), int(hi * SR))
        return 20.0 * np.log10(max(float(np.max(np.abs(sig[i:j]))) if j > i else 0.0, 1e-9))
    return peak(t0 - 0.005, t0 + 0.005) - peak(t0 - 0.06, t0 - 0.01)


def find_hits(drums, kit) -> tuple[dict, set]:
    """({class: [times]}, the times only the ride pass found)."""
    ref, clip = typical_hit_db(drums), lambda db: float(np.clip(db, -MAX_GAIN_DB, MAX_GAIN_DB))
    out, ride_only, plain = {c: [] for c in STEM_OF}, [], None
    far = lambda times, base: [t for t in times if not base.size or np.min(np.abs(base - t)) > SAME_HIT_S]
    for p in PASSES:
        if p["stem"] not in kit:
            continue
        stem, cls = kit[p["stem"]], p["class"]
        if p["level"] == "fixed":
            x = drums * gain(p["kit_db"] - ref) + stem * gain(p["kit_db"] + p["stem_db"] - typical_hit_db(stem))
        else:
            x = drums + (gain(p["gain_db"]) - 1.0) * stem
            x = x * gain(clip(LOUD_DB - ref if p["level"] == "loud" else ref - typical_hit_db(x)))
        found = adtof(x, p.get("tom_floor", TOM_FLOOR)).get(cls, [])
        if "attack_db" in p:
            plain = adtof(drums) if plain is None else plain
            new, sig = set(far(found, np.array(plain.get(cls, [])))), mono(stem)
            found = [t for t in found if t not in new or attack_rise_db(sig, t) > p["attack_db"]]
        if p["stem"] == "ride":
            only = far(found, np.array(out[cls]))
            if "crash" in kit:
                r, c = mono(stem), mono(kit["crash"])
                drop = {t for t in only if 20.0 * np.log10(max(peak_at(r, t), 1e-12) / max(peak_at(c, t), 1e-12)) <= p["margin_db"]}
                only, found = [t for t in only if t not in drop], [t for t in found if t not in drop]
            ride_only = [float(t) for t in only]
        out[cls] = sorted(list(out[cls]) + [float(t) for t in far(found, np.array(out[cls]))])
    return out, set(ride_only)


# ---------------------------------------------------------------- which drum

def usable(stem, drums) -> bool:
    s, m = (float(np.sqrt(np.mean(mono(x) ** 2))) for x in (stem, drums))
    return m > 1e-9 and 20.0 * np.log10(max(s, 1e-12) / m) > USABLE_DB


def split_hats(times, stem) -> list[int]:
    """Closed 42, open 46, pedal 44. Open = it rings: level from 80 ms to the next hat (at most 150 ms) against the first 50 ms, and not faint for this song.
    Pedal = a closed hit that is dull and quiet against the song's other closed hits."""
    sig = mono(stem)
    order = np.argsort(times)
    starts = np.asarray(times, float)[order]
    gaps = np.empty(len(times))
    gaps[order] = np.append(starts[1:], len(sig) / SR) - starts
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    attacks, tails = [], []
    for t, to_next in zip(times, gaps):
        end = t + min(to_next - NEXT_HAT_S, OPEN_TAIL_S)
        attacks.append(rms(sig[int(t * SR):min(int((t + min(0.05, to_next)) * SR), len(sig))]))
        tails.append(rms(sig[min(int((t + 0.08) * SR), len(sig)):min(int(end * SR), len(sig))]) if end > t + 0.08 else 0.0)
    attacks, tails = np.array(attacks), np.array(tails)
    peaks, centroids = np.array([peak_at(sig, t) for t in times]), np.array([_centroid(sig, t) for t in times])
    is_open = (tails / (attacks + 1e-9) > 10 ** (OPEN_DB / 20)) & (tails > float(np.percentile(attacks, 90)) * 10 ** (OPEN_FLOOR_DB / 20))
    out, rest = [46 if o else 42 for o in is_open], ~is_open
    if rest.sum() < 4:
        return out
    ref_c, ref_p = float(np.percentile(centroids[rest], 65)), float(np.percentile(peaks[rest], 65))
    if ref_c <= 0 or ref_p <= 0:
        return out
    return [44 if r and c < PEDAL_CENTROID * ref_c and p < PEDAL_LEVEL * ref_p else n for n, r, c, p in zip(out, rest, centroids, peaks)]


def _centroid(sig, t) -> float:
    a, b = int(t * SR), min(len(sig), int((t + 0.04) * SR))
    if b - a < 256:
        return 0.0
    spec, freqs = np.abs(np.fft.rfft(sig[a:b] * np.hanning(b - a), n=4096)), np.fft.rfftfreq(4096, 1.0 / SR)
    band = freqs >= 200.0
    total = spec[band].sum()
    return float((spec[band] * freqs[band]).sum() / total) if total > 0 else 0.0


def _tom_pitch(sig, t) -> float:
    a, b = int(t * SR), min(len(sig), int((t + 0.12) * SR))
    if b - a < 512:
        return 0.0
    spec, freqs = np.abs(np.fft.rfft(sig[a:b] * np.hanning(b - a), n=8192)), np.fft.rfftfreq(8192, 1.0 / SR)
    band = (freqs >= 55.0) & (freqs <= 400.0)
    return float(freqs[band][np.argmax(spec[band])]) if spec[band].max() > 0 else 0.0


def _kmeans(values, k) -> np.ndarray:
    """Cluster number per value, 0 = lowest."""
    centres, labels = np.percentile(values, np.linspace(10, 90, k)), np.zeros(len(values), dtype=int)
    for _ in range(40):
        labels, moved = np.argmin(np.abs(values[:, None] - centres[None, :]), axis=1), False
        for j in range(k):
            if (labels == j).any():
                c = values[labels == j].mean()
                if abs(c - centres[j]) > 1e-6:
                    centres[j], moved = c, True
        if not moved:
            break
    return np.argsort(np.argsort(centres))[labels]


def split_toms(times, stem) -> list[int]:
    """Up to three toms by pitch: the most groups with two hits or more each and at least 10% between neighbours."""
    sig = mono(stem)
    f0 = np.array([_tom_pitch(sig, t) for t in times])
    known, best = f0 > 0, 1
    for k in range(2, min(MAX_TOMS, int(known.sum())) + 1):
        lab = _kmeans(f0[known], k)
        groups = [f0[known][lab == j] for j in range(k)]
        if all(len(g) >= 2 for g in groups):
            c = sorted(g.mean() for g in groups)
            if all(c[i + 1] / max(c[i], 1e-6) > TOM_PITCH_RATIO for i in range(k - 1)):
                best = k
    if best == 1:
        return [TOM] * len(times)
    pitches, lab = TOM_PITCHES[best], iter(_kmeans(f0[known], best))
    return [pitches[next(lab)] if ok else pitches[best // 2] for ok in known]


# ---------------------------------------------------------------- velocity

def velocity_by_level(times, stem, range_db) -> list[int]:
    sig = mono(stem)
    peaks = np.array([peak_at(sig, t) for t in times])
    if peaks.max() <= 1e-6:
        return [100] * len(times)
    norm = np.clip((20.0 * np.log10(np.maximum(peaks, 1e-9) / peaks.max()) + range_db) / range_db, 0.0, 1.0)
    return [int(np.clip(round(VEL_MIN + (VEL_MAX - VEL_MIN) * v), 1, 127)) for v in norm]


@lru_cache(1)
def _velocity_models() -> dict:
    from pipeline.config import load_config
    path = MODELS / "drums" / "velocity.pkl"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != load_config()["files"]["models/drums/velocity.pkl"]["sha256"]:
        raise SystemExit(f"{path}: checksum differs from config.yaml; not unpickled")
    return pickle.load(io.BytesIO(data))["models"]


@lru_cache(1)
def _mel():
    import librosa
    return librosa.filters.mel(sr=SR, n_fft=2048, n_mels=N_MEL, fmin=40, fmax=16000)


def velocity_learned(times, stem, drums, model) -> list[int]:
    """drum2midi's features; they must stay exactly what the model was trained on."""
    sig, mix = mono(stem), mono(drums)
    loudest, mix_max = max(peak_at(sig, t) for t in times), float(np.max(np.abs(mix)))
    loudest = loudest if loudest > 0 else 1e-9
    rel = lambda x, ref: 20.0 * np.log10(max(x, 1e-9) / max(ref, 1e-9))
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    freqs, rows, n = np.fft.rfftfreq(2048, 1.0 / SR), [], len(sig)
    for t in times:
        peak = peak_at(sig, t)
        att = rms(sig[int(t * SR):min(int((t + 0.05) * SR), n)])
        tail = rms(sig[min(int((t + 0.08) * SR), n):min(int((t + 0.25) * SR), n)])
        seg = sig[int(t * SR):min(n, int((t + 0.06) * SR))]
        seg = np.pad(seg, (0, 2048 - seg.size)) if seg.size < 2048 else seg
        spec = np.abs(np.fft.rfft(seg[:2048] * np.hanning(2048)))
        band = freqs >= 200
        total = spec[band].sum()
        centroid = float((spec[band] * freqs[band]).sum() / total) if total > 0 else 0.0
        rows.append(np.array([peak, att, tail, tail / (att + 1e-9), centroid, peak / (att + 1e-9), rel(peak, loudest), rel(att, loudest),
                              rel(peak_at(mix, t), mix_max)] + list(np.log10(_mel() @ spec + 1e-8)), dtype=np.float32))
    return [int(np.clip(round(float(v)), 1, 127)) for v in model.predict(np.vstack(rows))]


# ---------------------------------------------------------------- the whole step

def transcribe(drums, kit) -> list[tuple]:
    """[(time, GM note, velocity)] of the drum stem and its kit stems, all (2, samples)."""
    hits, ride_only = find_hits(drums, kit)
    events = []
    for cls, times in hits.items():
        if not times:
            continue
        name = STEM_OF[cls]
        stem = kit.get(name)
        if stem is None or not usable(stem, drums):
            events += zip(times, [cls] * len(times), velocity_by_level(times, drums, RANGE_DB[name]))
            continue
        vel = velocity_learned(times, stem, drums, _velocity_models()[LEARNED[name]]) if name in LEARNED else velocity_by_level(times, stem, RANGE_DB[name])
        events += zip(times, split_hats(times, stem) if cls == HAT else split_toms(times, stem) if cls == TOM else [cls] * len(times), vel)
    if "ride" in kit and "crash" in kit:
        c, r = mono(kit["crash"]), mono(kit["ride"])
        events = [(t, RIDE, v) if p == CYMBAL and (t in ride_only or peak_at(r, t) > peak_at(c, t) * RIDE_MARGIN) else (t, p, v) for t, p, v in events]
    # near-silence check; cymbals would use the louder of the crash and ride stems, but have no cut
    ref, sigs, kept = typical_hit_db(drums), {k: mono(s) for k, s in kit.items()}, []
    for t, p, v in events:
        drum = DRUM_OF[p]
        if CUTS[drum] is None or drum not in sigs or 20 * np.log10(max(peak_at(sigs[drum], t), 1e-9)) - ref > CUTS[drum]:
            kept.append((t, 36 if p == KICK else p, v))
    return sorted(kept)


def write_midi(events, path: Path, bpm: float, duration: float):
    import mido
    import pretty_midi
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm, resolution=960)
    track = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    track.notes = [pretty_midi.Note(velocity=int(v), pitch=int(p), start=float(t + OFFSET_S), end=float(t + OFFSET_S + NOTE_S)) for t, p, v in events]
    midi.instruments.append(track)
    path.unlink(missing_ok=True)
    midi.write(str(path))
    mf = mido.MidiFile(str(path))                              # every track as long as the recording, so the clip lines up in a DAW
    target = int(round(duration * bpm / 60.0 * mf.ticks_per_beat))
    for tr in mf.tracks:
        total = sum(m.time for m in tr)
        if total < target:
            next(m for m in reversed(tr) if m.type == "end_of_track").time += target - total
    mf.save(str(path))


def main():
    import librosa
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--out-name", default="drums_boost_c.mid", help="file name in midi/, e.g. when a DAW holds the usual one open; must start with drums_boost_c")
    args = ap.parse_args()
    if not args.out_name.startswith("drums_boost_c"):
        ap.error("--out-name must start with drums_boost_c: the tempo is looked up in those files")
    load = lambda p: np.atleast_2d(librosa.load(str(p), sr=SR, mono=False)[0])
    for song in (Song(s) for s in args.songs):
        flag, us, out = flags.of(song, "drums"), tempo.detected_us(song), song.midi / args.out_name
        song.midi.mkdir(exist_ok=True)
        audio = load(song.mix if flag["no_instrument"] else song.stem("drums"))
        events = [] if flag["no_instrument"] else transcribe(audio, {k: load(p)[:, :audio.shape[1]] for k, p in song.kit().items()})
        bpm = 60e6 / us if us else tempo.librosa_bpm(audio)
        write_midi(events, out, bpm, audio.shape[1] / SR)
        counts = {NAMES[p]: n for p, n in sorted(Counter(p for _, p, _ in events).items())}
        (song.midi / "drums_log.json").write_text(json.dumps({"file": out.name, "stem_flag": flag, "bpm": bpm, "notes": len(events), "per_drum": counts}, indent=1))
        print(f"{song.name}: drums {flag['status']}; {len(events)} hits at {bpm:.2f} BPM: " + (", ".join(f"{k} {n}" for k, n in counts.items()) or "none"), flush=True)
        if (song.midi / "tempo_correction.json").exists():
            copy = tempo.write_drums(song)                     # the user's tempo stays: the copy at it is made again
            print(f"  corrected tempo kept: {copy.name if copy else out.name}")


if __name__ == "__main__":
    main()
