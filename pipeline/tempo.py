"""The song's tempo: detect it, correct it, and the one place every step reads it from.

    python -m pipeline.tempo results/<folder> [...]           # detect, before the drums -> midi/tempo.json
    python -m pipeline.tempo results/<folder> --bpm 94        # correct it, after the drums and before the other instruments
    python -m pipeline.tempo results/<folder> --show

Read from the first of: midi/tempo_correction.json (--bpm); midi/tempo.json (detected); the newest midi/drums_boost_c*.mid. Below 60 BPM is doubled, except a
correction, which is used exactly.
All MIDI of a song shares one tempo, because a DAW ignores the tempo in a file. Notes are placed in seconds, so a wrong tempo moves only the DAW's bar lines, but the
rules measured in sixteenths or bars (bursts, strum rule, vocal clean-up) depend on it.

Detection (one steady tempo is assumed):
  1. Beat This! on the mix: the rough tempo, from the middle distance between beats (steps of 20 ms, so a few % off);
  2. on the drum stem (the mix if there are no drums): of all tempos within 4%, 0.01 BPM apart, the one whose even pulse (1, 2 and 4 per beat) the attacks fit best;
  3. half, the same or double: whichever is nearest to librosa's answer.
CHECK BY EAR (check_by_ear in the file) when the song has no drums or its two halves, each fitted around its own rough tempo, differ by more than 0.3%: a flag
only, nothing stops. A song that already has a drum MIDI is only reported. A correction also writes the drum MIDI at the new tempo, drums_boost_c_<bpm>bpm.mid, every hit at the same moment.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from pipeline import flags, notes
from pipeline.song import Song

MIN_BPM = 60.0
RANGE, STEP, AGREE = 0.04, 0.01, 0.003


# ---------------------------------------------------------------- reading

def at_least_min(bpm: float) -> float:
    while 0 < bpm < MIN_BPM:
        bpm *= 2
    return bpm


def drum_midi(song: Song) -> Path:
    """The drum step's newest file (not a copy at a corrected tempo)."""
    files = [p for p in song.midi.glob("drums_boost_c*.mid") if not p.stem.endswith("bpm")]
    if not files:
        raise SystemExit(f"{song.name}: no drum MIDI and no midi/tempo.json; run pipeline.tempo and pipeline.drums first")
    return max(files, key=lambda p: (p.stat().st_mtime, p.name))


def detected_us(song: Song):
    f = song.midi / "tempo.json"
    return int(json.loads(f.read_text())["tempo_us"]) if f.exists() else None


def beat_us(song: Song) -> float:
    """Microseconds per beat, not rounded."""
    f = song.midi / "tempo_correction.json"
    if f.exists():
        c = json.loads(f.read_text())
        return float(c["tempo_us"]) if "tempo_us" in c else notes.tempo_of(drum_midi(song)) / float(c["factor"])
    us = detected_us(song) or notes.tempo_of(drum_midi(song))
    bpm = 60e6 / us
    return us * bpm / at_least_min(bpm)


def tempo_us(song: Song) -> int:
    """The same as a MIDI tempo."""
    return round(beat_us(song))


def bar_s(song: Song) -> float:
    return 4 * beat_us(song) / 1e6


# ---------------------------------------------------------------- correcting

def write_drums(song: Song):
    """The drum MIDI at the song's tempo, beside the drum step's file; None if that already has it."""
    import mido
    src, us = drum_midi(song), tempo_us(song)
    old = notes.tempo_of(src)
    for p in song.midi.glob("drums_boost_c_*bpm.mid"):
        p.unlink()
    if old == us:
        return None
    mf = mido.MidiFile(src)
    for track in mf.tracks:
        now = last = 0
        for m in track:
            now += m.time
            tick = round(now * old / us)
            m.time, last = tick - last, tick
            if m.type == "set_tempo":
                m.tempo = us
    dst = song.midi / f"drums_boost_c_{60e6 / us:.0f}bpm.mid"
    mf.save(dst)
    return dst


def correct(song: Song, bpm: float):
    drum_us = notes.tempo_of(drum_midi(song))
    factor = bpm / (60e6 / drum_us)
    (song.midi / "tempo_correction.json").write_text(json.dumps(
        {"factor": factor, "tempo_us": drum_us / factor, "why": f"user: {bpm} BPM, drum step: {60e6 / drum_us:.2f}"}))
    write_drums(song)


def at_another_tempo(song: Song) -> list[str]:
    """Finished MIDI files that have to be made again."""
    us, names = tempo_us(song), ("bass_*clean*.mid", "piano_*clean*.mid", "guitar_*clean*.mid", "other_dettato.mid", "vocals/vocals_*.mid")
    return sorted(str(p.relative_to(song.midi)) for d in (song.midi, song.midi / "stem_aux") for n in names for p in d.glob(n) if notes.tempo_of(p) != us)


# ---------------------------------------------------------------- detecting

def librosa_bpm(audio) -> float:
    """librosa's tempo of a (channels, samples) or mono array at 44.1 kHz; 120 if it fails."""
    import librosa
    try:
        t, _ = librosa.beat.beat_track(y=audio.mean(axis=0) if audio.ndim > 1 else audio, sr=44100)
        t = at_least_min(float(np.atleast_1d(t)[0]))
        return t if 60.0 <= t <= 260.0 else 120.0
    except Exception:
        return 120.0


def _attacks(wav):
    import librosa
    sr, hop = 22050, 128
    y, _ = librosa.load(wav, sr=sr, mono=True)
    e = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    return np.arange(len(e)) * hop / sr, np.maximum(e - np.median(e), 0)


def _fit(t, e, around):
    g = np.arange(around * (1 - RANGE), around * (1 + RANGE), STEP)
    return float(g[int(np.argmax([sum(abs((e * np.exp(2j * np.pi * t * b / 60 * k)).sum()) for k in (1, 2, 4)) for b in g]))])


def load_tracker():
    from beat_this.inference import Audio2Beats
    return Audio2Beats(checkpoint_path="final0", device="cuda", dbn=False)


def detect(mix_wav, hits_wav, tracker) -> dict:
    import librosa
    import soundfile as sf
    old = librosa_bpm(librosa.load(hits_wav, sr=44100, mono=False)[0])
    x, sr = sf.read(mix_wav, dtype="float32", always_2d=True)
    beats, _ = tracker(x, sr)
    beats = np.asarray(beats)
    rough_of = lambda b, other: float(60 / np.median(np.diff(b))) if len(b) > 8 else other
    rough = rough_of(beats, old)
    t, e = _attacks(hits_wav)
    mid = t[-1] / 2
    f = _fit(t, e, rough)
    halves = [_fit(t[q], e[q], rough_of(beats[b], rough)) for q, b in ((t < mid, beats < mid), (t >= mid, beats >= mid))]
    k = min((0.5, 1, 2), key=lambda k: abs(np.log(f * k / old)))
    k *= at_least_min(f * k) / (f * k)
    return {"bpm": round(f * k, 2), "sure": abs(halves[0] / halves[1] - 1) <= AGREE, "halves": [round(h * k, 2) for h in halves],
            "rough": round(rough, 2), "librosa": round(old, 2)}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+")
    ap.add_argument("--bpm", type=float, help="the song's real tempo (one song)")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    songs = [Song(s) for s in args.songs]
    if args.bpm or args.show:
        if args.bpm:
            if len(songs) != 1:
                raise SystemExit("--bpm is for one song")
            correct(songs[0], args.bpm)
        for song in songs:
            copy = next(song.midi.glob("drums_boost_c_*bpm.mid"), None)
            print(f"{song.name}: {60e6 / tempo_us(song):.2f} BPM; drum MIDI: {(copy or drum_midi(song)).name}")
            old = at_another_tempo(song)
            if old:
                print("  written at another tempo, transcribe again before using them together: " + ", ".join(old))
        return
    tracker = load_tracker()
    for song in songs:
        empty = flags.of(song, "drums")["no_instrument"]
        d = detect(song.mix, song.mix if empty else song.stem("drums"), tracker)
        d |= {"from": "mix (no drums)" if empty else "drum stem", "check_by_ear": bool(empty or not d["sure"])}
        print(f"{song.name}: {d['bpm']:.2f} BPM" + ("  CHECK BY EAR" if d["check_by_ear"] else ""), flush=True)
        if list(song.midi.glob("drums_boost_c*.mid")):
            print(f"  not saved: this song's MIDI is already written at {60e6 / tempo_us(song):.2f} BPM")
            continue
        song.midi.mkdir(exist_ok=True)
        (song.midi / "tempo.json").write_text(json.dumps({**d, "tempo_us": round(60e6 / d["bpm"])}, indent=1))


if __name__ == "__main__":
    main()
