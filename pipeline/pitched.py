"""Bass, piano and guitar: one chain, with the differences in INSTRUMENTS.

    python -m pipeline.pitched bass,piano,guitar results/<folder> [...] [--stems aux] [--out NAME] [--from-raw]        # one or several, which then share the model

  1. stem flag (flags.py): no instrument -> no MIDI; likely extraneous -> transcribed, flagged in the log;
  2. retune to the nearest semitone (tuning.py);
  3. MuScriptor medium on the stem, with only this instrument's labels (muscriptor_run.py); bass with the chunk patch. Raw notes are saved;
  4. bass: octave doubles removed: of notes starting within 20 ms of each other, those 12, 24, ... semitones above a lower one;
  5. silence gate (silence_gate.py);
  6. guitar: strum rule (strum_rule.py);
  7. duplicates and bursts merged (notes.merge_repeats);
  8. written at the song's tempo, starting where the audio does, and read back; timing check against the stem (timing_check.py), report only.
--from-raw redoes 4-8 from the saved raw notes, without the GPU (with --out: from the real run's raw notes, stem default only).
Files: <name>_clean.mid (one track: the one to use), <name>_clean_labels.mid (piano, guitar: one track per MuScriptor label), raw notes, <instrument>_log.json.
"""
import argparse
import json
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import soundfile as sf

from pipeline import flags, muscriptor_run, notes, silence_gate, strum_rule, tempo, timing_check, tuning
from pipeline import song as songs

ACOUSTIC_BASS, ELECTRIC_BASS = 32, 33                         # MuScriptor's programs for its two bass labels
OCTAVE_S = 0.020
INSTRUMENTS = {
    "bass": {"labels": ["electric_bass", "acoustic_bass"], "clean": "bass_muscriptor_stem_clean", "raw": "bass_muscriptor_stem_retuned.mid",
             "patch": 0.5, "octaves": True, "strum": False},
    "piano": {"labels": ["acoustic_piano", "electric_piano", "organ"], "clean": "piano_muscriptor_clean", "raw": "piano_muscriptor_raw.mid",
              "patch": None, "octaves": False, "strum": False},       # no patch: silent or ambiguous piano can have a low end chance (user, 2026-12-16)
    "guitar": {"labels": ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"], "clean": "guitar_muscriptor_clean",
               "raw": "guitar_muscriptor_raw.mid", "patch": None, "octaves": False, "strum": True},
}


def bass_one_track(ns) -> list:
    """Bass is one track: electric bass if MuScriptor used that label at all, acoustic only if it was the only one (user, 2026-12-16)."""
    program = ELECTRIC_BASS if not ns or any(n[4] != ACOUSTIC_BASS for n in ns) else ACOUSTIC_BASS
    return [n[:4] + (program, False) for n in ns]


def without_octaves(ns) -> list:
    ns, gone = sorted(ns), set()
    for i, a in enumerate(ns):
        for j in range(i + 1, len(ns)):
            if ns[j][0] - a[0] >= OCTAVE_S:
                break
            d = ns[j][2] - a[2]
            if d and d % 12 == 0:
                gone.add(i if d < 0 else j)
    return [n for i, n in enumerate(ns) if i not in gone]


def clean(raw, how, regions, bars, tempo_us) -> tuple[list, dict]:
    ns = without_octaves(raw) if how["octaves"] else raw
    octaves = len(raw) - len(ns)
    ns, cut, stopped = silence_gate.gate(ns, regions)
    played = strum_rule.apply(ns, bars, tempo_us)
    out, dups, bursts = notes.merge_repeats(played, tempo_us)
    return out, {"raw": len(raw), "octaves": octaves, "gate_cut": len(cut), "gate_stopped": len(stopped), "strum_rule": len(ns) - len(played), "duplicates": dups,
                 "burst_notes": bursts, "notes": len(out)}


def finish(song, instrument, flag, take, bars):
    """Steps 4-8. take: MuScriptor's notes; None = from the saved raw notes. bars: the strum rule's, being worked out."""
    how, wav, us = INSTRUMENTS[instrument], song.stem(instrument), tempo.tempo_us(song)
    t, names = tuning.measure(song), muscriptor_run.track_names()
    raw_file, chunks = song.out_dir / how["raw"], None
    if take is None:
        source = raw_file if raw_file.exists() or song.stems != "default" else song.midi / how["raw"]
        if not source.exists():
            raise SystemExit(f"{song.name}: no raw notes for the {instrument} from stem {song.stems} yet: run it once without --from-raw")
        raw = notes.read(source)[0]
    else:
        raw, chunks = take.notes, take.chunk_log(4 * us / 1e6)
    if instrument == "bass":
        raw = bass_one_track(raw)
        versions = [("", raw, names)]
    else:
        versions = [("", [n[:4] + (0, False) for n in raw], {(0, False): f"{instrument} (MuScriptor)"}), ("_labels", raw, names)]
    if take is not None:
        notes.write(raw, raw_file, us, names)
    regions, threshold = silence_gate.silent_regions(wav)
    bars = bars.result() if bars else []
    files = {}
    for suffix, ns, track in versions:
        out, counts = clean(ns, how, regions, bars, us)
        back = notes.write(out, song.out_dir / f"{how['clean']}{suffix}.mid", us, track)
        counts["checks_failed"] = silence_gate.problems(back, regions) + notes.close_repeats_left(back, notes.burst_limit(us)) \
            + (len(back) - len(without_octaves(back)) if how["octaves"] else 0)
        counts["tracks"] = {track[p, False]: sum(n[4] == p for n in back) for p in sorted({n[4] for n in back})}
        files[f"{how['clean']}{suffix}.mid"] = counts
        if not suffix:
            main_notes, main_counts = back, counts
    lag = timing_check.lag(wav, [n[0] for n in main_notes])
    log = {"stem_set": song.stems, "stem_flag": flag, "model": "MuScriptor medium", "labels": how["labels"], "chunk_patch": how["patch"],
           **t.log(), "tempo_us": us, "silent_regions_s": [[round(a, 2), round(b, 2)] for a, b in regions], "silence_threshold_dbfs": round(threshold, 1),
           "strum_bars": bars, "files": files, "timing": lag, "chunks": chunks}
    (song.out_dir / f"{instrument}_log.json").write_text(json.dumps(log, indent=1))
    opened = [f"m{c['bar']:.1f}" for c in chunks or [] if c["opened"]]
    print(f"{song.name}: {instrument} {flag['status']}; {main_counts['notes']} notes of {main_counts['raw']}; detune {t.detune_cents:+.0f} cents; timing "
          f"{timing_check.text(lag)}" + (f"; chunks opened {', '.join(opened)}" if opened else "")
          + (f"; CHECKS FAILED: {main_counts['checks_failed']}" if main_counts["checks_failed"] else ""), flush=True)


def run(song, instruments, args) -> list[str]:
    """The instruments that failed."""
    found = {i: flags.of(song, i) for i in instruments}
    for i in [i for i in instruments if found[i]["no_instrument"]]:
        print(f"{song.name}: {i}: no instrument: no MIDI", flush=True)
        del found[i]
    takes = dict.fromkeys(found)
    with ThreadPoolExecutor(4) as ex:
        # 15 s on the CPU, from the audio alone: done while the GPU writes
        bars = {i: ex.submit(strum_rule.strum_bars, song.stem(i), tempo.tempo_us(song)) for i in found if INSTRUMENTS[i]["strum"]}
        if found and not args.from_raw:
            model, t = ex.submit(_model), tuning.measure(song)
            for i in found:
                how = INSTRUMENTS[i]
                takes[i] = muscriptor_run.Take(sf.read(song.stem(i), dtype="float32", always_2d=True)[0], t, how["labels"], how["patch"])
            model.result()(list(takes.values()))
        work, failed = {i: ex.submit(finish, song, i, found[i], takes[i], bars.get(i)) for i in found}, []
        for i, job in work.items():
            try:
                job.result()
            except (Exception, SystemExit):                    # the others still get their files
                traceback.print_exc()
                failed.append(i)
    return failed


@lru_cache(1)
def _model():
    return muscriptor_run.Transcriber()


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruments", help="comma-separated: " + ", ".join(INSTRUMENTS))
    songs.add_args(ap)
    ap.add_argument("--from-raw", action="store_true", help="redo the clean-up from the saved raw notes")
    args = ap.parse_args()
    instruments = args.instruments.split(",")
    if set(instruments) - set(INSTRUMENTS):
        ap.error("instruments: " + ", ".join(INSTRUMENTS))
    failed = [i for song in songs.from_args(args) for i in run(song, instruments, args)]
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
