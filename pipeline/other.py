"""The `other` stem (synths, strings, winds, brass): dettato -> one named MIDI track per instrument (user, 2026-12-19).

    python -m pipeline.other results/<folder> [...] [--stems aux] [--out NAME] [--redo]          # -> midi/other_dettato.mid

  1. stem flag; 2. retune (both as for the other instruments);
  3. dettato with all its labels, in its own environment (other_dettato.py in .venv-dettato). Its raw notes are kept and reused unless --redo;
  4. the user's label rules: a "voice" track is really a synth voice: renamed, joining "synth voice" if there is one. With a flute and a saxophone in the song, the flute's
     notes join the highest saxophone there; without a saxophone the flute stays;
  5. per instrument: silence gate, nothing after the audio's end, duplicates merged, and where a pitch is struck while it still sounds, the first note ends there;
  6. written at the song's tempo; timing check.
Left out on purpose, because they delete real notes here: bursts, octaves, repeat rules, one note at a time. Velocity is dettato's confidence, not loudness.
Instrument names are its guesses.
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from pipeline import flags, notes, silence_gate, tempo, timing_check, tuning
from pipeline import song as songs

SYNTH_VOICE_PROGRAM = 54
SAXES = ("soprano sax", "alto sax", "tenor sax", "baritone sax")     # highest first
RAW = "other_dettato_raw.json"


def label_rules(by: dict) -> tuple[dict, list]:
    """{label: notes} -> (the same after the user's rules, what was done)."""
    by, done = {k: list(v) for k, v in by.items()}, []
    if "voice" in by:
        done.append("voice -> synth voice" + (" (merged)" if "synth voice" in by else ""))
        by.setdefault("synth voice", []).extend(by.pop("voice"))
    sax = next((s for s in SAXES if s in by), None)
    if "flute" in by and sax:
        done.append(f"flute ({len(by['flute'])} notes) -> {sax}")
        by[sax] += by.pop("flute")
    return by, done


def no_overlaps(ns) -> list:
    """A track can't sound a pitch twice at once (a DAW cuts or hangs it): the earlier note ends where the next starts, which lasts to the later end of the two."""
    by, out = {}, []
    for n in sorted(ns):
        by.setdefault(n[2], []).append(list(n))
    for v in by.values():
        for a, b in zip(v, v[1:]):
            if b[0] < a[1]:
                a[1], b[1] = b[0], max(a[1], b[1])
        out += [tuple(n) for n in v]
    return sorted(out)


def finish(song, flag, t, us):
    wav, K = song.stem("other"), t.K
    raw = json.loads((song.out_dir / RAW).read_text())
    by, program = {}, {}
    for s, e, p, v, g, label in raw["notes"]:
        by.setdefault(label, []).append((s * K, max(e * K, s * K + 1e-3), int(p), max(1, min(127, int(v))), int(g), False))
        program[label] = int(g)
    program["synth voice"] = SYNTH_VOICE_PROGRAM
    ruled, done = label_rules(by)
    regions = silence_gate.silent_regions(wav)[0] + [(sf.info(str(wav)).duration - 0.05, 1e9)]
    out, names, tracks = [], {}, {}
    for label, ns in sorted(ruled.items(), key=lambda x: -len(x[1])):
        one = no_overlaps(notes.merge([n[:4] + (0, False) for n in silence_gate.gate(ns, regions)[0]], notes.DUPLICATE_S)[0])
        g = program[label]
        while (g, False) in names:                             # one track per program: two labels must not share one
            g = (g + 1) % 128
        names[g, False], tracks[label] = f"{label} (dettato)", {"raw": len(ns), "notes": len(one)}
        out += [n[:4] + (g, False) for n in one]
    back = notes.write(out, song.out_dir / "other_dettato.mid", us, names)
    lag = timing_check.lag(wav, [n[0] for n in back])
    (song.out_dir / "other_log.json").write_text(json.dumps({
        "stem_set": song.stems, "stem_flag": flag, "model": "dettato 2.0.1", **t.log(), "tempo_us": us, "label_rules": done, "tracks": tracks,
        "labels_raw": {k: len(v) for k, v in by.items()}, "timing": lag}, indent=1))
    print(f"{song.name}: other {flag['status']}; {len(back)} notes: " + ", ".join(f"{k} {v['notes']}" for k, v in tracks.items())
          + f"; detune {t.detune_cents:+.0f} cents; timing {timing_check.text(lag)}" + (f"; {'; '.join(done)}" if done else ""), flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = songs.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--redo", action="store_true", help="run dettato again even if its raw notes are there")
    args = ap.parse_args()

    def prepare(song):
        flag = flags.of(song, "other")
        return song, flag, None if flag["no_instrument"] else tuning.measure(song)
    with ThreadPoolExecutor(3) as ex:
        work = list(ex.map(prepare, songs.from_args(args)))
    jobs = []
    for song, _, t in work:
        raw, real = song.out_dir / RAW, song.midi / RAW
        if t and not args.redo and not raw.exists() and song.stems == "default" and real.exists():
            raw.write_bytes(real.read_bytes())                 # --out: the real run's raw notes, made from the same stem
        if t and (args.redo or not raw.exists()):
            jobs.append({"wav": str(song.stem("other")), "sr": t.declared_sr, "out": str(raw)})
    if jobs:
        file = work[0][0].out_dir / "_other_jobs.json"
        file.write_text(json.dumps(jobs))
        try:
            subprocess.run([str(songs.ROOT / ".venv-dettato" / "Scripts" / "python.exe"), "-m", "pipeline.other_dettato", str(file)], check=True, cwd=songs.ROOT)
        finally:
            file.unlink()
    for song, flag, t in work:
        if t:
            finish(song, flag, t, tempo.tempo_us(song))
        else:
            print(f"{song.name}: other: no instrument: no MIDI", flush=True)


if __name__ == "__main__":
    main()
