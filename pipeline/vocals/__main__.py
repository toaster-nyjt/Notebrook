"""Vocals: the vocal stem -> lead and backing MIDI.

    python -m pipeline.vocals results/<folder> [...] [--stems aux] [--out NAME] [--start split|detect|transcribe|clean] [--end ...]

  split       lead / backing, and the flags (split.py);
  detect      rap in the lead (rap.py, learn.py), singing in the backing (backing.py);
  transcribe  MuScriptor on both parts (transcribe.py);
  clean       the user's rules (clean.py) -> midi/vocals/vocals_lead.mid, vocals_backing.mid.
--start begins at a later step, from the files of an earlier run; with --out from the real run's, where NAME has none of its own yet. --end stops after a step. No key detection and no autotune (user).
The spare part is a separate option: python -m pipeline.vocals.game results/<folder>
"""
import argparse
import sys

from pipeline import flags
from pipeline import song as songs

STEPS = ("split", "detect", "transcribe", "clean")


def main():
    import torch
    from pipeline.vocals import backing, clean, rap, split
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = songs.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--start", choices=STEPS, default="split")
    ap.add_argument("--end", choices=STEPS, default="clean")
    args = ap.parse_args()
    steps, todo = STEPS[STEPS.index(args.start):STEPS.index(args.end) + 1], []
    for song in songs.from_args(args):
        if flags.of(song, "vocals")["no_instrument"]:
            print(f"{song.name}: vocals: no instrument: no MIDI", flush=True)
        else:
            todo.append(song)
    if not todo:
        return
    if "split" in steps:
        split.split(todo)
    if "detect" in steps:
        from pipeline.vocals import detector
        net = detector.load()
        for song in todo:
            rap.run(song, net)
            backing.run(song, net)
        del net
        torch.cuda.empty_cache()
    if "transcribe" in steps:
        from pipeline.vocals import transcribe
        model = transcribe.Transcriber()
        for song in todo:
            transcribe.run(song, model)
    if "clean" in steps:
        for song in todo:
            clean.run(song)


if __name__ == "__main__":
    main()
