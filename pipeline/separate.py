"""Step 1: a song -> stems. The stereo run, DrumSep on its drum stem, the mono run P, then the stem default (rebuild.py).

    python -m pipeline.separate songs/<song>.wav [--folder results/<name>]
    python -m pipeline.separate results/<folder> --again      # the two runs and the kit again, after the app removed them (run.py does it by itself)

Both runs are 6stem: once on the mix, once on the mix folded to mono ((L + R) / 2 in both channels). The separation is deterministic.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from pipeline import rebuild
from pipeline.separator import Separator, read
from pipeline.song import SIX, STEM_SETS, Song, new_folder
from pipeline.spectral import SR

KIT_LABELS = {"hh": "hihat"}                                   # DrumSep's name -> file name
SECONDS = {"load": 10, "stereo run": 42, "drumsep": 26, "mono run": 40, "rebuild": 18}   # about, for a 5-minute song: each part's share of the progress


class Progress:
    """<folder>/separating.json, for the app: the share of this step that is really done (0-1), from the chunks the models have finished. run.py removes it once the step is marked done."""

    def __init__(self, folder: Path):
        self.file, self.share = folder / "separating.json", None

    def __call__(self, part: str, done: float = 0.0):
        names = list(SECONDS)
        share = round((sum(SECONDS[n] for n in names[:names.index(part)]) + SECONDS[part] * done) / sum(SECONDS.values()), 2)
        if share == self.share:
            return
        new = self.file.with_name("separating.json.part")
        try:
            new.write_text(json.dumps({"share": share}), encoding="utf-8")
            os.replace(new, self.file)
            self.share = share
        except OSError:                                        # a reader holds the file open: the next chunk writes it
            pass


def separate(song: Path, folder: Path | None = None, again: bool = False) -> Path:
    """again: song is a results folder whose two runs and kit were removed (Song.passes): they are made again from its own mix, which is the input they were made
    from, so they come out the same. The mix and the stem sets stay as they are; the stem default is rebuilt only if it isn't there."""
    if again:
        folder = Song(song).folder
        song = folder / "stems" / "00_original_mix.wav"
    mix, sr = read(song)
    if sr != SR:
        raise SystemExit(f"{song.name} is {sr} Hz; the models need {SR}: ffmpeg -i <song> -ar {SR} -c:a pcm_f32le songs/{song.stem}.wav")
    mix = np.concatenate([mix, mix]) if len(mix) == 1 else mix
    folder = folder or new_folder(song)
    stems, times = folder / "stems", {}
    (stems / "tests" / "P").mkdir(parents=True, exist_ok=again)
    print(f"{song.name}: {mix.shape[1] / sr:.1f} s -> {folder}", flush=True)

    def timed(name, fn):
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times[name] = round(time.perf_counter() - t, 1)
        print(f"  {name}: {times[name]} s", flush=True)
        return out

    progress = Progress(folder)
    progress("load")
    disk = ThreadPoolExecutor(2)                               # files are written while the next model runs
    written = []
    write = lambda path, x: written.append(disk.submit(lambda: sf.write(path, x[:, :mix.shape[1]].astype(np.float32).T, sr, subtype="FLOAT")))
    models = {n: timed(f"load {n}", lambda n=n: Separator(n)) for n in ("6stem", "drumsep")}
    six = timed("stereo run", lambda: models["6stem"](mix, lambda x: progress("stereo run", x)))
    kit = timed("drumsep", lambda: models["drumsep"](six["drums"], lambda x: progress("drumsep", x)))
    if not again:
        write(stems / "00_original_mix.wav", mix)
    write(stems / "01_6stem_vocals.wav", six["vocals"])
    write(stems / "04_6stem_drums.wav", six["drums"])
    rest = [(f"drumsep_{KIT_LABELS.get(k, k)}", x) for k, x in kit.items()] + [(f"6stem_{k}", six[k]) for k in ("bass", "guitar", "piano", "other")]
    for i, (name, x) in enumerate(rest, start=5):
        write(stems / f"{i:02d}_{name}.wav", x)
    del six, kit, rest
    mono = np.repeat(mix.mean(axis=0, keepdims=True), 2, axis=0)
    p = timed("mono run", lambda: models["6stem"](np.ascontiguousarray(mono, dtype=np.float32), lambda x: progress("mono run", x)))
    for k in SIX:
        write(stems / "tests" / "P" / f"{k}.wav", p[k])
    if not again:
        (folder / "run_manifest.json").write_text(json.dumps({
            "created": dt.datetime.now().isoformat(timespec="seconds"), "song": str(song.resolve()), "sample_rate": sr, "samples": mix.shape[1],
            "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "models": {n: m.settings for n, m in models.items()}, "seconds": times}, indent=2))
    for w in written:
        w.result()
    models.clear()
    torch.cuda.empty_cache()                                   # the models' memory, before the rebuild
    progress("rebuild")
    if not again or not all((stems / "tests" / STEM_SETS["default"] / f"{k}.wav").exists() for k in SIX):
        rebuild.rebuild(folder)
    progress("rebuild", 1.0)
    return folder


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", type=Path, help="the song's .wav; with --again, its results folder")
    ap.add_argument("--folder", type=Path, help="results folder to make (default: results/<date_time_song>)")
    ap.add_argument("--again", action="store_true", help="make the two runs and the kit again, for a song whose runs were removed to save space")
    args = ap.parse_args()
    separate(args.song, args.folder, args.again)


if __name__ == "__main__":
    main()
