"""A whole song, start to end: audio file -> stems -> MIDI for every stem -> sheet music.

    .venv/Scripts/python run.py songs/<song>.wav [--bpm 94] [--stems aux]          # a new song (mp3, flac ... and other sample rates are converted first, into songs/)
    .venv/Scripts/python run.py results/<folder> --steps bass,vocals               # some steps again
    .venv/Scripts/python run.py results/<folder> --stems aux                       # the same song from stem aux -> midi/stem_aux/
    .venv/Scripts/python run.py results/<folder> --steps spare                     # only GAME's spare vocal part; never made unless asked for (or --spare)
    .venv/Scripts/python run.py results/<folder> --steps lyrics --lyrics <file.txt | transcribe> [--lyrics-source lrclib]   # timed lyrics; never made unless asked for

Every step is its own process, in this order, and can be run alone (python -m pipeline.<step>, see PIPELINE.md). Two exceptions, for speed: bass, piano and guitar are one
process, and with a new song the vocals are split into lead and backing while tempo, drums and flags are worked out, which need little of the GPU. A step that fails is reported at the end and the
others still run, except after separation, stem aux, tempo and drums, which the rest needs. Flags are only printed and saved: nothing stops on them.
The app removes the separation's two runs and the kit once a song is made; a run that needs them again (stem aux, tempo, drums, flags) separates the song again first.
The run's progress is in <folder>/progress.json from its first second, for the app: every step in order, its state and its seconds (Progress, below).
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from pipeline.song import ROOT, STEM_SETS, Song, new_folder, song_name

STEPS = {"separate": ["separate"], "aux": ["stem_aux"], "tempo": ["tempo"], "drums": ["drums"], "flags": ["flags"], "bass": ["pitched", "bass"],
         "piano": ["pitched", "piano"], "guitar": ["pitched", "guitar"], "vocals": ["vocals"], "spare": ["vocals.game"], "other": ["other"], "score": ["score"],
         "lyrics": ["lyrics"]}
NEEDED = ("separate", "aux", "tempo", "drums")
PITCHED = ("bass", "piano", "guitar")
BESIDE_SPLIT = ("tempo", "drums", "flags")
PER_STEM_SET = ("flags", "bass", "piano", "guitar", "vocals", "spare", "other", "score")
READ_PASSES = ("aux", "tempo", "drums", "flags")             # the steps that read the separation's two runs or the kit (pipeline/song.py, Song.passes)


class Progress:
    """<folder>/progress.json, rewritten at every change: the run's state (running, done, failed, stopped) and each step in the order it runs, with its state
    (waiting, running, done, failed, skipped), its seconds, and the stems it finishes ("parts"; the vocal split starts while tempo, drums and flags run)."""
    PARTS = {"drums": ["drums"], "vocals": ["vocals"], "other": ["other"]}

    def __init__(self, folder: Path, names: list[str]):
        folder.mkdir(parents=True, exist_ok=True)
        self.file = folder / "progress.json"
        self.data = {"song": song_name(folder), "folder": str(folder), "state": "running", "pid": os.getpid(), "started": self.now(), "updated": None,   # pid: a run killed outright stays "running"; a reader checks it is alive
                     "steps": [{"step": n, "parts": n.split(",") if n.split(",")[0] in PITCHED else self.PARTS.get(n, []), "state": "waiting", "seconds": None} for n in names]}
        self.write()

    @staticmethod
    def now() -> str:
        return dt.datetime.now().astimezone().isoformat(timespec="seconds")

    def step(self, name: str, state: str, seconds: float | None = None):
        for s in self.data["steps"]:
            if s["step"] == name:
                s["state"] = state
                if seconds is not None:
                    s["seconds"] = round(seconds)
        self.write()
        if name == "separate" and state != "running":           # its own count of its share (pipeline/separate.py): only after the step is marked, or the app's bar falls back
            try:
                self.file.with_name("separating.json").unlink(missing_ok=True)
            except OSError:                                    # a reader holds it open; it isn't read any more
                pass

    def end(self, state: str):
        self.data["state"] = state
        for s in self.data["steps"]:
            if s["state"] in ("waiting", "running"):
                s["state"] = "skipped"
        self.write()

    def write(self):
        self.data["updated"] = self.now()
        part = self.file.with_name("progress.json.part")
        part.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        for _ in range(50):                                   # a reader holding the file open blocks the swap on Windows for a moment
            try:
                os.replace(part, self.file)
                return
            except PermissionError:
                time.sleep(0.02)
        os.replace(part, self.file)


def to_wav(source: Path) -> Path:
    """The song as a 44.1 kHz .wav, which is what the models need."""
    import soundfile as sf
    is_wav = source.suffix.lower() == ".wav"
    if is_wav and sf.info(str(source)).samplerate == 44100:
        return source
    wav = ROOT / "songs" / f"{source.stem}{'_44100' if is_wav else ''}.wav"
    wav.parent.mkdir(exist_ok=True)
    if not wav.exists():
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(source), "-ar", "44100", "-c:a", "pcm_f32le", str(wav)], check=True)
    return wav


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="audio file, or the results folder (or name) of a separated song")
    ap.add_argument("--stems", choices=list(STEM_SETS), default="default")
    ap.add_argument("--out", help="write the MIDI to midi/<OUT>/ instead, to try a change beside the real files")
    ap.add_argument("--bpm", type=float, help="the song's real tempo, set after the drums")
    ap.add_argument("--spare", action="store_true", help="also write GAME's spare vocal part (takes longer): a last resort when a lot of the backing is missing, single line only")
    ap.add_argument("--steps", help="only these, comma-separated: " + ", ".join(STEPS))
    ap.add_argument("--lyrics", help="with --steps lyrics: the lyrics as a text file, or 'transcribe' (Auto transcribe)")
    ap.add_argument("--lyrics-source", choices=("tags", "lrclib", "pasted"), default="pasted", help="where the --lyrics file came from")
    ap.add_argument("--lyrics-id", type=int, help="the LRCLIB entry the --lyrics file came from")
    args = ap.parse_args()
    source = Path(args.song)
    if source.is_file():
        folder, steps = new_folder(source), list(STEPS)
        source = to_wav(source)
    else:
        folder = Song(args.song).folder
        steps = [s for s in STEPS if s != "separate"]
        if any((folder / "midi").glob("drums_boost_c*.mid")) and (args.stems == "aux" or args.out):
            steps = ["aux", *PER_STEM_SET]                    # tempo and drums don't depend on the stem set
        if (folder / "stems" / "tests" / STEM_SETS["aux"]).is_dir():
            steps.remove("aux")
    if args.stems == "default" and "aux" in steps:
        steps.remove("aux")
    if args.steps:
        wanted = args.steps.split(",") + ["spare"] * args.spare
        if set(wanted) - set(STEPS) or ("separate" in wanted and not source.is_file()):
            ap.error("--steps: " + ", ".join(STEPS) + "; separate needs an audio file")
        steps = [s for s in STEPS if s in wanted]
        if "lyrics" in steps and not args.lyrics:
            ap.error("--steps lyrics needs --lyrics <file.txt> or --lyrics transcribe")
    elif not args.spare:
        steps.remove("spare")
    elif not source.is_file() and (Song(args.song, args.stems, args.out).out_dir / "vocals" / "vocals_lead.mid").exists():
        steps = ["spare"]                                     # a finished song: only the spare is missing
    if "lyrics" in steps and not (args.steps and "lyrics" in args.steps.split(",")):
        steps.remove("lyrics")                                # only when asked for, like the spare
    again = not source.is_file() and any(s in steps for s in READ_PASSES) and not Song(folder).has_passes()
    if again:
        steps.insert(0, "separate")                           # the app removed the two runs and the kit to save space: made again from the song's own mix
    failed, seconds, split, began = [], {}, None, time.perf_counter()
    pitched = [s for s in steps if s in PITCHED]

    def command(step, *more) -> list[str]:
        module, *rest = STEPS[step]
        if step in PITCHED:
            rest = [",".join(pitched)]
        rest += ([str(folder), "--again"] if again else [str(source.resolve()), "--folder", str(folder)]) if step == "separate" else [str(folder)]
        if step in PER_STEM_SET or step == "lyrics":
            rest += ["--stems", args.stems] + (["--out", args.out] if args.out else [])
        if step == "lyrics":
            rest += ["--transcribe"] if args.lyrics == "transcribe" else ["--text", str(Path(args.lyrics).resolve()), "--source", args.lyrics_source]
            rest += ["--lrclib-id", str(args.lyrics_id)] if args.lyrics_id else []
        return [sys.executable, "-m", f"pipeline.{module}", *rest, *more]

    order = [s for s in steps if s not in pitched[1:]]
    names = {s: ",".join(pitched) if s in pitched else s for s in order}
    progress, vocals_began = Progress(folder, [names[s] for s in order]), None
    try:
        for step in order:
            name, t = names[step], time.perf_counter()
            if step == "tempo" and "vocals" in steps:
                split = subprocess.Popen(command("vocals", "--end", "split"), cwd=ROOT)
                vocals_began = t
                progress.step("vocals", "running")
            if split and step not in BESIDE_SPLIT and "split" not in seconds:
                split.wait()
                seconds["split"] = round(time.perf_counter() - t)                            # what was left of it
                t = time.perf_counter()
            print(f"== {name}", flush=True)
            progress.step(name, "running")
            if step == "vocals" and split:
                code = split.returncode or subprocess.run(command(step, "--start", "detect"), cwd=ROOT).returncode
            else:
                code = subprocess.run(command(step), cwd=ROOT).returncode
            if not code and step == "drums" and args.bpm:
                code = subprocess.run([sys.executable, "-m", "pipeline.tempo", str(folder), "--bpm", str(args.bpm)], cwd=ROOT).returncode
            seconds[name] = round(time.perf_counter() - t)
            progress.step(name, "failed" if code else "done", time.perf_counter() - (vocals_began if step == "vocals" and vocals_began else t))
            if code:
                failed.append(name)
                if step in NEEDED:
                    break
        progress.end("failed" if failed else "done")
    except BaseException:
        progress.end("stopped")
        raise
    finally:
        if split and split.poll() is None:                                                   # stopped early
            split.terminate()
    if args.bpm and "drums" not in steps and not failed:
        print("--bpm is set after the drum step: use python -m pipeline.tempo <folder> --bpm, then run the other instruments again")
    print(f"\n{folder}\nseconds: {seconds}, {time.perf_counter() - began:.0f} in all" + (f"\nFAILED: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
