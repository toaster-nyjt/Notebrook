"""A song's results folder. The only place that knows the folders and the stem files; each step names its own MIDI and logs.

  results/<date_time_song>/
    run_manifest.json                     models, settings and timings of the separation
    stems/00_original_mix.wav             the reference to line up against
    stems/NN_6stem_<stem>.wav             the stereo run; NN_drumsep_<piece>.wav = its drum stem split into the kit
    stems/tests/P/<stem>.wav              the mono run (these two runs and the kit are removed by the app once the song is made; see Song.passes)
    stems/tests/<STEM_SETS[...]>/         the stem default, or stem aux: six stems + unassigned.wav
    stems/tests/<SPLIT>/                  lead.wav, backing.wav, split.json; with --out or stem aux a second folder, ending in _<out>
    midi/                                 tempo, flags, MIDI and logs
    midi/<out>/                           the same for a run with --out, or for stem aux ("stem_aux")

Older result folders, made before these names were settled, can be given to every step too.
"""
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
THIRD_PARTY = ROOT / "third_party"

SIX = ("vocals", "drums", "bass", "guitar", "piano", "other")
KIT = ("kick", "snare", "toms", "hihat", "ride", "crash")
STEM_SETS = {"default": "MS-chain-AB-HL16FWbGR-W3Vg4-noAp", "aux": "stem_aux"}
SPLIT = "vocal_split_mm_aufr33+gabox2"
GONE = "{}: the separation's runs aren't there (the app removes them once a song is made): python -m pipeline.separate --again <folder> makes them again, run.py does it by itself"


def find(where) -> Path:
    """A results folder by path, folder name or song name."""
    for p in (Path(where), ROOT / where, RESULTS / where):
        if (p / "stems").is_dir():
            return p.resolve()
    hits = [p for p in sorted(RESULTS.glob("????-??-??_????_*")) if (p / "stems").is_dir() and song_name(p) == str(where)]
    if len(hits) != 1:
        raise SystemExit(f"{where}: {'no results folder' if not hits else 'more than one results folder, give the path: ' + ', '.join(p.name for p in hits)}")
    return hits[0]


def song_name(folder: Path) -> str:
    """The song's part of a folder name (older folders also end in the GPU's name)."""
    return re.sub(r"_(RTX|GTX)\w+$", "", re.sub(r"^\d{4}-\d\d-\d\d_\d{4}_", "", folder.name))


def new_folder(song_wav: Path) -> Path:
    base = RESULTS / f"{dt.datetime.now():%Y-%m-%d_%H%M}_{song_wav.stem}"
    folder, n = base, 2
    while folder.exists():
        folder, n = Path(f"{base}-{n}"), n + 1
    return folder


class Song:
    """One song folder, the stem set its transcriptions read, and where their files go."""

    def __init__(self, where, stems: str = "default", out: str | None = None):
        self.folder, self.stems = find(where), stems
        self.out = out if out is not None else "" if stems == "default" else "stem_aux"
        self.name = song_name(self.folder)
        self.audio = self.folder / "stems"
        self.mix = self.audio / "00_original_mix.wav"
        self.midi = self.folder / "midi"                          # tempo and drums: one of each per song
        self.out_dir = self.midi / self.out                       # everything that depends on the stem set
        self.stem_dir = self.audio / "tests" / STEM_SETS[stems]
        self.split_dir = self.audio / "tests" / (SPLIT + (f"_{self.out}" if self.out else ""))
        self._real_out = "" if stems == "default" else "stem_aux"

    def made(self, name: str) -> Path:
        """A file in midi/ from an earlier vocal step: this run's own, else the real run's, so a trial (--out) can start at a later step."""
        own, real = self.out_dir / name, self.midi / self._real_out / name
        return own if own.exists() or not real.exists() else real

    def made_split(self) -> Path:
        """The folder with lead.wav, backing.wav and split.json, found the same way."""
        real = self.audio / "tests" / (SPLIT + (f"_{self._real_out}" if self._real_out else ""))
        return real if not (self.split_dir / "split.json").exists() and (real / "split.json").exists() else self.split_dir

    def stereo_run(self, stem: str) -> Path:
        f = next(self.audio.glob(f"*_6stem_{stem}.wav"), None)
        if not f:
            raise FileNotFoundError(GONE.format(self.folder))
        return f

    def mono_run(self, stem: str) -> Path:
        f = self.audio / "tests" / "P" / f"{stem}.wav"
        if not f.exists():
            raise FileNotFoundError(GONE.format(self.folder))
        return f

    def kit(self) -> dict:
        kit = {p: f for p in KIT for f in self.audio.glob(f"*_drumsep_{p}.wav")}
        if len(kit) < len(KIT):
            raise FileNotFoundError(GONE.format(self.folder))
        return kit

    def passes(self) -> list[Path]:
        """The separation's two runs and the kit, as they are on disk: only the steps up to the drums and stem aux read them. The app removes them once a song is
        made, to save space (about 1.9 GB for a 5-minute song); run.py separates the song again when a step needs them."""
        a = self.audio
        return sorted([*a.glob("*_6stem_*.wav"), *a.glob("*_drumsep_*.wav"), *(a / "tests" / "P").glob("*.wav")])

    def has_passes(self) -> bool:
        a = self.audio
        return all(any(a.glob(f"*_6stem_{s}.wav")) and (a / "tests" / "P" / f"{s}.wav").exists() for s in SIX) and all(any(a.glob(f"*_drumsep_{p}.wav")) for p in KIT)

    def stem(self, stem: str) -> Path:
        """The audio a stem is transcribed from. Drums: always the stereo run's, which DrumSep's kit was made from."""
        return self.stereo_run("drums") if stem == "drums" else self.stem_dir / f"{stem}.wav"

    def args(self) -> list[str]:
        """This song on the command line of another step."""
        return [str(self.folder), "--stems", self.stems, "--out", self.out]


def add_args(ap, many: bool = True):
    ap.add_argument("songs", nargs="+" if many else 1, help="results folder (path or name) or song name")
    ap.add_argument("--stems", choices=list(STEM_SETS), default="default", help="stem set to transcribe from; aux writes to midi/stem_aux/")
    ap.add_argument("--out", help="write to midi/<OUT>/ instead, to try a change beside the real files")
    return ap


def from_args(args) -> list[Song]:
    songs = [Song(s, args.stems, args.out) for s in args.songs]
    for s in songs:
        if not s.stem_dir.is_dir():
            raise SystemExit(f"{s.folder.name}: {s.stem_dir.name} is missing; make it with pipeline.{'stem_aux' if args.stems == 'aux' else 'rebuild'}")
        s.out_dir.mkdir(parents=True, exist_ok=True)
    return songs
