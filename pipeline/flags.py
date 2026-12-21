"""Stem flags: is there an instrument in the stem, or only bleed? (user, 2026-12-15; all 6 stems since 2026-12-19)

    python -m pipeline.flags results/<folder> [...] [--stems aux]          # -> midi/stem_flags.json

Levels are the mono power per 1 s block against the mix in that second; seconds where the mix itself is nearly silent don't count. In this order:
  no_instrument      even the stem's loudest second is more than 30 dB below the mix: no MIDI is made (drums: a file without hits);
  likely_extraneous  within 20 dB of the mix for less than 5% of the song or 10 s, whichever is shorter: probably bleed. MIDI is made, the flag is information;
  instrument         otherwise.
It measures level, not bleed: a quiet real part looks the same as bleed. Every transcription step checks its own stem; this step writes them all in one file.
"""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf

from pipeline import song as songs

EMPTY_DB = -30.0
NEAR_DB, NEAR_SHARE, NEAR_MAX_S = -20.0, 0.05, 10
SILENT_MIX_DB = 40.0                                          # below the mix's loudest second


def _seconds_db(x, sr):
    m = x.mean(axis=1)
    n = len(m) // sr
    return 10 * np.log10((m[: n * sr].reshape(n, sr) ** 2).mean(axis=1) + 1e-12)


@lru_cache(2)
def _mix(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    db = _seconds_db(x, sr)
    return db, db > db.max() - SILENT_MIX_DB, float((x ** 2).mean())


def flag(mix: Path, wav: Path) -> dict:
    """{"status", "no_instrument", "likely_extraneous", measurements} of one file."""
    mixdb, live, power = _mix(mix)
    x, sr = sf.read(wav, dtype="float32", always_2d=True)
    rel = (_seconds_db(x, sr)[: len(mixdb)] - mixdb)[live[: len(mixdb)]]
    near, cut, peak = int((rel > NEAR_DB).sum()), min(NEAR_SHARE * len(rel), NEAR_MAX_S), float(rel.max())
    empty = peak < EMPTY_DB
    bleed = empty or near < cut
    return {"status": "no_instrument" if empty else "likely_extraneous" if bleed else "instrument", "no_instrument": empty, "likely_extraneous": bleed,
            "share_within": round(near / len(rel), 4), "seconds_within": near, "cut_seconds": round(cut, 2), "peak_db": round(peak, 1),
            "whole_db": round(10 * np.log10(float((x ** 2).mean()) / power + 1e-20), 1)}


def of(song, stem: str) -> dict:
    return flag(song.mix, song.stem(stem))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = songs.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    for song in songs.from_args(ap.parse_args()):
        found = {stem: of(song, stem) for stem in songs.SIX}
        (song.out_dir / "stem_flags.json").write_text(json.dumps({"stem_set": song.stems, "stems": found}, indent=2))
        which = lambda status: ", ".join(s for s, f in found.items() if f["status"] == status) or "none"
        print(f"{song.name}: no instrument: {which('no_instrument')}; likely extraneous: {which('likely_extraneous')}", flush=True)


if __name__ == "__main__":
    main()
