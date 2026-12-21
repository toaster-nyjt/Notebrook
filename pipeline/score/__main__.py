"""Sheet music: the song map, then a MusicXML file per part -> midi/score/

    python -m pipeline.score results/<folder> [...] [--parts bass,guitar] [--stems aux] [--out NAME] [--redo]

song_map.json (bars, beats, swing, keys; song_map.py), <part>.musicxml (<part>_full.musicxml: where notes were left out, all of them), score_log.json, and timing.json: when every beat of the score sounds, for a player that moves along.
The transcriptions have to be finished. --redo listens for the beats, keys and chords again.
"""
import argparse
import json
import sys

from pipeline import song as songs
from pipeline.score import bass, drums, harmony, musicxml, pitched, song_map

PARTS = {"drums": drums.make, "bass": bass.make, "guitar": pitched.guitar, "piano": pitched.piano, "other": pitched.other, "vocals": pitched.vocals, "chords": harmony.chart}
NAMED = ("bass", "guitar", "piano", "vocals_lead")              # parts with the chords' names above them; and every pitched instrument in `other`


def in_key(marks: list, shift: int) -> list:
    """The chords' names as a transposing instrument reads them: root and bass moved like its notes (a B-flat tenor sax reads D for C)."""
    if not shift % 12:
        return marks
    return [(at, c if c is None else {**c, "root": (c["root"] + shift) % 12, "bass": None if c["bass"] is None else (c["bass"] + shift) % 12}) for at, c in marks]


def timing(m) -> list:
    """[[bar index, place in the bar 0-1, ms]] for every beat that was heard."""
    out, starts = [], [b["at"] for b in m.bars]
    for t, q in m.data["points"][:-1]:
        i = max(k for k, s in enumerate(starts) if s <= q + 1e-6)
        out.append([i, round((q - starts[i]) / (m.bars[i]["beats"] * 4 / m.bars[i]["unit"]), 5), round(t * 1000, 1)])
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = songs.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--parts", default=",".join(PARTS), help="comma-separated: " + ", ".join(PARTS))
    ap.add_argument("--redo", action="store_true", help="listen again for beats, keys and chords even if the answers are there")
    args = ap.parse_args()
    wanted = args.parts.split(",")
    if set(wanted) - set(PARTS):
        ap.error("--parts: " + ", ".join(PARTS))
    for song in songs.from_args(args):
        m = song_map.make(song, args.redo)
        out, log = song_map.folder(song), {"stem_set": song.stems, "map": song_map.text(m), "tidied": m.data["tidied"], "parts": {}}
        chords = harmony.named(song, m, args.redo)
        names, detailed = harmony.marks(chords), harmony.marks(chords, detailed=True)
        for group in wanted:
            for old in [*out.glob(f"{group}.musicxml"), *out.glob(f"{group}_*.musicxml")]:
                old.unlink()
            for name, part, counts, full in PARTS[group](*([song, m, chords] if group == "chords" else [song, m])):
                named = name in NAMED or (group == "other" and not part.kit)
                log["parts"][name] = counts | {"full": bool(full)} | ({"detailed": True} if named else {})
                for p, file in ((part, name), (full, name + "_full")):
                    if p:
                        if m.data["swing"]["swing"]:
                            p.words.insert(0, (0, "Swing 16ths"))
                        if named:                             # the simple names, and a copy with the detailed ones (the app's "Detailed chord names")
                            p.harmony = in_key(names, p.shift)
                            musicxml.write(p, m, out / f"{file}.musicxml", song.name)
                            p.harmony = in_key(detailed, p.shift)
                            musicxml.write(p, m, out / f"{file}_detailed.musicxml", song.name)
                        else:
                            musicxml.write(p, m, out / f"{file}.musicxml", song.name)
        (out / "timing.json").write_text(json.dumps(timing(m)))
        (out / "score_log.json").write_text(json.dumps(log, indent=1))
        print(f"{song.name}: {log['map']}\n  " + ", ".join(f"{k} {v['written']} of {v['notes']}" for k, v in log["parts"].items()), flush=True)


if __name__ == "__main__":
    main()
