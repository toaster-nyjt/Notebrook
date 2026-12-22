"""Lyrics, only when asked for: a text (found or pasted), or Auto transcribe -> every line, word and syllable timed on the song.

    python -m pipeline.lyrics results/<folder> --text lyrics.txt [--source tags|lrclib|pasted] [--lrclib-id N] [--stems aux] [--out NAME]
    python -m pipeline.lyrics results/<folder> --transcribe [--stems aux] [--out NAME]
    -> lyrics/lyrics.json (with --out: lyrics/<NAME>/)

The lyrics belong to the song, not to a stem set: made once, from the vocal stem of the stem set given (the one in use), and kept when the other is used.
  1. Auto transcribe only: Qwen3-ASR-1.7B on the vocal stem, in pieces of up to 30 s (transcribe.py, in .venv-lyrics); each piece's text split into lines at its sentence ends.
  2. The text tidied (tidy.py): the same rules for every source.
  3. The language (language.py): identified from the lyrics by Echora Kara's own rule among the languages on its model card; a song that misses its rule takes its leading language
     if that is one of them; else none (Latin words are then matched by their letters, not their sound).
  4. Echora Kara 700M-MuQ (third_party/echora-kara, in .venv-echora) times the whole song on the vocal stem in that language, with its model card's settings. Lines in parentheses are backing vocals, decoded on their own; words in parentheses inside a line too.
  5. Its syllables are joined back into the words of each line: a word takes the syllables that spell it. A word without letters ("&", "****") gets no time of its own.
Times are seconds from the start of the song. A song whose vocal stem is empty ("no instrument") has no lyrics to time.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from pipeline import flags
from pipeline import song as songs
from pipeline.lyrics.tidy import tidy
from pipeline.song import MODELS, ROOT, THIRD_PARTY

ECHORA = THIRD_PARTY / "echora-kara"
ECHORA_MODEL = MODELS / "lyrics" / "echora-kara-700m-muq"
MUQ = MODELS / "lyrics" / "MuQ-large-msd-iter"
LANGUAGES = "en,de,fr,es,ja,ko,zh"                       # the languages on Echora Kara's model card
SETTINGS = ["--model", "yohane", "--fusion", "on", "--label_rules", "v3-sung", "--head_correct", "0", "--tail_correct", "0", "--timing_offset_ms", "0",
            "--min_token_ms", "100", "--min_letter_ms", "40", "--duration_pace_ratio", "0.9", "--vocal_activity_weight", "2.0",
            "--exact_frame_clock", "--blank_free_tokens", "--background_decoding", "--inline_backing"]
ENV = {"ECHORA_KARA_TEXT_BONUS": "0.4", "ECHORA_KARA_IN_LINE_GAP_COST": "0.2"}
SOURCES = ("tags", "lrclib", "pasted")


def echora_env() -> dict:
    res, espeak = ECHORA / "resources", ECHORA / "resources" / "espeak" / "img" / "eSpeak NG"
    return dict(os.environ, **ENV, ECHORA_KARA_LID_MODEL=str(res / "lid.176.ftz"), NLTK_DATA=str(res / "nltk_data"),
                PHONEMIZER_ESPEAK_LIBRARY=str(espeak / "libespeak-ng.dll"), ESPEAK_DATA_PATH=str(espeak / "espeak-ng-data"), PYTHONIOENCODING="utf-8")


def transcript_lines(pieces: list[dict]) -> str:
    """Qwen3-ASR's pieces as lyrics lines: each piece split at its sentence ends."""
    lines = []
    for p in pieces:
        lines += [x.strip() for x in re.split(r"(?<=[.!?])\s+", p["text"]) if x.strip()]
    return "\n".join(lines) + "\n"


def letters(text: str) -> str:
    return re.sub(r"[^\w]", "", text.lower())


def words_of(line: dict, background: bool) -> tuple[list[dict], int]:
    """A line of Echora Kara's alignment -> its words with their syllables, and how many syllables were left over (0 when every word found its own)."""
    toks = [t for t in line.get("tokens", []) if t.get("text")]
    out, k, depth = [], 0, 0
    for w in line["text"].split():
        inside = depth > 0 or w.startswith(("(", "（"))
        depth = max(0, depth + w.count("(") + w.count("（") - w.count(")") - w.count("）"))
        need, got, syl = letters(w), "", []
        while need and k < len(toks) and len(got) < len(need):
            t = toks[k]
            syl.append({"text": t["text"], "start": round(t["start_ms"] / 1000, 3), "end": round(t["end_ms"] / 1000, 3)})
            got += letters(t["text"])
            k += 1
        out.append({"text": w, "start": syl[0]["start"] if syl else None, "end": syl[-1]["end"] if syl else None, "backing": background or inside, "syllables": syl})
    return out, len(toks) - k


def language(work: Path) -> dict:
    """{language, how (identified, leading, none), shares, sure} for the lines in work/i.txt."""
    r = subprocess.run([str(ROOT / ".venv-echora" / "Scripts" / "python.exe"), "-m", "pipeline.lyrics.language", str(work / "i.txt"), LANGUAGES],
                       env=echora_env(), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if r.returncode:
        raise SystemExit(f"finding the language failed: {r.stderr.strip()[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def align(vocals: Path, lines: list[str], work: Path) -> tuple[dict, dict, float]:
    """The language, then Echora Kara on the whole song -> (its alignment document, the language found, seconds)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "i.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lang = language(work)
    exe = ROOT / ".venv-echora" / "Scripts" / "echora-kara-align.exe"
    cmd = [str(exe), "--path_io", str(work), "--input_audio", str(vocals), "--input_text", "i.txt", "--hf_model_path", str(ECHORA_MODEL), "--fusion_model", str(MUQ),
           "--lang", lang["language"] or "auto", *SETTINGS]
    t = time.perf_counter()
    r = subprocess.run(cmd, env=echora_env(), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    (work / "run.log").write_text(r.stdout + r.stderr, encoding="utf-8")
    if r.returncode:
        raise SystemExit(f"Echora Kara failed: {(r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else r.returncode}")
    return json.loads((work / "o.alignment.json").read_text(encoding="utf-8")), lang, time.perf_counter() - t


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("song", help="results folder (path or name) or song name")
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--text", type=Path, help="the lyrics as a text file (UTF-8), one sung line per line")
    which.add_argument("--transcribe", action="store_true", help="Auto transcribe: Qwen3-ASR writes the lyrics from the vocal stem first")
    ap.add_argument("--source", choices=SOURCES, default="pasted", help="where --text came from (kept in lyrics.json)")
    ap.add_argument("--lrclib-id", type=int, help="the LRCLIB entry --text came from (kept in lyrics.json)")
    ap.add_argument("--stems", choices=list(songs.STEM_SETS), default="default", help="the stem set in use: its vocal stem is timed")
    ap.add_argument("--out", help="write to lyrics/<OUT>/ instead, to try a change beside the real file")
    args = ap.parse_args()
    song = songs.Song(args.song, args.stems)
    vocals = song.stem("vocals")
    if not vocals.exists():
        raise SystemExit(f"{song.name}: {vocals.relative_to(song.folder)} is missing")
    if flags.of(song, "vocals")["no_instrument"]:
        raise SystemExit(f"{song.name}: no vocals were heard (the vocal stem is empty): no lyrics to time")
    out = song.folder / "lyrics" / (args.out or "")
    raw = out / "raw"
    if raw.exists():
        shutil.rmtree(raw)                                 # a new text replaces the old one entirely
    raw.mkdir(parents=True)
    began, log = time.perf_counter(), {"stems": args.stems, "vocal_stem": str(vocals.relative_to(song.folder))}

    if args.transcribe:
        source = "transcribed"
        r = subprocess.run([str(ROOT / ".venv-lyrics" / "Scripts" / "python.exe"), "-m", "pipeline.lyrics.transcribe", str(vocals), str(raw / "transcript.json")], cwd=ROOT, check=False)
        if r.returncode:
            raise SystemExit("Qwen3-ASR failed")
        asr = json.loads((raw / "transcript.json").read_text(encoding="utf-8"))
        text = transcript_lines(asr["pieces"])
        log["transcribe"] = {"model": asr["model"], "seconds": asr["seconds"], "pieces": len(asr["pieces"])}
    else:
        source, text = args.source, args.text.read_text(encoding="utf-8-sig")
    (raw / "given.txt").write_text(text, encoding="utf-8")
    lines, verses, tidied = tidy(text)
    log["tidied"] = tidied
    if not lines:
        raise SystemExit(f"{song.name}: nothing left to time in the lyrics given")

    doc, lang, seconds = align(vocals, lines, raw / "echora")
    diag = doc.get("diagnostics", {})
    found, spare = [], 0
    for line in doc["alignment"]["lines"]:
        background = line.get("voice") == "background"
        words, left = words_of(line, background)
        spare += left
        found.append({"text": line["text"], "start": round(line["start_ms"] / 1000, 3) if line.get("start_ms") is not None else None,
                      "end": round(line["end_ms"] / 1000, 3) if line.get("end_ms") is not None else None,
                      "backing": background, "verse": line.get("source_index") in verses, "words": words})
    all_words = [w for ln in found for w in ln["words"]]
    untimed = [w["text"] for w in all_words if w["start"] is None]
    result = {"version": 1, "source": source, **({"lrclib_id": args.lrclib_id} if args.lrclib_id else {}), "stems": args.stems, "language": lang["language"], "language_how": lang["how"], "lines": found}
    log.update({"language": lang, "echora": {"seconds": round(seconds, 1), "language": diag.get("normalization_language"),
                           "mean_ctc_score": diag.get("mean_ctc_score"), "settings": SETTINGS, "env": ENV},
                "lines": len(found), "words": len(all_words), "untimed_words": untimed, "syllables_left_over": spare, "seconds": round(time.perf_counter() - began, 1)})
    (out / "lyrics_log.json").write_text(json.dumps(log, indent=1, ensure_ascii=False), encoding="utf-8")
    part = out / "lyrics.json.part"
    part.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(part, out / "lyrics.json")
    removed = sum(1 for e in tidied if e["removed"])
    print(f"{song.name}: lyrics ({source}): {len(found)} lines, {len(all_words)} words, {len(untimed)} without a time of their own; language "
          f"{lang['language'] or 'none'} ({lang['how']}); {removed} lines removed by the tidying; "
          f"Echora Kara {seconds:.0f} s, all {time.perf_counter() - began:.0f} s" + (f"; CHECK: {spare} syllables not joined to a word" if spare else ""), flush=True)


if __name__ == "__main__":
    main()
