"""Vocal step 3: MuScriptor ("voice") on the lead and the backing -> midi/vocals_raw/. Retuned as every instrument; no clean-up here.

Lead     Skipped chunks are opened when the end chance is 70% or less. In a song with rap every sung stretch is transcribed as its own clip, because rap can start a
         false repeated chord that runs on into the singing: the learned method's clips_s, or what lies outside the fixed rule's regions (3 s or more, with 1 s of voice).
Backing  Transcribed whole. Skipped chunks are opened at 60% or less, and only if at least half the chunk lies in reopen_s (backing.py). Each is transcribed again as a
         clip, from one chunk before it (which notes are still sounding) to one after it (how long its last notes go on), and only its own notes are taken: opened
         in the whole backing, a chunk changes the ones after it. Neighbouring skipped chunks share a clip.
Likely bad split: both parts have the same input, the whole vocal stem. The backing is then the same notes without any chunk opened;
if the lead had none opened, its notes are used and nothing is transcribed twice.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import soundfile as sf

from pipeline import notes, tempo, timing_check, tuning
from pipeline.muscriptor_run import CHUNK_S, Take, Transcriber
from pipeline.vocals import backing, rap
from pipeline.vocals.split import plan

LEAD_LIMIT, BACKING_LIMIT = 0.7, 0.6
MIN_SECTION_S, MIN_SECTION_VOICE_S = 3, 1
PROGRAM = 53                                                  # GM "Voice Oohs"


def sung_sections(wav, blocked) -> list:
    voice, dur = rap.voice_spans(wav)
    cuts = [0.0] + [x for r in blocked for x in r] + [dur]
    return [(a, b) for a, b in zip(cuts[0::2], cuts[1::2])
            if b - a >= MIN_SECTION_S and any(min(b, y) - max(a, x) >= MIN_SECTION_VOICE_S for x, y in voice)]


def lead_takes(x, sr, wav, found, t) -> tuple[list | None, list[Take]]:
    """(the sung stretches, or None for the whole lead; a take for each)."""
    if "clips_s" not in found and not found["blocked_s"]:
        return None, [Take(x, t, ["voice"], LEAD_LIMIT)]
    sections = found["clips_s"] if "clips_s" in found else sung_sections(wav, found["blocked_s"])
    return sections, [Take(x[int(a * sr):int(b * sr)], t, ["voice"], LEAD_LIMIT) for a, b in sections]


def lead_notes(sections, takes, found, bar) -> tuple[list, dict]:
    if sections is None:
        return takes[0].notes, {"chunks": takes[0].chunk_log(bar)}
    learned, out, chunks = "clips_s" in found, [], []
    for (a, b), take in zip(sections, takes):
        chunks += take.chunk_log(bar, a)
        for s, e, *rest in take.notes:
            if s + a < b - (.02 if learned else 0):
                out.append((max(a, s + a) if learned else s + a, min(e + a, b), *rest))
    return out, {"sections_s": sections, "chunks": chunks}


def backing_notes(model, whole: Take, bar, reopen) -> tuple[list, dict]:
    """whole: the backing, transcribed. reopen: spans where a chunk may be opened; None = nowhere (bad split)."""
    x, t, base = whole.x, whole.tuning, whole.notes
    chunks, length = whole.chunk_log(bar), CHUNK_S * t.K

    def allowed(chunk):
        a, b = chunk * length, (chunk + 1) * length
        return sum(max(0.0, min(b, y) - max(a, x)) for x, y in reopen) >= (b - a) / 2
    opened = [] if reopen is None else [c["chunk"] for c in chunks if c["empty"] and c["p_end"] <= BACKING_LIMIT and allowed(c["chunk"])]
    if not opened:
        return base, {"chunks": chunks}
    window = lambda n: next(((c * length, (c + 1) * length) for c in opened if c * length <= n[0] < (c + 1) * length), None)
    step, filled, groups, clips = int(CHUNK_S * t.declared_sr), [], [], []                   # step: a chunk in samples, so clips start on MuScriptor's own edges
    for c in opened:
        if groups and c == groups[-1][1] + 1:
            groups[-1][1] = c
        else:
            groups.append([c, c])
    for first, last in groups:
        start = max(0, first - 1)
        clips.append((start, Take(x[start * step:(last + 2) * step], t, ["voice"], BACKING_LIMIT, lambda c, a=first - start, b=last - start: a <= c <= b)))
    model([clip for _, clip in clips])
    for start, clip in clips:
        shifted = [(n[0] + start * length, n[1] + start * length, *n[2:]) for n in clip.notes]
        filled += [(n[0], min(n[1], window(n)[1]), *n[2:]) for n in shifted if window(n)]
    return sorted([n for n in base if not window(n)] + filled), {"chunks": chunks, "filled_bars": [round(1 + c * length / bar, 2) for c in opened]}


def run(song, model: Transcriber):
    p, t, us, bar = plan(song), tuning.measure(song), tempo.tempo_us(song), tempo.bar_s(song)
    out = song.out_dir / "vocals_raw"
    out.mkdir(parents=True, exist_ok=True)
    log = {"stem_set": song.stems, **{k: p[k] for k in ("vocal_flag", "backing_flag", "bad_split", "bad_split_db")}, **t.log(), "tempo_us": us, "parts": {}}
    parts, found = p["parts"], rap.load(song)
    audio = {part: sf.read(info["wav"], dtype="float32", always_2d=True) for part, info in parts.items()}
    sections, takes = lead_takes(*audio["lead"], parts["lead"]["wav"], found, t)
    whole = Take(audio["backing"][0], t, ["voice"]) if "backing" in parts else None
    model([whole] * bool(whole and not p["bad_split"]) + takes)                             # the longest first; the order changes nothing
    made = {"lead": lead_notes(sections, takes, found, bar)}
    if whole and p["bad_split"] and sections is None and not any(c["opened"] for c in made["lead"][1]["chunks"]):
        made["backing"] = made["lead"]
    elif whole:
        if p["bad_split"]:
            model([whole])
        made["backing"] = backing_notes(model, whole, bar, None if p["bad_split"] else backing.load(song)["reopen_s"])
    with ThreadPoolExecutor(2) as ex:
        lags = {part: ex.submit(timing_check.lag, parts[part]["wav"], [n[0] for n in ns]) for part, (ns, _) in made.items()}
    for part, (ns, how) in made.items():
        ns, lag, info = [n[:4] + (PROGRAM, False) for n in ns], lags[part].result(), parts[part]
        notes.write(ns, out / f"vocals_muscriptor_{part}.mid", us, {(PROGRAM, False): f"{part} vocals (MuScriptor)"})
        log["parts"][part] = {"input": info["wav"].name, "flags": info["flags"], "notes": len(ns), "timing": lag, **how}
        print(f"{song.name}: {part}: {len(ns)} raw notes; timing {timing_check.text(lag)}", flush=True)
    (out / "vocals_muscriptor_log.json").write_text(json.dumps(log, indent=1))
