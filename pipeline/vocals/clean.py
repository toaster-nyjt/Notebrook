"""Vocal step 4: the user's clean-up rules, in this order -> midi/vocals/. Gaps are in sixteenths at the song's tempo.

  0   glitch chord    12 notes or more starting within 30 ms: all deleted;
  0b  held chord      3 notes or more starting within 30 ms that each last 10 s or more: deleted (MuScriptor got stuck on them);
  1   repeats         the same pitch 7 times or more, evenly (each gap within 0.35 of the first), under 3.5 apart: all but the first deleted. A shorter run of 3 or more whose
                      notes all start with deleted ones goes too (the rest of a repeated chord);
  2   alternating     two pitches taking turns, each 4 times or more, evenly, under 6.5 apart: all deleted;
  2b  slow repeats    the same pitch 9 times or more, evenly, under 4.5 apart: all deleted;
  3   silence gate    on the part's own input, and nothing after the audio's end; notes it shortens to under 60 ms go;
  4   lead: notes starting in rap go, held ones stop there. Backing: notes starting where nothing is sung go;
  5   duplicates and bursts merged, as for every instrument;
  6   lead: one note at a time. Of notes starting within 30 ms the highest stays; a new note cuts the old one short;
  7   backing: notes that are also in the finished lead go (same pitch, start and end within 2 ms).
The numbers were set by ear, on marked spots in 12 songs (some of them fast even repeats of one note, which are real and must stay).
"""
import json

import numpy as np
import soundfile as sf

from pipeline import notes, silence_gate, tempo
from pipeline.vocals import backing, rap
from pipeline.vocals.split import plan
from pipeline.vocals.transcribe import PROGRAM

TOGETHER_S = 0.03
MAX_CHORD = 12
HELD_NOTES, HELD_S = 3, 10.0
MIN_RUN, MAX_GAP, EVEN, CHORD_RUN = 7, 3.5, 0.35, 3
MIN_ALT, MAX_ALT_GAP = 4, 6.5
MIN_SLOW, SLOW_GAP = 9, 4.5
STUB_S = 0.06
SAME_NOTE_S = 0.002


def runs_of(ns, limit, u) -> list:
    """Evenly spaced same-pitch runs, as lists of note numbers. u = a sixteenth in seconds."""
    by, out = {}, []
    for i in sorted(range(len(ns)), key=lambda i: ns[i][0]):
        by.setdefault(ns[i][2], []).append(i)
    for ix in by.values():
        cur = [ix[0]]
        for i in ix[1:]:
            gap = (ns[i][0] - ns[cur[-1]][0]) / u
            first = (ns[cur[1]][0] - ns[cur[0]][0]) / u if len(cur) > 1 else gap
            if gap < limit and abs(gap - first) <= EVEN:
                cur.append(i)
            else:
                out.append(cur)
                cur = [cur[-1], i] if gap < limit else [i]
        out.append(cur)
    return out


def repeats(ns, u) -> set:
    runs = runs_of(ns, MAX_GAP, u)
    dead = {i for r in runs if len(r) >= MIN_RUN for i in r[1:]}
    at = np.array(sorted(ns[i][0] for i in dead))
    for r in runs:
        if CHORD_RUN <= len(r) < MIN_RUN and len(at) and all(np.abs(at - ns[i][0]).min() <= TOGETHER_S for i in r):
            dead |= set(r)
    return dead


def without_held_chords(ns) -> list:
    at = np.array([n[0] for n in ns if n[1] - n[0] >= HELD_S])
    return [n for n in ns if n[1] - n[0] < HELD_S or (np.abs(at - n[0]) <= TOGETHER_S).sum() < HELD_NOTES]


def alternating(ns, u) -> set:
    runs, dead = [r for r in runs_of(ns, MAX_ALT_GAP, u) if len(r) >= MIN_ALT], set()
    for k, a in enumerate(runs):
        for b in runs[k + 1:]:
            if ns[a[0]][2] == ns[b[0]][2]:
                continue
            lo = max(ns[a[0]][0], ns[b[0]][0]) - MAX_ALT_GAP * u / 2
            hi = min(ns[a[-1]][0], ns[b[-1]][0]) + MAX_ALT_GAP * u / 2
            seq = [s for s in sorted([(ns[i][0], 0, i) for i in a] + [(ns[i][0], 1, i) for i in b]) if lo <= s[0] <= hi]
            if len(seq) >= 2 * MIN_ALT and all(x[1] != y[1] for x, y in zip(seq, seq[1:])) and np.ptp(np.diff([s[0] for s in seq]) / u) <= 2 * EVEN:
                dead |= {s[2] for s in seq}
    return dead


def one_at_a_time(ns) -> list:
    groups = []
    for n in sorted(ns):
        if groups and n[0] - groups[-1][0][0] <= TOGETHER_S:
            groups[-1].append(n)
        else:
            groups.append([n])
    top = [max(g, key=lambda n: n[2]) for g in groups]
    return [(n[0], min(n[1], top[i + 1][0]) if i + 1 < len(top) else n[1]) + tuple(n[2:]) for i, n in enumerate(top)]


def without_rap(ns, blocked) -> list:
    out = []
    for n in ns:
        if not any(a <= n[0] < b for a, b in blocked):
            e = min([n[1]] + [a for a, _ in blocked if n[0] < a < n[1]])
            if e - n[0] >= STUB_S or e == n[1]:
                out.append((n[0], e) + tuple(n[2:]))
    return out


def not_in_lead(ns, lead) -> list:
    return [n for n in ns if not any(m[2] == n[2] and abs(m[0] - n[0]) <= SAME_NOTE_S and abs(m[1] - n[1]) <= SAME_NOTE_S for m in lead)]


def clean(raw, wav, tempo_us, blocked=None, sung=None) -> tuple[list, dict]:
    """Rules 0-6. blocked: the rap regions, for a lead; sung: the sections with singing, for a backing."""
    u, is_lead, raw = tempo_us / 4e6, blocked is not None, sorted(raw)
    at = np.array([n[0] for n in raw])
    small = [n for n in raw if (np.abs(at - n[0]) <= TOGETHER_S).sum() < MAX_CHORD]
    ns = without_held_chords(small)
    rep, alt = repeats(ns, u), alternating(ns, u)
    left = [n for i, n in enumerate(ns) if i not in rep | alt]
    slow = {i for r in runs_of(left, SLOW_GAP, u) if len(r) >= MIN_SLOW for i in r}
    left = [n for i, n in enumerate(left) if i not in slow]
    regions = silence_gate.silent_regions(wav)[0] + [(sf.info(str(wav)).duration - 0.05, 1e9)]
    gated, _, stopped = silence_gate.gate(left, regions)
    stubs = {(n[0], n[2]) for n, e in stopped if e - n[0] < STUB_S}
    gated = [n for n in gated if (n[0], n[2]) not in stubs]
    voiced = without_rap(gated, blocked) if is_lead else [n for n in gated if any(a <= n[0] < b for a, b in sung)]
    merged = notes.merge_repeats(voiced, tempo_us)[0]
    out = one_at_a_time(merged) if is_lead else merged
    return out, {"raw": len(raw), "glitch_chords": len(raw) - len(small), "held_chords": len(small) - len(ns), "repeats": len(rep - alt), "alternating": len(alt),
                 "slow_repeats": len(slow), "silence": len(left) - len(gated), "rap" if is_lead else "not_sung": len(gated) - len(voiced), "merged": len(voiced) - len(merged),
                 "one_at_a_time": len(merged) - len(out), "notes": len(out)}


def clean_song(song, raw_dir) -> tuple[dict, dict, dict]:
    """({part: clean notes}, {part: counts}, the plan), from raw_dir's MuScriptor files; nothing is written."""
    p, us, out, counts = plan(song), tempo.tempo_us(song), {}, {}
    for part, info in p["parts"].items():
        raw = notes.read(raw_dir / f"vocals_muscriptor_{part}.mid")[0]
        out[part], counts[part] = clean(raw, info["wav"], us, **({"blocked": rap.load(song)["blocked_s"]} if part == "lead" else {"sung": backing.load(song)["keep_s"]}))
    return out, counts, p


def run(song):
    raw, out, us = song.made("vocals_raw/vocals_muscriptor_lead.mid").parent, song.out_dir / "vocals", tempo.tempo_us(song)
    out.mkdir(parents=True, exist_ok=True)
    done, counts, p = clean_song(song, raw)
    for part, ns in done.items():
        names = {(PROGRAM, False): f"{part} vocals (MuScriptor)"}
        back = notes.write(ns, out / f"vocals_{part}.mid", us, names)
        if part == "lead":
            lead = back
            assert all(a[1] <= b[0] + 0.002 for a, b in zip(sorted(back), sorted(back)[1:])), f"{song.name}: lead has notes at the same time"
        else:                                                  # compared as written, so both sides are rounded the same way
            own = not_in_lead(sorted(back), lead)
            counts[part].update(in_lead=len(back) - len(own), notes=len(own))
            notes.write(own, out / f"vocals_{part}.mid", us, names)
        print(f"{song.name}: {part}: {counts[part]['notes']} notes of {counts[part]['raw']}", flush=True)
    (out / "clean_log.json").write_text(json.dumps({"flags": {k: v["flags"] for k, v in p["parts"].items()}, "bad_split": p["bad_split"], "parts": counts}, indent=1))
