"""What the practice screen shows about a finished song, read from its folder: the parts and their flags, where each plays, the sheets, the notes, the downloads.

Nothing here changes a file. Bars are the sheet's (song_map.json: bar 1 is the first full bar), not the DAW's.
"""
import json
from pathlib import Path

import pretty_midi

from pipeline.score import instruments
from pipeline.song import Song

PARTS = ("vocals", "drums", "bass", "guitar", "piano", "other")
NAMES = {"vocals": "Vocals", "drums": "Drums", "bass": "Bass", "guitar": "Guitar", "piano": "Piano", "other": "Others"}
SPILL = "This may only be sound spilling over from other instruments."
MAJOR = {-7: "C♭", -6: "G♭", -5: "D♭", -4: "A♭", -3: "E♭", -2: "B♭", -1: "F", 0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F♯", 7: "C♯"}
MINOR = {-7: "A♭", -6: "E♭", -5: "B♭", -4: "F", -3: "C", -2: "G", -1: "D", 0: "A", 1: "E", 2: "B", 3: "F♯", 4: "C♯", 5: "G♯", 6: "D♯", 7: "A♯"}
JOIN_BARS = 2               # "plays in": rests of up to this many bars inside a passage don't split it
DRUMS = {"kick": (35, 36), "snare": (37, 38, 40), "toms": (41, 43, 45, 47, 48, 50), "hi-hat": (42, 44, 46), "ride": (51, 53, 59), "crash": (49, 52, 55, 57)}


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _notes(p: Path) -> dict:
    """{track name: [[start, end, pitch], ...]} in seconds."""
    if not p.exists():
        return {}
    return {i.name: [[round(n.start, 3), round(n.end, 3), n.pitch] for n in sorted(i.notes, key=lambda n: (n.start, n.pitch))] for i in pretty_midi.PrettyMIDI(str(p)).instruments}


def key_name(fifths: int, heard: str) -> str:
    """The key as the sheet writes it: 'C#:major' with 5 flats is D♭ major."""
    minor = heard.split(":")[-1].startswith("min")
    return (MINOR if minor else MAJOR).get(fifths, "C") + (" minor" if minor else " major")


class Facts:
    def __init__(self, song: Song, seconds: float):
        self.song, self.seconds = song, seconds
        out, self.score = song.out_dir, song.out_dir / "score"
        m = _json(self.score / "song_map.json") or {"bars": [], "points": [], "keys": []}
        self.bars = [[round(b["start"], 4), b["number"], b["beats"], b["unit"]] for b in m["bars"]]
        self.points = [[round(t, 4), q] for t, q in m["points"]]
        self.keys = [[k["bar"], key_name(k["fifths"], k["heard"])] for k in m["keys"]]
        self.tempo = _json(song.midi / "tempo.json") or {}
        self.flags = (_json(out / "stem_flags.json") or {}).get("stems", {})
        self.vocal = _json(out / "vocals" / "clean_log.json") or {"flags": {"lead": [], "backing": []}, "bad_split": False, "parts": {}}
        self.score_log = (_json(self.score / "score_log.json") or {}).get("parts", {})
        drums = _json(out / "drums_log.json") or _json(song.midi / "drums_log.json") or {}
        self.drum_log = drums
        self.spare_part = "lead" if self.vocal.get("bad_split") else "backing"        # one GAME spare per song: the lead on a bad split, else the backing
        self.midi = {"drums": song.midi / drums.get("file", "drums_boost_c.mid"), "bass": out / "bass_muscriptor_stem_clean.mid", "guitar": out / "guitar_muscriptor_clean.mid",
                     "piano": out / "piano_muscriptor_clean.mid", "other": out / "other_dettato.mid", "lead": out / "vocals" / "vocals_lead.mid", "backing": out / "vocals" / "vocals_backing.mid",
                     "spare": out / "vocals" / f"vocals_{self.spare_part}_aux_game_medium.mid"}
        self.notes = {}
        for k, p in self.midi.items():
            tracks = _notes(p)
            if k == "other":
                for name, ns in tracks.items():
                    self.notes["other:" + name.removesuffix(" (dettato)")] = ns
            else:
                self.notes[k] = [n for ns in tracks.values() for n in ns]
        self.rap = (_json(out / "rap_regions.json") or {}).get("rap_s", [])

    # -- bars -------------------------------------------------------------------------------------------------------------------------------------------------
    def _bar_spans(self):
        starts = [b[0] for b in self.bars]
        return [(s, starts[i + 1] if i + 1 < len(starts) else self.seconds, self.bars[i][1]) for i, s in enumerate(starts)]

    def plays(self, spans: list, half: bool = False) -> str:
        """'the whole song' or 'bars 3–40, 45–98' for stretches of time [[a, b], ...] in seconds. half: only bars these fill at least half of, no rests joined (rap: the bars
        the sheet hatches)."""
        bars = self._bar_spans()
        if half:
            hit = sorted(n for s, e, n in bars if sum(max(0.0, min(e, b) - max(s, a)) for a, b in spans) >= (e - s) / 2)
        else:
            hit = sorted({n for a, b in spans for s, e, n in bars if min(b, e) - max(a, s) > 0.05 or (s <= a < e)})
        if not hit:
            return ""
        out = []
        for n in hit:
            if out and n - out[-1][1] <= (1 if half else JOIN_BARS + 1):
                out[-1][1] = n
            else:
                out.append([n, n])
        first, last = bars[0][2], bars[-1][2]
        if len(out) == 1 and out[0][0] <= first + JOIN_BARS and out[0][1] >= last - JOIN_BARS:
            return "the whole song"
        return ("bar " if len(out) == 1 and out[0][0] == out[0][1] else "bars ") + ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in out)

    # -- the parts --------------------------------------------------------------------------------------------------------------------------------------------
    def _sheet(self, name: str):
        return name if (self.score / f"{name}.musicxml").exists() else None

    def _detailed(self, name: str) -> dict:
        """The same sheets with the chords' detailed names (written for the parts that have chord names over them), for "Detailed chord names"."""
        d, f = self._sheet(name + "_detailed"), self._sheet(name + "_full_detailed")
        return {"dsheet": d, "dfull": f} if d else {}

    def _full(self, name: str):
        return self._sheet(name + "_full")

    def parts(self) -> dict:
        out = {}
        for k in PARTS:
            status = self.flags.get(k, {}).get("status", "instrument")
            p = {"id": k, "name": NAMES[k], "empty": status == "no_instrument", "warns": [], "facts": [], "say": "", "sub": "", "views": [], "voices": []}
            if status == "likely_extraneous" and k != "vocals":
                p["warns"].append(SPILL)
            tuning = (self.score_log.get(k) or {}).get("tuning")
            if tuning and tuning != "standard":
                p["facts"].append(["Tuning", {"drop D": "drop D", "5 strings": "5 strings"}.get(tuning, tuning)])
            getattr(self, "_" + k)(p)
            if p["empty"]:
                p.update(sub="not heard", warns=[], facts=[], voices=[], views=[], say="")
            out[k] = p
        return out

    def _plain(self, p, key, sheet):
        notes = self.notes.get(key, [])
        if notes:
            p["facts"].insert(0, ["Plays in", self.plays([[a, b] for a, b, _ in notes])])
        p["views"] = [{"id": key, "label": p["name"], "sheet": self._sheet(sheet), "full": self._full(sheet), "notes": key, **self._detailed(sheet)}]

    def _drums(self, p):
        self._plain(p, "drums", "drums")
        heard = {kind for kind in DRUMS if any(n[2] in DRUMS[kind] for n in self.notes.get("drums", []))}
        if heard:
            p["facts"].append(["Kit", ", ".join(k for k in DRUMS if k in heard)])

    def _bass(self, p):
        self._plain(p, "bass", "bass")

    def _piano(self, p):
        self._plain(p, "piano", "piano")

    def _guitar(self, p):
        self._plain(p, "guitar", "guitar")
        if self._sheet("chords"):
            p["versions"] = [{"label": "Guitar", "sheet": self._sheet("guitar"), "full": self._full("guitar")}, {"label": "Strumming", "sheet": "chords", "full": None, "dsheet": self._sheet("chords_full")}]

    def _other(self, p):
        names = [k.split(":", 1)[1] for k in self.notes if k.startswith("other:") and self.notes[k]]
        spans = [[a, b] for k in self.notes if k.startswith("other:") for a, b, _ in self.notes[k]]
        if spans:
            p["facts"].append(["Plays in", self.plays(spans)])
        if names:
            p["facts"].append(["Heard", ", ".join(names)])
            p["sub"] = ", ".join(names)
            p["say"] = "The names are a best guess: one name can stand for a whole section."
        stem = lambda n: "other_" + n.replace(" ", "_")
        p["views"] = [{"id": "other:" + n, "label": instruments.title(n), "sheet": self._sheet(stem(n)), "full": self._full(stem(n)), "notes": "other:" + n, **self._detailed(stem(n))} for n in names]

    def _vocals(self, p):
        v, flags = self.vocal, self.vocal.get("flags", {})
        lead_f, back_f = flags.get("lead", []), flags.get("backing", [])
        spill_all = any(f.startswith("likely_extraneous (vocal stem)") for f in lead_f + back_f)
        back_spill = any(f == "likely_extraneous (backing)" for f in back_f)
        bad = bool(v.get("bad_split"))
        back_empty = "backing" not in v.get("parts", {})                 # the vocal step writes no backing part when none was heard
        if spill_all:
            p["warns"].append("The vocals may only be sound spilling over from other instruments.")
        if back_spill and not spill_all:
            p["warns"].append("The backing may only be sound spilling over from the lead or other instruments.")
        if bad:
            p["warns"].append("The lead and the backing couldn’t be told apart, so both sheets come from all the vocals.")
        lead = self.notes.get("lead", [])
        sung = [[a, b] for a, b, _ in lead]
        if sung:
            p["facts"].append(["Sings in", self.plays(sung)])
        if self.rap:
            p["facts"].append(["Raps in", self.plays(self.rap, half=True)])
        p["sub"] = "lead" if back_empty else "lead, backing"
        p["voices"] = [{"id": "lead", "label": "Lead"}, {"id": "backing", "label": "Backing", "note": "none heard" if back_empty else ""}]
        strip = "The vocals may only be sound spilling over from other instruments." if spill_all else \
            "The lead and the backing couldn’t be told apart, so this sheet comes from all the vocals." if bad else ""
        p["views"] = [{"id": "lead", "label": "Lead", "sheet": self._sheet("vocals_lead"), "full": None, "notes": "lead", "warn": strip, "rap": self.rap, **self._detailed("vocals_lead")}]
        spare = {"id": "spare", "label": f"{self.spare_part.capitalize()}, spare", "sheet": self._sheet(f"vocals_{self.spare_part}_spare"), "full": None, "notes": "spare", "warn": strip,
                 "track": self.spare_part} if self.notes.get("spare") else None
        if spare and bad:
            p["views"].append(spare)
        if back_empty:
            p["views"].append({"id": "backing", "label": "Backing: none heard", "off": True})
        else:
            no_notes = not self.notes.get("backing")
            back = {"id": "backing", "label": "Backing", "sheet": None if no_notes else self._sheet("vocals_backing"), "full": None, "notes": "backing",
                    "warn": strip or ("The backing may only be sound spilling over from the lead or other instruments." if back_spill else "")}
            if no_notes:
                back["blank"] = ["No sung backing notes were found.", "Ad-libs and spoken parts get no notes."]
            p["views"].append(back)
        if spare and not bad:
            p["views"].append(spare)
        if p["empty"]:
            p["views"] = []

    # -- downloads --------------------------------------------------------------------------------------------------------------------------------------------
    def files(self, part: str, kind: str, parts: dict) -> list:
        """[(path, file name)] of one part's sound, MIDI or sheets; sheets as MusicXML names without the suffix ('bass', ...)."""
        name, song = NAMES[part], self.song.name
        if kind == "sound":
            if part == "vocals":
                split = self.song.made_split()
                if not (split / "lead.wav").exists():              # nothing was split: no vocals heard
                    return [(self.song.stem_dir / "vocals.wav", f"{song} - Vocals.wav")]
                return [(split / "lead.wav", f"{song} - Lead vocals.wav"), (split / "backing.wav", f"{song} - Backing vocals.wav")]
            return [(self.song.stem_dir / f"{part}.wav", f"{song} - {name}.wav")]
        if parts[part]["empty"]:
            return []
        if kind == "midi":
            if part == "vocals":
                return [(self.midi[k], f"{song} - {k.capitalize()} vocals.mid") for k in ("lead", "backing") if self.midi[k].exists()] + \
                    ([(self.midi["spare"], f"{song} - {self.spare_part.capitalize()} vocals, spare.mid")] if self.midi["spare"].exists() else [])
            return [(self.midi[part], f"{song} - {name}.mid")] if self.midi[part].exists() else []
        out = []
        for stem in self.score_log:
            mine = stem == part or stem.startswith(part + "_") or (part == "guitar" and stem == "chords")
            if not mine:
                continue
            for file, extra in ((stem, ""), (stem + "_full", ", all notes" if stem != "chords" else ", detailed chord names")):
                if (self.score / f"{file}.musicxml").exists():
                    out.append((file, f"{song} - {self.title(stem)}{extra}"))
        return out

    def title(self, stem: str) -> str:
        if stem.startswith("other_"):
            return instruments.title(stem.removeprefix("other_").replace("_", " "))
        return {"vocals_lead": "Lead vocals", "vocals_backing": "Backing vocals", "vocals_lead_spare": "Lead vocals, spare", "vocals_backing_spare": "Backing vocals, spare",
                "chords": "Strumming"}.get(stem, NAMES.get(stem, stem))

    def summary(self) -> dict:
        return {"bars": self.bars, "points": self.points, "keys": self.keys, "bpm": self.tempo.get("bpm"), "check_by_ear": bool(self.tempo.get("check_by_ear")), "parts": self.parts()}
