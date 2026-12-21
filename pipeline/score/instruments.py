"""How every instrument the transcription can name is written: what its player expects to read.

LAYOUTS: name -> (kind, written pitch - sounding pitch in semitones, clef).
  kind "keys": one or two staves, by range; "line": one note at a time (winds, brass); "two": up to two notes (bowed strings); "many": chords on one staff; "hits": one line, no pitch.
"""
TREBLE, BASS, ALTO, TREBLE_8 = ("G", 2), ("F", 4), ("C", 3), ("G", 2, -1)
LAYOUTS = {
    **dict.fromkeys(("piano", "acoustic piano", "electric piano", "harpsichord", "clavinet", "harp", "marimba", "organ", "church organ", "reed organ", "accordion",
                     "string ensemble", "synth strings", "voice", "synth voice", "brass section", "synth brass", "synth lead", "synth pad", "synth fx", "orchestra hit", "koto",
                     "dulcimer"), ("keys", 0, None)),
    "celesta": ("keys", -12, None), "vibraphone": ("many", 0, TREBLE), "glockenspiel": ("many", -24, TREBLE), "music box": ("many", -12, TREBLE), "xylophone": ("many", -12, TREBLE),
    "tubular bells": ("many", 0, TREBLE), "kalimba": ("many", 0, TREBLE), "tinkle bell": ("many", -12, TREBLE), "steel drums": ("many", 0, TREBLE),
    "harmonica": ("many", 0, TREBLE), "sitar": ("many", 0, TREBLE), "banjo": ("many", 12, TREBLE), "shamisen": ("many", 0, TREBLE),
    "acoustic guitar": ("many", 12, TREBLE), "electric guitar": ("many", 12, TREBLE), "synth bass": ("line", 12, BASS), "electric bass": ("line", 12, BASS), "double bass": ("line", 12, BASS),
    "violin": ("two", 0, TREBLE), "viola": ("two", 0, ALTO), "cello": ("two", 0, BASS),
    "trumpet": ("line", 2, TREBLE), "trombone": ("line", 0, BASS), "tuba": ("line", 0, BASS), "french horn": ("line", 7, TREBLE),
    "soprano sax": ("line", 2, TREBLE), "alto sax": ("line", 9, TREBLE), "tenor sax": ("line", 14, TREBLE), "baritone sax": ("line", 21, TREBLE),
    "oboe": ("line", 0, TREBLE), "english horn": ("line", 7, TREBLE), "bassoon": ("line", 0, BASS), "clarinet": ("line", 2, TREBLE), "bagpipe": ("line", 0, TREBLE), "shanai": ("line", 0, TREBLE),
    "piccolo": ("line", -12, TREBLE), **dict.fromkeys(("flute", "pan flute", "blown bottle", "shakuhachi", "whistle", "ocarina"), ("line", 0, TREBLE)), "recorder": ("line", -12, TREBLE),
    "timpani": ("line", 0, BASS),
    **dict.fromkeys(("agogo", "woodblock", "taiko", "melodic tom", "synth drum", "reverse cymbal", "sound effect"), ("hits", 0, None)),
}
IN = {2: " in B♭", 14: " in B♭", 9: " in E♭", 21: " in E♭", 7: " in F"}                        # a transposing instrument's name says its key


def of(label: str) -> tuple:
    return LAYOUTS.get(label, ("keys", 0, None))


def title(label: str) -> str:
    kind, shift, _ = of(label)
    return label[0].upper() + label[1:] + (IN.get(shift, "") if kind == "line" and "bass" not in label else "")


def short(label: str) -> str:
    """French horn -> F. horn."""
    first, *rest = label.split(" ")
    return (first[0].upper() + ". " + " ".join(rest)) if rest else label.capitalize()
