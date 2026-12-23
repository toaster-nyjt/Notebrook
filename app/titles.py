"""A song's title and artist, cleaned up: for showing (the library, the top bar) and for searching lyrics. The tags, what the site said, and what a person types are kept as they are.

  shown("Anomalie feat. Masego - Memory Leaves (Lyric Video)", "Anomalie")                                        -> ("Memory Leaves", "Anomalie feat. Masego")
  shown('NATE SMITH + KINFOLK "SQUARE WHEEL (feat. KOKAYI + MICHAEL MAYO)" -- OFFICIAL VIDEO', "Nate Smith Drums", channel=True)
                                                                                                                    -> ("Square Wheel (feat. Kokayi + Michael Mayo)", "Nate Smith + Kinfolk")
  shown("ILLIT (아일릿) 'It's Me' Official MV", "HYBE LABELS", channel=True)                                         -> ("It's Me", "ILLIT (아일릿)")
  queries("Die With A Smile", "Lady Gaga, Bruno Mars")      -> [("Die With A Smile", "Lady Gaga, Bruno Mars"), ("Die With A Smile", "Lady Gaga")]

For showing a video's title: its video words go, in brackets ("(Official Video)", "[Lyric Video]", "(Clip officiel)", "(Video Oficial)") or after a dash or bar ("-- OFFICIAL VIDEO",
"| Official Music Video") or at its end ("Official MV"). Artist "Title" (double quotes), "Artist - Title" (also with a long dash), Artist 'Title' (single quotes, when there is no dash)
and "Title | Artist" (the channel's artist after the bar) become title and artist when the part named the artist is the artist, or the artist is only the uploading channel.
A channel's own words ("VEVO", "- Topic", "Official", "Music", "TV", "Drums") don't name the artist. A title ends at its first emoji. A video title written all in capitals, artist and
all, is written as a title ("HUMBLE." in "Kendrick Lamar - HUMBLE." stays).
For searching (queries; never shown): the title without "feat./ft./featuring" parts ("with" is a word of titles: "Die With A Smile"), first with the whole artist, then with the first
of a list of artists (split at , & + x feat. ft. featuring; brackets dropped; an artist written in two scripts keeps its Latin name: "aespa エスパ" -> "aespa").
Tested 2026-12-22 on 92 music video titles, 11 titles and artists as typed or as AcoustID gives them, and 8 songs through AcoustID.
"""
import re
import unicodedata

VIDEO = r"(?:official|officiel|oficial|lyric|lyrics|music video|video|videoclip|clip|audio|visuali[sz]er|hd|4k|mv)"
VIDEO_BRACKETS = re.compile(rf"\s*[\(\[][^\)\]]*\b{VIDEO}\b[^\)\]]*[\)\]]", re.IGNORECASE)
VWORD = r"(?:official|officiel|oficial|music|lyric|lyrics|video|videoclip|clip|audio|visuali[sz]er|mv|hd|4k|exclusive|the)"
VIDEO_TAIL = re.compile(rf"\s*(?:--|-|–|—|\||//)\s*(?:{VWORD}\s*)+$", re.IGNORECASE)                           # "-- OFFICIAL VIDEO", "| Official Music Video"
VIDEO_END = re.compile(r"\s+(?:(?:official|officiel|oficial)\s+)?(?:music\s+|lyric\s+)?(?:video|audio|mv|clip|videoclip)(?:\s+(?:oficial|officiel))?\s*$", re.IGNORECASE)   # "'2.0' Official MV"
DQUOTED = re.compile(r'^(?P<artist>[^"“”＂]*?)\s*["“＂](?P<title>[^"“”＂]+)["”＂]')
SQUOTED = re.compile(r"^(?P<artist>.*?)\s+['‘](?P<title>.+?)['’](?=\s|$)")                                   # the closing quote before a space: "‘It’s Me’"
DASH = re.compile(r"\s+[-–—]\s+")
EMOJI = re.compile(r"\s*[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F].*$")
CHANNEL_WORDS = re.compile(r"\s*(?:-\s*topic|vevo|official(?:\s+channel)?|music|tv|channel|drums)\s*$", re.IGNORECASE)
FEAT = re.compile(r"\s*[\(\[]?\s*\b(?:feat\.?|ft\.?|featuring)\s+[^\)\]]*[\)\]]?", re.IGNORECASE)
COMMON = {"a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of", "oh", "on", "or", "so", "to", "up", "us", "we", "ah", "ay", "ok", "all", "and", "any", "are", "bad", "big", "boy", "but", "can", "cry", "day", "did", "die", "don", "end", "far", "for", "fun", "get", "god", "got", "had", "has", "her", "him", "his", "hot", "how", "let", "lie", "low", "man", "may", "mom", "new", "not", "now", "off", "old", "one", "our", "out", "own", "put", "red", "run", "sad", "say", "see", "she", "sky", "sun", "ten", "the", "too", "top", "try", "two", "use", "war", "was", "way", "who", "why", "win", "yes", "yet", "you"}                                       # short words that aren't initialisms (BTS, MF, DNA keep their capitals)
SMALL = {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "feat.", "ft.", "vs", "vs.", "x"}


def channel_artist(name: str) -> str:
    """The artist in a channel's name: "Nate Smith Drums" -> "Nate Smith", "AdeleVEVO" -> "Adele"."""
    prev = None
    while name and name != prev:
        prev, name = name, CHANNEL_WORDS.sub("", re.sub(r"(?<=[a-z])VEVO$", "", name)).strip()
    return name


def shouted(text: str) -> bool:
    """Written all in capitals ("feat." aside): a video title's style, not the song's."""
    letters = [c for c in re.sub(r"\b(?:feat|ft)\.?", "", text, flags=re.IGNORECASE) if c.isalpha()]
    return len(letters) >= 4 and not any(c.islower() for c in letters)


def capitalised(text: str) -> str:
    """'SQUARE WHEEL (feat. KOKAYI)' -> 'Square Wheel (feat. Kokayi)'."""
    words = text.lower().split(" ")
    out = []
    for i, w in enumerate(words):
        lead = re.match(r"^\W*", w).group(0)
        core = w[len(lead):]
        bare = re.sub(r"\W", "", core)
        if 2 <= len(bare) <= 3 and bare.isalpha() and bare not in COMMON:
            out.append(lead + core.upper())                          # an initialism
        else:
            out.append(w if i and core in SMALL else lead + core[:1].upper() + core[1:])
    return " ".join(out)


def _video_words(t: str) -> str:
    return re.sub(r"\s+", " ", VIDEO_TAIL.sub("", VIDEO_BRACKETS.sub("", t))).strip()


def shown(title: str, artist: str, channel: bool = False) -> tuple[str, str]:
    """For showing. channel: the artist given is only the channel that uploaded the video."""
    t, a = (title or "").strip(), (artist or "").strip()
    guess = channel_artist(a) if channel else a
    if " | " in t:                                                 # "Title | Artist", the channel's artist after the bar
        head, tail = t.rsplit(" | ", 1)
        g, tl = re.sub(r"\W", "", guess.lower()), re.sub(r"\W", "", tail.lower())
        if g and tl and (g in tl or tl in g) and not re.fullmatch(rf"(?:{VWORD}\s*)+", tail, re.IGNORECASE):
            t, a, channel = head, tail, False
            guess = a
    t = _video_words(t)
    loud = shouted(t)                                              # the whole title in capitals, artist and all: undone
    m = DQUOTED.match(t)
    if m and (channel or not a or not m["artist"] or guess.lower() in m["artist"].lower()):
        t, a = m["title"].strip(), (m["artist"].strip() or a)                     # quoted: only the title
    elif DASH.search(t):
        head, rest = DASH.split(t, maxsplit=1)
        if channel or not a or guess.lower() in head.lower():
            t, a = rest.strip() or t, head.strip()
    else:
        m = SQUOTED.match(t)
        if m and (channel or not a or guess.lower() in m["artist"].lower()):
            t, a = m["title"].strip(), m["artist"].strip()
        elif channel:
            a = guess
    t, a = EMOJI.sub("", t), EMOJI.sub("", a)
    t = VIDEO_END.sub("", _video_words(t)).strip(" -|\"'“”‘’")
    return (capitalised(t), capitalised(a)) if loud else (t, a)


def latin_only(artist: str) -> str:
    """An artist written in two scripts keeps its Latin words: "aespa エスパ" -> "aespa"."""
    words = (artist or "").split()
    other = [w for w in words if any(c.isalpha() and "LATIN" not in unicodedata.name(c, "") for c in w)]
    return " ".join(w for w in words if w not in other) if other and len(other) < len(words) else (artist or "")


def first_artist(artist: str) -> str:
    """The first of a list of artists: "Nate Smith, Kokayi, Michael Mayo" -> "Nate Smith", "ILLIT (아일릿)" -> "ILLIT", "Tyla x Wizkid" -> "Tyla"."""
    a = latin_only(re.sub(r"\s*\([^)]*\)", "", artist or ""))
    return re.split(r"\s*(?:,|&|\+|\bx\b|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b)\s*", a, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def bare_title(title: str) -> str:
    """A title without its "feat./ft./featuring" part: what is searched and compared."""
    return re.sub(r"\s+", " ", FEAT.sub("", title or "")).strip(" -|") or (title or "").strip()


def queries(title: str, artist: str) -> list[dict]:
    """LRCLIB searches to try in turn, until one finds something: the title with the whole artist, with the first artist, both as free text, the title alone."""
    t, fa = bare_title(title), first_artist(artist)
    out = ([{"track_name": t, "artist_name": artist.strip()}] if artist and artist.strip() else []) \
        + ([{"track_name": t, "artist_name": fa}] if fa and fa != (artist or "").strip() else []) + [{"q": f"{fa or artist or ''} {t}".strip()}, {"track_name": t}]
    return [q for q in out if q.get("track_name") or q.get("q")]


def credited(artist: str) -> set[str]:
    """Every name credited in an artist, for comparing: "Nate Smith, Kokayi" -> {natesmith, kokayi, natesmithkokayi}."""
    a = latin_only(re.sub(r"\s*\([^)]*\)", "", artist or ""))
    norm = lambda s: re.sub(r"[\W_]+", "", s.lower())
    return {norm(x) for x in re.split(r",|&|\bfeat\.?|\bft\.?|\band\b|/|\+|\bx\b", a, flags=re.IGNORECASE)} - {""} | ({norm(a)} - {""})
