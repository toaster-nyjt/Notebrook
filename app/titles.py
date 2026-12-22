"""A song's title and artist, cleaned up: for showing (the library, the top bar) and for searching lyrics. The tags and what the site said are kept as they are.

  shown("Anomalie feat. Masego - Memory Leaves (Lyric Video)", "Anomalie")                                        -> ("Memory Leaves", "Anomalie feat. Masego")
  shown('NATE SMITH + KINFOLK "SQUARE WHEEL (feat. KOKAYI + MICHAEL MAYO)" -- OFFICIAL VIDEO', "Nate Smith Drums", channel=True)
                                                                                                                    -> ("Square Wheel (feat. Kokayi + Michael Mayo)", "Nate Smith + Kinfolk")
  search("Square Wheel (feat. Kokayi + Michael Mayo)", "Nate Smith, Kokayi, Michael Mayo")                       -> ("Square Wheel", "Nate Smith")

Removed: a video's words in brackets ("(Official Video)", "[Lyric Video]", "(HD)") or after a dash or bar ("-- OFFICIAL VIDEO", "| Official Music Video"). "Artist - Title" and
Artist "Title" become title and artist when the part before names the artist, or when the artist is only the uploading channel. A channel's own words ("VEVO", "- Topic", "Official",
"Music", "TV", "Drums") don't name the artist. A video title written all in capitals, artist and all, is written as a title ("HUMBLE." in "Kendrick Lamar - HUMBLE." stays). For searching also: "feat." parts, and only the first artist.
"""
import re

VIDEO = r"(?:official|lyric|lyrics|music video|video|audio|visuali[sz]er|hd|4k|mv)"
VIDEO_BRACKETS = re.compile(rf"\s*[\(\[][^\)\]]*\b{VIDEO}\b[^\)\]]*[\)\]]", re.IGNORECASE)
VIDEO_TAIL = re.compile(r"\s*(?:--|-|–|—|\||//)\s*(?:the\s+)?(?:official\s+)?(?:music\s+|lyric\s+|lyrics\s+)?(?:video|audio|visuali[sz]er|mv)\b.*$", re.IGNORECASE)
QUOTED = re.compile(r'^(?P<artist>[^"“”＂]+?)\s*["“＂](?P<title>[^"“”＂]+)["”＂]\s*(?P<rest>.*)$')
CHANNEL_WORDS = re.compile(r"\s*(?:-\s*topic|vevo|official(?:\s+channel)?|music|tv|channel|drums)\s*$", re.IGNORECASE)
FEAT = re.compile(r"\s*[\(\[]?\s*\b(?:feat\.?|ft\.?|featuring|with)\s+[^\)\]]*[\)\]]?", re.IGNORECASE)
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


def shown(title: str, artist: str, channel: bool = False) -> tuple[str, str]:
    """For showing. channel: the artist given is only the channel that uploaded the video."""
    t = re.sub(r"\s+", " ", VIDEO_TAIL.sub("", VIDEO_BRACKETS.sub("", title or ""))).strip()
    loud = shouted(t)                                              # the whole title in capitals, artist and all: undone; "Kendrick Lamar - HUMBLE." keeps its HUMBLE.
    a = (artist or "").strip()
    guess = channel_artist(a) if channel else a
    m = QUOTED.match(t)
    if m and (channel or not a or guess.lower() in m["artist"].lower()):
        t, a = (m["title"] + (" " + m["rest"] if m["rest"] else "")).strip(), m["artist"].strip()
    elif " - " in t:
        head, rest = t.split(" - ", 1)
        if channel or not a or guess.lower() in head.lower():
            t, a = rest.strip() or t, head.strip()
    elif channel:
        a = guess
    t = re.sub(r"\s+", " ", VIDEO_TAIL.sub("", VIDEO_BRACKETS.sub("", t))).strip(" -|")
    return (capitalised(t), capitalised(a)) if loud else (t, a)


def search(title: str, artist: str) -> tuple[str, str]:
    """For searching lyrics: the title without "feat." parts, and the first artist only."""
    t = re.sub(r"\s+", " ", FEAT.sub("", title or "")).strip(" -|")
    first = re.split(r"\s*(?:,|&|\+|/|;|\bfeat\.?\b|\bft\.?\b|\bfeaturing\b|\bwith\b|\bx\b|\band\b|\bvs\.?)\s*", artist or "", maxsplit=1, flags=re.IGNORECASE)[0]
    return t or (title or "").strip(), first.strip()
