"""Lyrics text -> the lines Echora Kara aligns. The same rules for every source: the file's tags, LRCLIB, pasted, or transcribed.

Removed:
  1. anything in [ ] or { }, whole lines and inside a line ("[Chorus]", "[Verse 1: Drake]", "[?]", LRC time marks "[00:12.34]", "<00:12.34>" word marks):
     Echora Kara reads [ ] and { } as its reading annotations and refuses the whole song on anything else;
  2. lines that are only a section name, with or without a number, colon, brackets or stars ("Chorus", "Verse 2:", "(Hook)", "*Bridge*"), or a section name and a singer
     ("Verse 1: Kokayi");
  3. a line that is only a name and a colon ("Kokayi:", "Drake & Future:"); a name in front of sung words stays, it can't be told from a lyric ("Listen: ...");
  4. repeat marks: "x2", "(x2)", "×3", "2x" at the end of a line or alone, and "Repeat", "Repeat chorus" lines. Nothing is expanded;
  5. lines without a letter or a digit ("♪", emoji, "***"): Echora Kara refuses a line of symbols;
  6. credits: "lrc by ...", "Lyrics by ...", "Written by ...", "Composer: ...", "作词 : ...", "작곡 : ...", lines with a web address, Genius's "12 Contributors".
Fixed: HTML codes decoded ("&amp;" -> "&"); ´ and ` used as apostrophes -> '; line ends, tabs and spaces tidied.
Kept: parentheses (backing vocals), numbers, capitals, "&" and censored words ("a*s"). Blank lines become verse breaks; they change no time.
"""
import html
import re

SECTION = r"(?:pre[- ]?chorus|chorus|verse|hook|bridge|intro|outro|refrain|interlude|instrumental|break|solo)"
COUNT = r"(?:[x×]\s?\d+|\d+\s?[x×])"
BRACKETED = re.compile(r"\[[^\]]*\]|\{[^}]*\}|<\d+:\d+(?:[.:]\d+)?>")
REPEAT_AT_END = re.compile(rf"(?:\s+[(\[]?|\s*[(\[])\s*{COUNT}\s*[)\]]?\s*$", re.IGNORECASE)     # after a space or a bracket: "arnx91" is a word
SECTION_LINE = re.compile(rf"^\W*{SECTION}(?:\s*\d+)?\W*$", re.IGNORECASE)
REPEAT_LINE = re.compile(rf"^\W*(?:repeat(?:\s+(?:the\s+)?{SECTION}(?:\s*\d+)?)?(?:\s*(?:{COUNT}|\d+\s+times))?|{COUNT})\W*$", re.IGNORECASE)
SECTION_WITH_NAME = re.compile(rf"^\W*{SECTION}(?:\s*\d+)?\s*[:\-–]\s*(.+?)\W*$", re.IGNORECASE)
CONNECTORS = {"&", "and", "x", "feat.", "ft.", "feat", "ft", "+", "/"}
CREDIT_WORD = (r"(?:lrc|lyrics?|lyricist|words|music|written|writer|composed|composer|composition|arranged|arranger|arrangement|produced|producer|"
               r"synced|sync|timed|timing|transcribed|transcription|translated|translation|subtitles?|edited|editor|mixed|mastered)")
CREDIT_COLON = re.compile(rf"^\W*(?:{CREDIT_WORD}|vocals?|label|publisher|source|credits?)(?:\s*(?:and|&|/)\s*{CREDIT_WORD})*\s*[:：]\s*(.+?)\W*$", re.IGNORECASE)  # "Composer: <a name>"
CREDIT = re.compile(rf"^\W*{CREDIT_WORD}(?:\s*(?:and|&|/)\s*{CREDIT_WORD})*\s+by\b"            # "lrc by arnx91", "Words and music by ..."
                    r"|^\s*(?:作词|作詞|作曲|编曲|編曲|填词|填詞|词|詞|曲|监制|監製|制作人|製作人|出品|发行|發行|和声|和聲|混音|母带|母帶|录音|錄音|작사|작곡|편곡)\s*[:：]"
                    r"|https?://|www\.|\b[\w-]+\.(?:com|net|org|io|co)\b"
                    r"|^\s*\d+\s+contributors?\b", re.IGNORECASE)


def is_name(words: str) -> bool:
    """Up to four words, each capitalised or a connector ("Drake & Future")."""
    ws = words.split()
    return 0 < len(ws) <= 4 and all(w.lower() in CONNECTORS or w[:1].isupper() or w[:1].isdigit() or (w[:1].isalpha() and w[:1].lower() == w[:1].upper()) for w in ws)   # 张三: no capitals


def is_name_line(line: str) -> bool:
    """Only a name and a colon ("Kokayi:")."""
    return line.endswith(":") and is_name(line[:-1])


def tidy(text: str) -> tuple[list[str], list[int], list[dict]]:
    """-> (the lines to align, the indexes of lines that start a verse, [{line, why} of every line removed or changed])."""
    out, verses, log, gap = [], [], [], False
    for raw in html.unescape(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = re.sub(r"\s+", " ", raw.replace("\t", " ")).strip()
        if not line:
            gap = True
            continue
        why = []
        if BRACKETED.search(line):
            line, why = re.sub(r"\s+", " ", BRACKETED.sub(" ", line)).strip(), why + ["[ ] or { }"]
        if REPEAT_LINE.match(line):
            log.append({"line": raw.strip(), "why": why + ["repeat mark"], "removed": True})
            continue
        if REPEAT_AT_END.search(line) and REPEAT_AT_END.sub("", line).strip():
            line, why = REPEAT_AT_END.sub("", line).strip(), why + ["repeat mark"]
        named = SECTION_WITH_NAME.match(line)
        if SECTION_LINE.match(line) or (named and is_name(named.group(1))):
            log.append({"line": raw.strip(), "why": why + ["section name"], "removed": True})
            continue
        if is_name_line(line):
            log.append({"line": raw.strip(), "why": why + ["name"], "removed": True})
            continue
        colon = CREDIT_COLON.match(line)
        if CREDIT.search(line) or (colon and is_name(colon.group(1))):
            log.append({"line": raw.strip(), "why": why + ["credit"], "removed": True})
            continue
        if not any(c.isalnum() for c in line):
            if line or why:
                log.append({"line": raw.strip(), "why": why + ["no letters"], "removed": True})
            continue
        fixed = re.sub(r"(?<=\w)[´`](?=\w)", "'", line)
        if fixed != line:
            line, why = fixed, why + ["apostrophe"]
        if why:
            log.append({"line": raw.strip(), "why": why, "removed": False, "now": line})
        if gap and out:
            verses.append(len(out))
        out.append(line)
        gap = False
    return out, verses, log
