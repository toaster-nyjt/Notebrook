"""The lyrics' language for Echora Kara, in its environment (.venv-echora; started by pipeline.lyrics).

    .venv-echora/Scripts/python -m pipeline.lyrics.language <lines.txt> <languages, comma-separated>     # prints JSON

Echora Kara's own identification first (label_rules.lyrics_language, fastText lid.176): every line of two words or more votes with its letters when fastText is 50% sure or more; a language
is taken when the sure lines hold 60% of all letters and the language 60% of the sure ones. Songs that miss that (many vocables, two languages) take the language with the most sure letters, if
it is one of the languages given: otherwise Echora Kara would spell Latin words by their letters instead of their sound. Anything else stays without a language.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party" / "echora-kara" / "src"))


def find(lines: list[str], allowed: frozenset) -> dict:
    """{language, how (identified, leading, none), shares of the sure letters, sure (their share of all letters)}."""
    from echora_kara.text import label_rules as rules
    votes, total = {}, 0
    for line in lines:                                      # the same count as label_rules.lyrics_language
        words = [w.lower() for w in rules._LID_WORD.findall(line)]
        letters = sum(len(w) for w in words)
        if len(words) < 2 and sum(1 for w in words for c in w if not c.isascii()) < 4:
            continue
        total += letters
        language, score = rules.line_lid(" ".join(words))
        if score >= rules.LYRICS_LINE_CONFIDENCE:
            votes[language] = votes.get(language, 0) + letters
    sure = sum(votes.values())
    shares = {k: round(v / sure, 3) for k, v in sorted(votes.items(), key=lambda x: -x[1])[:5]} if sure else {}
    found = rules.lyrics_language(lines, allowed)
    lead = max(votes, key=votes.get) if votes else None
    if found:
        out = {"language": found, "how": "identified"}
    elif lead in allowed:
        out = {"language": lead, "how": "leading"}
    else:
        out = {"language": None, "how": "none"}
    return {**out, "shares": shares, "sure": round(sure / total, 3) if total else 0}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(find(Path(sys.argv[1]).read_text(encoding="utf-8").splitlines(), frozenset(sys.argv[2].split(",")))))


if __name__ == "__main__":
    main()
