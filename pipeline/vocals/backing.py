"""Vocal step 2b: where the backing sings (user, 2026-12-18) -> backing_regions.json. The detector on the backing's own input, averaged over 4 s:

  keep_s    sections where singing is above 1% (gaps up to 3 s joined) and reaches 14% somewhere; notes elsewhere are deleted. Ad-libs alone reach 10% at most. Speech isn't
            compared: ad-libs sound as loud with singing under them as without;
  reopen_s  inside those, where singing beats speech and rapping: only there may a chunk MuScriptor skipped be opened.
"""
import json

import numpy as np

from pipeline import tempo
from pipeline.vocals.detector import STEP, join, listen, true_runs
from pipeline.vocals.split import plan

PRESENT, PEAK, JOIN_S, SMOOTH_S = 0.01, 0.14, 3.0, 4.0


def sections(t, p) -> tuple[list, list]:
    from scipy.ndimage import uniform_filter1d
    rap, sing, speech = (uniform_filter1d(p[:, i], round(SMOOTH_S / STEP), mode="nearest")[t >= 0] for i in range(3))
    t, half = t[t >= 0], STEP / 2
    spans = lambda on: [[float(t[a] - half), float(t[b - 1] + half)] for a, b in true_runs(on)]
    keep = [r for r in join(spans(sing > PRESENT), JOIN_S) if sing[(t >= r[0]) & (t < r[1])].max() >= PEAK]
    inside = np.zeros(len(t), bool)
    for a, b in keep:
        inside |= (t >= a) & (t < b)
    return keep, spans(inside & (sing >= np.maximum(speech, rap)))


def load(song) -> dict:
    return json.loads(song.made("backing_regions.json").read_text())


def run(song, detector):
    parts = plan(song)["parts"]
    if "backing" not in parts:
        print(f"{song.name}: no backing", flush=True)
        return
    keep, reopen = sections(*listen(parts["backing"]["wav"], detector))
    bar, r2 = tempo.bar_s(song), lambda spans: [[round(a, 2), round(b, 2)] for a, b in spans]
    bars = r2([[1 + a / bar, 1 + b / bar] for a, b in keep])
    (song.out_dir / "backing_regions.json").write_text(json.dumps({"keep_s": r2(keep), "keep_bars": bars, "reopen_s": r2(reopen)}))
    print(f"{song.name}: backing sings in " + (", ".join(f"m{a:.0f}-{b:.0f}" for a, b in bars) or "nothing"), flush=True)
