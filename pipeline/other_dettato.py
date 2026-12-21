"""Runs dettato on a job list; started by other.py in .venv-dettato, so nothing else of this package is imported here.

jobs: [{"wav", "sr": declared sample rate, "out": json file}]. Writes {"notes": [[start, end, pitch, velocity, GM program, label]], "seconds"}, times in the retuned stem's
time. dettato's drum model isn't loaded. The weights are read from models/other/dettato, so it never downloads.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["DETTATO_WEIGHTS"] = str(Path(__file__).resolve().parents[1] / "models" / "other" / "dettato")


def main():
    import numpy as np
    import soundfile as sf
    import soxr
    import torch
    from dettato.evidence import EvidenceRepairer
    from dettato.grouper import Grouper
    from dettato.pipeline import Dettato
    from dettato.transcriber import Transcriber
    model = Dettato(Transcriber.from_pretrained("cuda"), EvidenceRepairer.from_pretrained("cuda"), Grouper.from_pretrained("cuda"), None, "cuda")
    for job in json.loads(Path(sys.argv[1]).read_text()):
        t = time.perf_counter()
        x, _ = sf.read(job["wav"], dtype="float32", always_2d=True)
        y = soxr.resample(x.mean(1), job["sr"], 16000, quality="HQ").astype(np.float32)
        tracks = model.pitched(y)[3]
        notes = [[float(a), float(b), int(p), int(v), int(tr["program"]), tr["instrument"].replace("_", " ")] for tr in tracks for a, b, p, v in tr["notes"]]
        Path(job["out"]).write_text(json.dumps({"notes": sorted(notes), "seconds": round(time.perf_counter() - t, 1)}))
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
