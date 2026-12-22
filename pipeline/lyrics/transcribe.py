"""Auto transcribe, in its own environment (.venv-lyrics; started by pipeline.lyrics): the vocal stem -> Qwen3-ASR-1.7B's text, in pieces.

    .venv-lyrics/Scripts/python -m pipeline.lyrics.transcribe <vocals.wav> <out.json>

The stem is cut into pieces of up to 30 s by RMS-VAD (Syed et al. 2025, github.com/jaza-syed/mss-alt, src/alt/infer.py: get_speech_timestamps_rms + merge_segments; onset = offset
= 0.1 of the loudest frame's RMS, 1 s of silence ends a piece, 0.2 s of padding). Each piece is transcribed with qwen-asr's own settings (greedy, up to 512 new tokens), no language
given: the model writes in the song's language, but the language it names is often wrong, so it isn't kept.
"""
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "lyrics" / "Qwen3-ASR-1.7B"
SR = 16000


def rms_vad(audio, sr=SR, hop=512, onset=0.1, offset=0.1, min_speech_ms=0, max_speech_s=30, min_silence_ms=1000, pad_ms=200) -> list[tuple[int, int]]:
    """[(first sample, end sample)] of each piece; the published code, only its options inlined."""
    min_speech = sr * min_speech_ms / 1000
    pad = sr * pad_ms / 1000
    max_speech = sr * max_speech_s - hop - 2 * pad
    min_silence = sr * min_silence_ms / 1000
    min_silence_at_max = sr * 98 / 1000
    rms = np.mean(librosa.feature.rms(y=audio, frame_length=2048, hop_length=hop), axis=0)
    probs = rms / np.max(rms)
    triggered, speeches, cur = False, [], {}
    temp_end = prev_end = next_start = 0
    for i, p in enumerate(probs):
        if p >= onset and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = hop * i
        if p >= onset and not triggered:
            triggered = True
            cur["start"] = hop * i
            continue
        if triggered and hop * i - cur["start"] > max_speech:
            if prev_end:
                cur["end"] = prev_end
                speeches.append(cur)
                cur = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    cur["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                first = cur["start"] // hop
                seg = probs[first:i + 1]
                half = len(seg) // 2
                search = seg[half:]
                low = np.where(search == search.min())[0][-1]
                cut = hop * (first + half + low)
                cur["end"] = cut
                speeches.append(cur)
                cur = {"start": cut}
                triggered = True
                prev_end = next_start = temp_end = 0
                continue
        if p < offset and triggered:
            if not temp_end:
                temp_end = hop * i
            if hop * i - temp_end > min_silence_at_max:
                prev_end = temp_end
            if hop * i - temp_end < min_silence:
                continue
            cur["end"] = temp_end
            if cur["end"] - cur["start"] > min_speech:
                speeches.append(cur)
            cur = {}
            prev_end = next_start = temp_end = 0
            triggered = False
            continue
    if cur and len(audio) - cur["start"] > min_speech:
        cur["end"] = len(audio)
        speeches.append(cur)
    for i, s in enumerate(speeches):
        if i == 0:
            s["start"] = int(max(0, s["start"] - pad))
        if i != len(speeches) - 1:
            gap = speeches[i + 1]["start"] - s["end"]
            if gap < 2 * pad:
                s["end"] += int(gap // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - gap // 2))
            else:
                s["end"] = int(min(len(audio), s["end"] + pad))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - pad))
        else:
            s["end"] = int(min(len(audio), s["end"] + pad))
    if not speeches:                                       # merge_segments(max_length_s=30)
        return []
    merged, start, end, chunk = [], speeches[0]["start"], 0, 30 * sr
    for s in speeches:
        if s["end"] - start > chunk and end - start > 0:
            merged.append((start, end))
            start = s["start"]
        end = s["end"]
    merged.append((start, end))
    return merged


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    wav, out = Path(sys.argv[1]), Path(sys.argv[2])
    import torch
    from qwen_asr import Qwen3ASRModel
    model = Qwen3ASRModel.from_pretrained(str(MODEL), dtype=torch.bfloat16, device_map="cuda:0")
    audio, _ = librosa.load(wav, sr=SR, mono=True)
    t = time.perf_counter()
    pieces = [{"start": a / SR, "end": b / SR, "text": model.transcribe(audio=(audio[a:b], SR), language=None)[0].text.strip()} for a, b in rms_vad(audio)]
    out.write_text(json.dumps({"model": MODEL.name, "seconds": round(time.perf_counter() - t, 1), "pieces": pieces}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"transcribed {len(pieces)} pieces in {time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
