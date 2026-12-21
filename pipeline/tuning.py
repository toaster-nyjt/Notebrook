"""The song's tuning, and how every pitched transcriber gets the stem retuned to the nearest semitone (always; user, 2026-12-16).

A song tuned between two semitones leaves every note halfway between two MIDI pitches, and the models then round up and down at random. The samples are not
touched: they are declared to have another sample rate, i.e. played a little slower or faster, which moves the pitch onto the semitone. Note times are
multiplied by K afterwards, exactly. The MIDI then plays off the recording by the tuning: detune the DAW instrument by daw_detune_cents.
"""
import math
from dataclasses import dataclass
from functools import lru_cache

import soundfile as sf

from pipeline.song import Song


@dataclass
class Tuning:
    semitones: float
    sr: int                  # the stem's real sample rate
    declared_sr: int         # what the models are told

    @property
    def K(self) -> float:
        return self.declared_sr / self.sr

    @property
    def detune_cents(self) -> float:
        return -1200 * math.log2(self.K)

    def log(self) -> dict:
        return {"tuning_cents": round(self.semitones * 100, 2), "declared_sr": self.declared_sr, "K": [self.declared_sr, self.sr],
                "daw_detune_cents": round(self.detune_cents, 2)}


def measure(song: Song) -> Tuning:
    """From the whole mix, for every instrument."""
    return _measure(song.mix)


@lru_cache(4)
def _measure(mix) -> Tuning:
    import librosa
    y, sr = librosa.load(mix, sr=22050)
    t = float(librosa.estimate_tuning(y=y, sr=sr))
    real = sf.info(mix).samplerate
    return Tuning(t, real, round(real * 2 ** (-t / 12)))
