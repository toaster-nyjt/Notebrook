"""MuScriptor medium, for bass, piano, guitar and vocals: raw notes in the recording's time, and what happened at every chunk's start.

It writes a song in 5 s chunks. At a chunk's first note it compares the end token ("nothing here") with each single start time. When "some note" is likely but spread
over many start times, the end token still wins and the whole chunk comes back empty. The chunk patch forbids that when the end token's chance is at or
below a limit; the best start time is taken instead. Opening a chunk can change the chunks after it.

The label list is a condition for the model, not only a filter: with many labels it writes wrong notes. Give it few.

Speed: MuScriptor's own loop writes one token at a time for one stem, and reads all its weights for each. Here several takes (stems or clips) step together and share that read
(Together). The shared arithmetic rounds differently, by up to about 0.00003 in a token's score. So wherever the two best tokens are closer than CLOSE, and at every chunk's first
note, MuScriptor's own arithmetic decides (Alone, bit-identical to it): the tokens, so the notes, are the ones it writes by itself.
"""
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from pipeline import notes
from pipeline.song import MODELS
from pipeline.tuning import Tuning

CHUNK_S = 5.0
END, TIE, SHIFTS = 1, 1134, slice(3, 1004)                    # MuScriptor's tokens: end of chunk, end of the carried-over notes, start times
REAL_TOKENS, MAX_TOKENS = 1393, 2000                          # tokens above the first are unused; MuScriptor's limit per chunk
CLOSE = 0.003
ROWS, ROOM = 4, 1024                                          # takes that step together; positions each has (a chunk's prompt is about 510): longer chunks go on alone


_filter = {}


def _resample(x, old_sr: int, new_sr: int):
    """MuScriptor's own resampling, with its filter kept. It builds it at every call, 7-8 s each: a retuned rate shares no factor with 16,000, so the filter is huge
    (2.8 GB). It depends only on the song's tuning; the old one goes first, so there are never two in memory."""
    from muscriptor.utils.resample import ResampleFrac
    if (old_sr, new_sr) not in _filter:
        _filter.clear()
        _filter[old_sr, new_sr] = ResampleFrac(old_sr, new_sr)
    return _filter[old_sr, new_sr](x)


@dataclass(eq=False)
class Take:
    """One stem or clip to transcribe. x: (samples, channels) float32 at the stem's rate. limit: the chunk patch; allowed(chunk number) can refuse single chunks."""
    x: np.ndarray
    tuning: Tuning
    labels: list
    limit: float | None = None
    allowed: object = None
    notes: list = field(default_factory=list)                 # the result
    chunks: list = field(default_factory=list)                # a record per chunk

    def chunk_log(self, bar_s: float, start_s=0.0) -> list[dict]:
        """The chunk starts worth knowing: opened ones, and those where the end token had 1-99.5%."""
        return [{"bar": round(1 + (start_s + c["chunk"] * CHUNK_S * self.tuning.K) / bar_s, 2), **c} for c in self.chunks if c["opened"] or 0.01 <= c["p_end"] <= 0.995]


class Alone:
    """One take at a time, in MuScriptor's own arithmetic, bit for bit: the prompt in half precision, every token after it in full. (MuScriptor asks for half throughout,
    but its generator loses the setting after the first token.) The same operations as its generate(), without what slows that down."""

    def __init__(self, lm):
        from muscriptor.modules.transformer import create_sin_embedding
        w, t = lambda p: p.detach(), lm.transformer
        self.lm, self.n, self.heads = lm, lm.emb.weight.shape[1], t.layers[0].self_attn.num_heads
        self.layers = [[w(p) for p in (a.norm1.weight, a.norm1.bias, a.self_attn.in_proj_weight, a.self_attn.out_proj.weight,
                                       a.norm2.weight, a.norm2.bias, a.linear1.weight, a.linear2.weight)] for a in t.layers]
        self.norm, self.head = (w(lm.out_norm.weight), w(lm.out_norm.bias), lm.out_norm.eps), w(lm.linear.weight)
        self.positions = lambda size: create_sin_embedding(torch.arange(size, device="cuda").view(1, -1, 1), self.n, max_period=t.max_period, dtype=torch.float32)
        self.size, self.at = 0, 0

    def room(self, size: int):
        if size > self.size:
            size = -(-size // ROOM) * ROOM
            cache = [torch.zeros(2, 1, size, self.heads, self.n // self.heads, device="cuda") for _ in self.layers]
            for new, old in zip(cache, self.cache if self.size else []):
                new[:, :, :self.size] = old
            self.cache, self.size, self.pos = cache, size, self.positions(size)

    def prompt(self, conditions, tokens):
        """Starts a chunk: its audio and label conditions, then the tokens. -> the next token's scores."""
        x = torch.cat([*conditions, self.lm.emb(torch.tensor([tokens], device="cuda"))], 1)
        n, size = self.n, x.shape[1]
        self.room(size + 1)
        x = x + self.pos[:, :size]
        for c, (a, b, into, out, a2, b2, up, down) in zip(self.cache, self.layers):
            p = F.linear(F.layer_norm(x, (n,), a, b, 1e-5).half(), into.half()).view(1, size, 3, self.heads, -1)
            c[:, 0, :size] = p[0, :, 1:].transpose(0, 1)
            k, v = c[:, :, :size].transpose(2, 3).half()
            y = F.scaled_dot_product_attention(p[:, :, 0].transpose(1, 2), k, v, is_causal=True)
            x = x + F.linear(y.transpose(1, 2).reshape(1, size, n), out.half())
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (n,), a2, b2, 1e-5).half(), up.half())), down.half())
        self.at = size
        return F.linear(F.layer_norm(x, (n,), *self.norm)[:, -1:].half(), self.head.half())[0, -1].float()

    def token(self, token: int):
        n, i = self.n, self.at
        self.room(i + 1)
        x = self.lm.emb(torch.tensor([[token]], device="cuda")) + self.pos[:, i:i + 1]
        for c, (a, b, into, out, a2, b2, up, down) in zip(self.cache, self.layers):
            p = F.linear(F.layer_norm(x, (n,), a, b, 1e-5), into).view(3, 1, 1, self.heads, -1)
            c[:, :, i:i + 1] = p[1:]
            k, v = c[:, :, :i + 1].transpose(2, 3)
            x = x + F.linear(F.scaled_dot_product_attention(p[0].transpose(1, 2), k, v).view(1, 1, n), out)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (n,), a2, b2, 1e-5), up)), down)
        self.at += 1
        return F.linear(F.layer_norm(x, (n,), *self.norm), self.head)[0, -1]


class Together:
    """The next token of several takes at once: best token, and its lead over the second best. The step is recorded once and replayed by the GPU (CUDA graph)."""

    def __init__(self, alone: Alone, rows: int):
        self.alone, self.rows = alone, torch.arange(rows, device="cuda")
        alone.room(ROOM)
        self.pos = alone.pos                                   # kept: the recorded step reads this very tensor
        self.cache = [torch.zeros(2, rows, alone.heads, ROOM, alone.n // alone.heads, device="cuda") for _ in alone.layers]
        self.token, self.at = (torch.zeros(rows, dtype=torch.long, device="cuda") for _ in range(2))
        self.forbidden = torch.zeros(rows, alone.head.shape[0], dtype=torch.bool, device="cuda")
        self._step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._step()

    def _step(self):
        m, rows, i = self.alone, self.rows, self.at
        n, size = m.n, m.n // m.heads
        x = m.lm.emb(self.token[:, None]) + self.pos[0, i][:, None]
        later = (torch.arange(ROOM, device="cuda")[None] > i[:, None])[:, None, None]
        for c, (a, b, into, out, a2, b2, up, down) in zip(self.cache, m.layers):
            p = F.linear(F.layer_norm(x, (n,), a, b, 1e-5), into).view(len(rows), 3, m.heads, size)
            c[:, rows, :, i] = p[:, 1:]
            fit = (c[0] @ p[:, 0].unsqueeze(3)).transpose(2, 3) * size ** -0.5
            x = x + F.linear((fit.masked_fill(later, -torch.inf).softmax(-1) @ c[1]).reshape(len(rows), 1, n), out)
            x = x + F.linear(F.gelu(F.linear(F.layer_norm(x, (n,), a2, b2, 1e-5), up)), down)
        best = F.linear(F.layer_norm(x, (n,), *m.norm), m.head)[:, -1].masked_fill(self.forbidden, -torch.inf).topk(2)
        return torch.stack([best.indices[:, 0].float(), best.values[:, 0] - best.values[:, 1]])

    def load(self, row: int):
        """Takes over the chunk that `alone` has started."""
        size = min(self.alone.at, ROOM)
        for mine, its in zip(self.cache, self.alone.cache):
            mine[:, row, :, :size] = its[:, 0, :size].transpose(1, 2)

    def step(self, tokens: list, at: list) -> list[tuple]:
        self.token.copy_(torch.tensor(tokens))
        self.at.copy_(torch.tensor(at))
        self.graph.replay()
        return list(zip(*self.out.tolist()))


class _Writer:
    """A take on its way through the model: the same order of chunks, prompts and tokens as MuScriptor's own."""

    def __init__(self, take: Take, wav, model, alone: Alone):
        from muscriptor.events import OpenNoteTracker
        from muscriptor.tokenizer.mt3 import instrument_group_from_names
        self.take, self.wav, self.alone, self.tok = take, wav, alone, model._tokenizer
        self.conditions_of = lambda x: model._build_conditions(x, instrument_group_from_names(take.labels))
        self.forbidden = torch.zeros(alone.head.shape[0], dtype=torch.bool, device="cuda")
        self.forbidden[REAL_TOKENS:] = True
        self.forbidden[self.tok.forbidden_token_ids(take.labels)] = True
        self.samples = int(CHUNK_S * 16000)
        self.count, self.chunk = -(-wav.shape[-1] // self.samples), -1
        self.tracker, self.stream = OpenNoteTracker(self.tok._vocab, self.tok.frame_rate), []

    def next_chunk(self) -> bool:
        """Goes to the next chunk that has something to write; False at the end of the take."""
        from muscriptor.events import ChunkBoundary
        while self.chunk + 1 < self.count:
            self.chunk += 1
            edge = ChunkBoundary(self.chunk * CHUNK_S, (self.chunk + 1) * CHUNK_S if self.chunk + 1 < self.count else None)
            self.tracker.feed(edge)
            self.stream.append(edge)
            x = self.wav[:, self.chunk * self.samples:(self.chunk + 1) * self.samples]
            provider = self.alone.lm.condition_provider
            ready = provider(provider.tokenize(self.conditions_of(F.pad(x, (0, self.samples - x.shape[-1])))))
            self.conditions = [c for c, _ in reversed(ready.values())]                      # each one goes in front of those before it
            self.written = []
            held = self.tok.tie_section_token_ids(self.tracker.open_keys()) if self.chunk else []        # notes that still sound: given, not guessed
            for t in held:
                self._write(t)
            self.given = len(held)
            scores = self.alone.prompt(self.conditions, [self.alone.lm.initial_token_id, *held])
            if held:
                scores = self._first_note(scores)
            going, noted = self.add(self._best(scores)), bool(held)
            while going and not noted:                                                      # the first chunk writes the tie token itself; its first note comes after it
                noted, scores = self.written[-1] == TIE, self.alone.token(self.written[-1])
                going = self.add(self._best(self._first_note(scores) if noted else scores))
            if going:
                return True
        return False

    def _write(self, token: int):
        self.written.append(token)
        self.tracker.feed(token)
        self.stream.append(token)

    def add(self, token: int) -> bool:
        """False when the chunk is finished."""
        if token == END:
            return False
        self._write(token)
        if len(self.written) == MAX_TOKENS:
            warnings.warn(f"chunk {self.chunk} did not end within {MAX_TOKENS} tokens", RuntimeWarning)
            return False
        return True

    def _best(self, scores) -> int:
        return int(scores.masked_fill(self.forbidden, -torch.inf).argmax())

    def _first_note(self, scores):
        """The chunk patch, and the chunk's record."""
        scores = scores.masked_fill(self.forbidden, -torch.inf)
        p, limit, allowed = torch.softmax(scores, -1), self.take.limit, self.take.allowed
        end, won = float(p[END]), int(p.argmax()) == END
        opened = bool(won and limit and end <= limit and (allowed is None or allowed(self.chunk)))
        if opened:
            scores[END] = -torch.inf
        self.take.chunks.append({"chunk": self.chunk, "p_end": round(end, 4), "p_some_note": round(float(p[SHIFTS].sum()), 4), "empty": won and not opened, "opened": opened})
        return scores

    def decide_alone(self) -> int:
        """The next token in MuScriptor's own arithmetic: the chunk again from its start, up to here."""
        self.alone.prompt(self.conditions, [self.alone.lm.initial_token_id, *self.written[:self.given]])
        for t in self.written[self.given:]:
            scores = self.alone.token(t)
        return self._best(scores)

    def finish_alone(self):
        token = self.decide_alone()
        while self.add(token):
            token = self._best(self.alone.token(token))


class Transcriber:
    def __init__(self):
        from muscriptor.utils import audio
        audio.resample_frac = _resample
        from muscriptor.transcription_model import TranscriptionModel
        self.model = TranscriptionModel.load_model(str(MODELS / "muscriptor" / "medium" / "model.safetensors"), device="cuda")
        self.alone, self.together = Alone(self.model._model), None

    @torch.inference_mode()
    def __call__(self, takes: list[Take]):
        """Fills in the takes' notes and chunks. Each is transcribed as if it were the only one."""
        if not takes:
            return
        with ThreadPoolExecutor(1) as side:                    # the beat grids need only the CPU: one after the other, while the GPU writes
            work = []
            for take in takes:
                take.chunks.clear()
                wav = self.model._load_wav(torch.from_numpy(take.x.T.copy()), take.tuning.declared_sr)
                work.append((_Writer(take, wav, self.model, self.alone), side.submit(self._beat_grid, wav.cpu())))
            self._write([w for w, _ in work])
            for writer, grid in work:
                writer.take.notes = self._notes(writer, grid.result())

    def _write(self, waiting: list[_Writer]):
        rows = min(len(waiting), ROWS)
        if self.together is None or len(self.together.rows) != rows:
            self.together = None
            self.together = Together(self.alone, rows)
        waiting, active = list(waiting), {}

        def fill(row, writer):
            """The writer's next chunk into the row; when it has none left, the next one waiting."""
            while writer and not writer.next_chunk():
                writer = waiting.pop(0) if waiting else None
            active.pop(row, None)
            if writer:
                active[row] = writer
                self.together.load(row)
                self.together.forbidden[row] = writer.forbidden
                at[row] = self.alone.at
        at = [ROOM - 1] * rows
        for row in range(rows):
            fill(row, waiting.pop(0) if waiting else None)
        while active:
            for row, writer in list(active.items()):
                if at[row] >= ROOM:
                    writer.finish_alone()
                    fill(row, writer)
            best = self.together.step([active[r].written[-1] if r in active else 0 for r in range(rows)], [at[r] if r in active else ROOM - 1 for r in range(rows)])
            for row, writer in list(active.items()):
                at[row] += 1
                token, lead = best[row]
                if not writer.add(writer.decide_alone() if lead < CLOSE else int(token)):
                    fill(row, writer)

    @staticmethod
    def _beat_grid(wav):
        """MuScriptor lines its notes up with the beats (up to 40 ms), so this is part of the result."""
        from muscriptor.utils.beats import BeatDetectionError, detect_grid
        try:
            return detect_grid(wav, 16000)
        except BeatDetectionError:
            return None

    def _notes(self, writer: _Writer, grid) -> list:
        """The tokens as notes, in the recording's time and without the delay MuScriptor adds to put bar 1 on a downbeat."""
        from muscriptor.events import NoteStartEvent, decode_model_tokens
        events = list(decode_model_tokens(iter(writer.stream), writer.tok._vocab, self.model._instrument_for_program, frame_rate=writer.tok.frame_rate))
        if grid is not None:
            grid = grid.with_onset_delay([e.start_time for e in events if isinstance(e, NoteStartEvent)])
        ns, offset = notes.read(self.model.events_to_midi_bytes(iter(events), beat_grid=grid))
        K = writer.take.tuning.K
        return [((s - offset) * K, (e - offset) * K, p, max(1, min(127, v)), prog, False) for s, e, p, v, prog, drum in ns if not drum]


def track_names() -> dict:
    """{(program, False): label}: a tool's own labels are kept as track names (user, 2026-12-16)."""
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES, MT3Tokenizer
    gm = MT3Tokenizer(instrument_vocabulary="MT3_FULL_PLUS", max_shift_steps=1001).group_program_map
    return {(gm[g][0], False): n.replace("_", " ") for n, g in MT3_FULL_PLUS_GROUP_NAMES.items() if n != "drums" and gm.get(g)}
