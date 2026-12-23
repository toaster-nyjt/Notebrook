# The pipeline

What runs, in order, with its rules and numbers. The code is the authority: most numbers are named constants at the top of the file given, a few are inside the functions, model settings are in `config.yaml`.

```
song.wav
 ├─ 6stem on the mix (stereo run) ── drum stem ── DrumSep: 6 kit pieces
 ├─ 6stem on the mix in mono (P)
 └─ rebuild ─> STEM DEFAULT: six stems + unassigned          (optional: stem aux)

tempo ─> drums ─> --bpm correction ─> flags ─┬─ bass    MuScriptor
                                             ├─ piano   MuScriptor
                                             ├─ guitar  MuScriptor
                                             ├─ vocals  split ─> rap / singing ─> MuScriptor ─> clean-up
                                             └─ other   dettato

all MIDI + the mix ─> score: song map ─> a MusicXML file per part
```

| Step | Command (`python -m ...`) | Files |
|---|---|---|
| 1 Separation | `pipeline.separate songs/<song>.wav` (`--folder`); only the rebuild again: `pipeline.rebuild <song>` | `separate.py`, `separator.py`, `rebuild.py`, `width_rule.py`, `spectral.py` |
| 1b Stem aux (optional) | `pipeline.stem_aux <song>` | `stem_aux.py` |
| 2 Tempo | `pipeline.tempo <song>` (`--bpm`, `--show`) | `tempo.py` |
| 3 Drums | `pipeline.drums <song>` (`--out-name`, when a DAW holds the file) | `drums.py` |
| 4 Flags | `pipeline.flags <song>` | `flags.py` |
| 5 Bass, piano, guitar | `pipeline.pitched bass,piano,guitar <song>`, or only some (`--from-raw`) | `pitched.py`, `strum_rule.py` |
| 6 Vocals | `pipeline.vocals <song>` (`--start`, `--end`) | `vocals/` |
| 6b The spare (optional) | `pipeline.vocals.game <song>` | `vocals/game.py` |
| 7 Other | `pipeline.other <song>` (`--redo`) | `other.py`, `other_dettato.py` |
| 8 Sheet music | `pipeline.score <song>` (`--parts`, `--redo`) | `score/` |
| 8b PDF (optional) | `pipeline.score.pdf <song>` (`--parts`, `--paper`) | `score/pdf.py` |
| 9 Lyrics (optional) | `pipeline.lyrics <song> --text <file>` or `--transcribe` (`--source`, `--lrclib-id`, `--stems`, `--out`) | `lyrics/` |

`<song>` is a results folder or a song name. Steps 4-8, and `run.py`, take `--stems aux` (read from stem aux, write to `midi/stem_aux/`) and `--out NAME` (write to `midi/NAME/`, to try a change). Shared parts:
`song.py` (folders and stem files), `config.py` (`config.yaml`: models, downloads, checksums), `notes.py`, `tuning.py`, `muscriptor_run.py`, `silence_gate.py`, `timing_check.py`.

**What runs at the same time** (`run.py`; it changes no result). The vocals are split into lead and backing while tempo, drums and flags are worked out: the split fills the GPU, those three mostly need the CPU. Bass, piano and guitar are one process and are
written together. Everything else runs one after the other, because the models fill the GPU by themselves.

## 1. Separation

**Models** (`config.yaml`). 6stem = BS-RoFormer-SW: vocals, drums, bass, guitar, piano, other; chunks of 588,800 samples, overlap 2, half precision. DrumSep = MDX23C: kick, snare, toms, hi-hat, ride,
crash; chunks of 130,560, overlap 4, half precision. Chunks are stitched on the CPU, so the result never depends on free GPU memory. The output is deterministic. Chunks that start after the song's end, in the padding, are skipped.

The song has to be at 44.1 kHz (`run.py` converts others); a mono one is doubled to two channels.

1. 6stem on the mix: the **stereo run**. DrumSep on its drum stem.
2. 6stem on (L + R) / 2 in both channels: the **mono run P**.

**The rebuild** (`rebuild.py`). The stereo run sometimes files a whole instrument in the wrong stem (a *switch*, mostly the bass into `other`). P doesn't, but has no stereo image. So each stem = P's middle
(L + R) / 2 plus the stereo run's side (L - R) / 2, with these exceptions. All on STFTs of 2048 / 512. On the GPU it differs from run to run, by about -130 dB or less.

*Middle* (`width_rule.py`)

| Rule | Value |
|---|---|
| Guitar, piano, bass: P lost a part, the stereo run's middle is used | per 1 s block: P's stem 3 dB or more below the stereo run's, that one within 30 dB of all six together, and less than half of the difference found in P's other stems |
| Gaps between such stretches | up to 4 s are taken too |
| Vocals | the stereo run's middle, whole song, after the rule above |
| Bookkeeping | what a stem gains is taken out of P's other stems where a fit finds it, the rest goes to unassigned |

*Side*. From here on "P" is the finished middles from above, not the raw mono run. Switches from stem j to stem k are looked for in cells of 1 s x band (edges 120, 250, 500, 1000, 2000, 4000, 8000 Hz)

| Detector | Flags j -> k when |
|---|---|
| A | counting only bins where both runs clearly give one stem the most (over 70%): of the energy the stereo run gives j, P gives k at least half; cells with under 5% of the median evidence are skipped |
| Budget | j's share of the cell is 10 points or more above P's and k's 10 or more below; bands within 30 dB of the second's loudest |
| Lenient | only k = bass, for pairs the other two flag in 3 cells and 5 s or more (only the stronger direction): j's side follows P's bass 5x better than P's bass shifted in time (32 shifts, 3-15 s earlier and later; the mean over the usable ones in the 16 neighbouring shifts that have the most, the earliest on a tie; at least 4; usable = P's bass within 35 dB of the mix there), at least 5% of j's side, j's side within 35 dB of the mix, and a neighbouring cell agrees |

In a flagged cell j's side is fitted on P's j and P's k (0.5 s Hann window, ridge 0.05). The part following j stays, the part following k goes to k. Of the rest, k gets its share (per third octave x 1 s) if that is 15% or more; everything else
leaves j for **unassigned**. Unflagged cells keep the stereo run's side. `stems/tests/rebuild.json` lists what was taken and flagged.

## 1b. Stem aux

The stereo run's stems with the bass taken back, for songs where the default bleeds. Per 1 s block where P's bass is louder than the stereo run's (any amount) and within 30 dB of the mix: the missing bass
D = P's bass - the stereo run's is fitted in every other stem's middle and side, and what follows D moves to bass (blocks crossfaded over 1 s; on the CPU). Where D explains 15% or more of a stem's side fit, the side neither explains goes to
unassigned. Stems + unassigned = exactly the stereo run's six stems.

## 2. Tempo

1. Beat This! on the mix: rough tempo from the median beat distance (librosa's with 8 beats or fewer).
2. On the drum stem (the mix without drums): of all tempos within 4%, 0.01 BPM apart, the one whose pulse (1, 2, 4 per beat) the attacks fit best.
3. Half, same or double: nearest to librosa's answer. Below 60 BPM is doubled.

**CHECK BY EAR**: no drums, or the song's halves, each fitted around its own Beat This! tempo (the song's, if the half has 8 beats or fewer), differ by more than 0.3%. Every step reads the tempo through `tempo.tempo_us`: the correction, else the detected one, else the drum MIDI's.

What it does and doesn't affect: notes are placed in seconds, so files and song line up even at a wrong tempo, as long as the DAW is set to the tempo the files were written at. It moves the DAW's bar
lines, and the rules measured in sixteenths or bars: bursts, the strum rule, the vocal clean-up. `--bpm` after the drum step and before the rest; it is used exactly as typed. Once a song has a drum MIDI, detecting again only reports the tempo and saves nothing.

## 3. Drums

ADTOF finds the hits, on the stereo run's drum stem. One pass per kit stem with that stem made louder; only that drum's hits are kept.

| Pass | Input | Extra |
|---|---|---|
| kick, hi-hat | stem +6 dB, then back to the drum stem's own level | |
| snare | kit raised to -1.1 dBFS typical hit, stem +9 dB on top | hits over 50 ms from every hit of a plain pass must rise by more than 6 dB in the snare stem |
| toms | kit raised to -1.1 dBFS | lowest tom threshold 0.20 |
| crash | stem +3 dB, then back to the own level | |
| ride | kit at -22.4 dBFS, ride 3 dB above it, on every song | hits only this pass finds are always ride, and need the ride stem more than 2 dB above the crash stem |

Typical hit = the 99th percentile of the 10 ms peaks. The kit is raised or lowered by 24 dB at most. A crash or ride hit within 50 ms of one already found is the same hit.

Peak thresholds: kick 0.22, snare 0.14, hi-hat 0.22, cymbals 0.30; toms adapt: the 98.5th percentile of the song's tom score, 0.20-0.45.

**Which drum.** Open hi-hat: level from 80 ms to the next hat (at most 150 ms) over the first 50 ms above -9.1 dB, and above -14 dB against the song's 90th-percentile hit. Pedal: closed, with brightness under 0.8 and level under
0.5 of the 65th percentiles of the song's closed hits (at least 4). Toms: up to 3 by pitch, more than 10% apart, two hits each. Ride or crash: ride if its stem peaks more than 1.2x higher.

**Near-silence check**: a hit goes if its own stem's peak is below the drum stem's typical hit by more than: kick 20, snare 41, toms 27, hi-hat 45 dB; cymbals never.

**Velocity**: hi-hat and cymbals from drum2midi's model; kick (18 dB range), snare and toms (36 dB) by level against the loudest hit, 15-127. Crash and ride are one cymbal class there, both measured on the crash stem (on purpose). A kit stem 55 dB or more below the drum stem counts as empty: its hits aren't sorted
into kinds, and their velocity comes from the drum stem's level. Written 10 ms later than ADTOF's times, which are that early.

A stem without drums gives a file without hits, at the song's tempo.

## 4. Flags

Mono power per second against the mix; seconds where the mix is 40 dB below its loudest don't count. **No instrument**: the loudest second is more than 30 dB below the mix. **Likely extraneous**: within 20 dB of the mix for less
than 5% of the seconds that count or 10 s, whichever is shorter.

No instrument: no MIDI (drums: a file without hits). Likely extraneous: transcribed like any other, the flag is information. Each step checks its own stem; this step only writes all six into one file.

## 5. Bass, piano, guitar

| | Bass | Piano | Guitar |
|---|---|---|---|
| Labels given to MuScriptor | electric, acoustic bass | acoustic, electric piano, organ | acoustic, clean, distorted guitar |
| Chunk patch | end chance 50% or less | no | no |
| Octave doubles removed (within 20 ms) | yes | no | no |
| Silence gate | yes | yes | yes |
| Strum rule | no | no | yes |
| Duplicates, bursts | yes | yes | yes |
| Files | one track | one track + one per label | one track + one per label |

- **Bass track**: "electric bass" if that label appears at all, else "acoustic bass". Of an octave pair the upper note goes.
- **Retune**, always: tuning from the whole mix (librosa); the stem is declared at another sample rate so it lands on the nearest semitone; note times are scaled back exactly.
- **Bar offset**: MuScriptor delays all notes to put bar 1 on a downbeat; removed.
- **Chunk patch**: it works in 5 s chunks and can skip one although "some note" is likely. Where the end token wins with a chance at or below the limit, the best start time is taken instead.
- **Silence gate**: silent = 45 dB below the stem's loud level (95th percentile of 50 ms steps), 0.75 s or more; blips up to 0.25 s and more than 10 dB below loud are bridged. Notes starting there go, held ones stop;
  the last 50 ms are spared.
- **Written together** (`muscriptor_run.py`): up to 4 stems or clips step through MuScriptor at once, which is much faster than one by one. The shared arithmetic rounds differently, by up to about 0.00003 in a token's score. Where the two best tokens are closer than 0.003, and at
  each chunk's first note, MuScriptor's own arithmetic decides, so the notes are those it writes for each stem alone. The vocals' lead, its clips and the backing are done the same way.
- **Strum rule**: notes in a bar go if the stem there is 19 dB or more below loud and its pitched energy more than 9 dB below the percussive.
- **Merges**, per pitch: starts within 20 ms, then within 0.85 of a sixteenth.
- **Timing check**: the best constant shift between notes and stem, whole song and each half; normal is 10-45 ms early. Searched from -2 to +2 s; needs 20 different starts. Report only. Also run on `other`, the raw vocals and the spare; not on the drums.
- **Self-check**: the written file is read back; "CHECKS FAILED" is printed if a note still breaks the silence, burst or octave rule.

## 6. Vocals

| # | Step | Lead | Backing |
|---|---|---|---|
| 1 | Split (`split.py`) | per bin the larger lead of two karaoke models, as a mask on the vocal stem | vocal stem - lead |
| 1 | Flags (`split.py`) | "likely bad split" when the backing is louder than the lead - 3 dB: both parts then use the whole vocal stem | + no instrument / likely extraneous |
| 2 | Detect | rap (`rap.py`, `learn.py`) | singing (`backing.py`) |
| 3 | Transcribe (`transcribe.py`) | MuScriptor "voice"; with rap, each sung stretch on its own; chunk patch 70% | whole; then each skipped chunk again as a clip, chunk patch 60%, only if singing beats speech and rap in at least half of it |
| 4 | Clean (`clean.py`) | rules below | rules below |

**Split.** Both models in half precision: aufr33 (chunks of 352,800, overlap 4), Gabox v2 (485,100, overlap 8).

**Flags, in order.** Whole vocal stem "no instrument": nothing is split or transcribed. "Likely extraneous": both parts carry the flag, and the backing isn't checked further. Otherwise the backing is checked: "no instrument" = no backing MIDI. "Likely bad split"
is independent of these. The parts' flags are in `vocals/clean_log.json`, not in `stem_flags.json`.

**On a bad split** no skipped chunk is opened for the backing. If the lead was transcribed whole and had none opened either, its notes are used for both.

**Skipped chunks in the backing.** A clip runs from one chunk before the skipped one (which notes are still sounding) to one chunk after it (how long its last notes go on); neighbours share a clip. Only the
skipped chunk's own notes are taken. Opened in the whole backing instead, a chunk changes the ones after it.

**Rap.** PretrainedSED on the full mix and on the lead. Score = log-odds(rap) - log-odds(singing).

- *Certain moments*, where both inputs agree (1 s average, lead with voice): rap = mix above -1.0 and rap or speech over singing on the lead; singing = mix below -3.5 and singing over both.
- *10 s or more of each: learned.* 45 numbers per moment (20 MFCCs, pitch behaviour, over 1 s), logistic regression on the certain moments, a decision every 0.1 s, each change costs 0.3. Sung stretches with 0.4 s of voice become clips, from 0.15 s before the voice to 0.3 s after.
- *Otherwise: fixed rule* on the mix, 4 s average: starts above -3.5, goes on above -4.5, 5 s or more, rap chance 2% somewhere, edges from the 2 s average, the start moved to the end of a pause (0.25 s or more) within 1.5 s, 3 s of voice in it (pauses up to 3 s joined). What lies between is transcribed if it is 3 s or longer, with 1 s of voice.

**Singing in the backing** (4 s average): above 1%, gaps up to 3 s joined, reaching 14% somewhere. Notes elsewhere go.

**Clean-up**, in this order; gaps in sixteenths

| # | Rule | Value |
|---|---|---|
| 0 | Glitch chord | 12 or more notes within 30 ms: deleted |
| 0b | Held chord | 3 or more notes within 30 ms that each last 10 s or more: deleted |
| 1 | Repeats | same pitch 7 times or more, even within 0.35, under 3.5 apart: all but the first deleted, with the rest of a repeated chord (3 or more) |
| 2 | Alternating | two pitches in turn, 4 times or more each; each pitch even within 0.35, under 6.5 from its own last one: deleted |
| 2b | Slow repeats | same pitch 9 times or more, even within 0.35, under 4.5 apart: deleted |
| 3 | Silence gate | as above, on the part's input; the last 50 ms of the file count as silent too; notes cut to under 60 ms go |
| 4 | Rap / not sung | lead: nothing starts in rap, held notes stop there. Backing: only where singing is heard |
| 5 | Merges | as above |
| 6 | One note at a time (lead) | within 30 ms the highest stays; a new note cuts the old one |
| 7 | Already in the lead (backing) | same pitch, start and end within 2 ms: deleted |

**The spare, only when asked for** (`python -m pipeline.vocals.game <song>`, or `run.py ... --spare`; `game.py`): GAME medium, one note at a time, on the CPU, about 20-85 s per song. Pieces cut at silences 40 dB below loud, 8 steps, thresholds 0.2, seed 0 per song; sung notes of 60 ms or more, all at velocity 100.
The vocals have to be done first, with the same `--stems`. No backing ("no instrument"), no spare. `run.py <finished song> --spare` runs only this step, as `--steps spare` does.

- *Backing*: silence gate and duplicates only. On purpose not limited to where singing is heard, so ad-libs are in it.
- *Lead*, on bad splits instead, from the whole vocal stem: rule 4 only.

No key detection and no autotune, on purpose.

## 7. Other

dettato 2.0.1 (without its drum model) in its own environment, on the retuned stem, all labels. Then:

1. "voice" becomes "synth voice"; with a flute and a saxophone in the song, the flute's notes join the highest saxophone (soprano, alto, tenor, baritone).
2. Per instrument: silence gate, nothing after the end, duplicates (20 ms), and a pitch struck while it still sounds ends the first note.

Velocity is the model's confidence, not loudness. Bursts, octaves, repeat rules and one note at a time are left out on purpose: they delete real notes here.

## 8. Sheet music

Reads the finished MIDI and changes none of it. Positions are quarters from bar 1.

**The song map** (`song_map.py`), shared by every part. SheetSage2-Refined hears beats, bars with their time signatures, and keys (`structure.py`); the beats from the mix, the keys from the retuned mix. Then:

| Rule | Value |
|---|---|
| Beats | always follow the recording; a steady tempo is not assumed, and `tempo.py`'s isn't used |
| Counted at half or double speed | a bar as long as the main bar (within 4%) becomes one; one twice as long becomes two |
| Half bars | two of 4/8 become one of 4/4. 6/8 or 12/8, between which the model wavers: 12/8 if a 6/8 bar lasts under 1.5 s; the pairs start where it heard most of its 12/8 bars start |
| Odd bars | if one time signature covers 75% of the song: up to 4.2 bars' worth of others between its bars become main bars, when they last a whole number of them (within 0.12 bar) |
| Bar 1 | the first full bar; a shorter one before it, or notes before it, are a pickup (bar 0). A short last bar is filled up |
| Swing | the sixteenths between the eighths lie at 0.62 of the eighth or later (median, 30 hits or more; 0.67 = full swing): written straight, with "Swing 16ths" |
| Key signature | the model's; another one if it fits the notes 5 points better (50 notes or more). Fewest sharps or flats; never a double sharp or flat |

**Rhythm** (`rhythm.py`). A part's constant delay (up to 60 ms) is taken off. Each beat is divided into sixteenths or triplets, by how far its notes are from the lines and how often people write a note there (counted in 6,000 bass tabs); a beat of
triplets costs 3.5 more and needs two notes off the beat. In x/8 bars: sixteenths. A note lasts to the next one unless more than a sixteenth of rest is really heard. Values are cut so that the beats stay visible.

**Bass** (`bass.py`, `tab.py`). Of notes on the same line the lowest. Written an octave up. Tuning: standard 4-string; if 3% of the notes or more are lower, the E string down to D; if that isn't enough, 5 strings; fewer low notes go up an octave. Fingering: the cheapest way through
the part for a hand that covers four frets; a bar that returns is fingered the same.

**Drums** (`drums.py`). Five lines; hands with stems up, kick and pedal hi-hat with stems down. A hit lasts to the next one in its voice or to the end of its beat, never longer than one note value; gaps in the feet's voice stay blank.

**Guitar, piano, `other`, vocals** (`pitched.py`, `poly.py`)

| | Rule |
|---|---|
| Guitar | one voice, every chord to the next; written an octave up, with tab (`chords.py`). A chord one hand can't hold (four frets, five from the 7th on; four fingers, the first may lie across) loses doubled octaves first, then inner notes. Drop D if 3% of the notes or more are below E |
| Piano, keyboards, pads | two hands: each within 14 semitones where possible, near middle C's own side and near where it was. One staff if 92% of the notes are one hand's |
| Held notes | a second voice for notes that ring on for a quarter or more after the next one starts (4 or more in the part); all other overlaps are cut |
| `other` | `instruments.py` says for each of the 73 instruments: clef, transposition, and how many notes at once. Winds, brass: the highest; bowed strings: the two highest; basses: the lowest |
| Vocals | prefer eighths. Lead: one line, "Rap" and "Sung" where its rap bars begin and end: a bar is rap when the rap in `rap_regions.json` fills at least half of it (the app hatches the same bars). A treble clef with an 8 below if the middle note is under B flat 3. Backing: chords. The spare, where made: `vocals_<part>_spare`, one line like the lead |
| `<part>_full` | guitar and `other`, where notes were left out: all of them, without tab |

**Chords** (`harmony.py`). Tsumugi-Chords names them, from the retuned mix and the song map's beats. Each starts on the nearest counted beat; of two on one beat the longer stays. The names stand over bass, guitar, piano, lead vocals and every pitched instrument in `other` (in a transposing instrument's own key, like its notes: a B-flat tenor sax reads D for C), reduced to what a learner plays: major, minor, 7, maj7,
m7, m7b5, dim, dim7, aug, sus2, sus4, 5; tensions, sixths and slash basses are in `chords_full` and in `<part>_detailed` (bass, guitar, guitar_full, piano, vocals_lead, the pitched `other` parts and their `_full`: the same sheet with the detailed names, for the app's "Detailed chord names"). A slash bass is written into the chord's text ("G/B"), not as `<bass>`, which alphaTab ignores. `chords` is a chart of slashes with a diagram of every chord: the easiest of the open shapes and the barre shapes on the lowest three strings' roots. Its rhythm: where two or more guitar notes start
together (any note, if that is under a quarter of the places), on eighths; a sixteenth only if no strum is beside it. Without a guitar, one slash per counted beat.

**The file** (`musicxml.py`): MusicXML 4.0, one part per file; notes and tab are two staves. The main voice is always written, also in bars where only held notes sound: alphaTab loses ties otherwise.

**With lyrics** (`lyrics.py`), only when asked for (the app's "In the score" and its downloads): a copy of a part's sheet in `score/lyrics/` with the song's words (`lyrics/lyrics.json`) as lyrics on its first voice: each word on the note or rest sounding nearest to when it is sung (`timing.json`); words on the same note share it. Which words: the backing vocals' sheets (`vocals_backing*`) get the backing words (those in parentheses), none when the lyrics have no backing; every other sheet the lead's words, and backing words only where no lead line is being sung (a backing phrase that starts outside every lead line, from its first lead word to its last). Made again when the sheet or the lyrics are newer.
The notation program makes no room for words, so they are fitted where the sheet is drawn (`words.js`, on the screen and in the PDFs): after a first drawing it reads where each beat landed and how wide each word is, and gives each line's bars the widths their words need (the line keeps its width; a bar between 0.7 and 3 times its width; at least 8 px between two words; a word may reach into a neighbouring bar's free room, and up to 16 px past the line's ends). Words that would still touch within a bar become one phrase, on the bar's beat nearest the middle of where they stood. A line whose words still don't fit gives its last bars to the next line, as many as needed (a line holds at most as many bars as before: the app's "Bars", the PDF's own count). It draws again and repeats, up to four times, until nothing changes.

**PDF** (`pdf.py`), only when asked for: alphaTab draws the part in an invisible Edge or Chrome window, which prints it: vector graphics, A4 or letter, a system never split over two pages. A sheet with lyrics has its words fitted first (`words.js`, above).

## 9. Lyrics

Only when asked for, from a text (the file's tags, LRCLIB or pasted: `--source`) or by Auto transcribe. One per song, not per stem set: timed on the vocal stem of the stem set given (the one in use), kept when the other is used. A song whose vocal stem is "no instrument" has none.

1. **Auto transcribe** (`transcribe.py`, in `.venv-lyrics`): Qwen3-ASR-1.7B on the vocal stem at 16 kHz, cut by RMS-VAD into pieces of up to 30 s (onset and offset 0.1 of the loudest RMS, 1 s of silence ends a piece, 0.2 s padding); qwen-asr's own settings, no language given. Each piece's text is split into lines at its sentence ends.
2. **Tidying** (`tidy.py`), the same for every source:

| Removed | Why |
|---|---|
| anything in `[ ]` or `{ }`, whole lines and inside a line (labels, LRC time marks), and `<mm:ss.xx>` word marks | Echora Kara reads `[ ]` and `{ }` as its reading annotations and refuses the whole song on anything else |
| a line that is only a section name (Chorus, Verse, Hook, Bridge, Intro, Outro, Refrain, Pre-chorus, Interlude, Instrumental, Break, Solo; with a number, colon, brackets or stars), or a section name and a singer | it would be timed as sung words |
| a line that is only a name and a colon (up to four capitalised words) | the same; a name in front of sung words stays |
| repeat marks after a space or bracket, or alone (`x2`, `(x2)`, `×3`, `2x`), and `Repeat` / `Repeat chorus` lines | the same; nothing is expanded |
| lines without a letter or a digit | Echora Kara refuses a line of symbols |
| credits: "<credit word> by ..." (lrc, lyrics, words, music, written, composed, arranged, produced, synced, timed, transcribed, translated, subtitles, edited, mixed, mastered), "<credit word>: <a name>", Chinese, Japanese and Korean credits (作词, 作曲, 작사 ... with a colon), lines with a web address, "N Contributors" | they aren't sung |

   HTML codes are decoded, `´` and `` ` `` between letters become `'`, line ends, tabs and spaces are tidied. Parentheses, numbers, capitals, `&` and censored words stay. Blank lines become verse breaks (they change no time). On 682 LRCLIB lyrics this removed only `♪` lines (20) and a contributor's credit ("lrc by ...", 8), and fixed 2 apostrophes.
3. **Language** (`language.py`, in `.venv-echora`): Echora Kara's own rule on the lyrics (fastText lid.176; lines of two words or more vote with their letters when it is 50% sure; the sure lines must hold 60% of the letters, one language 60% of the sure ones), among en, de, fr, es, ja, ko, zh (its model card's). A song that misses the rule (vocables, two languages) takes the language with the most sure letters if it is one of those; else none. Echora Kara still decides each line's language itself, the song's is the default: in any song a clearly English line is read as English. With no language, Latin words are matched by their letters instead of their sound (on 13 test songs 98.2% of words within 300 ms instead of 98.7%).
4. **Timing** (in `.venv-echora`): Echora Kara 700M-MuQ with MuQ-large-msd-iter, the whole song on the vocal stem, in that language. Settings (its model card's): label rules v3-sung, `--min_token_ms 100 --min_letter_ms 40 --duration_pace_ratio 0.9 --vocal_activity_weight 2.0`, exact frame clock, blank-free tokens, no head, tail or offset correction; text bonus 0.4, in-line gap cost 0.2. Lines all in parentheses are decoded as backing on their own head, words in parentheses inside a line too. About 30 s per song.
5. **Words**: Echora Kara times syllables; each word of a line takes the syllables that spell its letters, in order. A word without letters (`&`, `****`) gets no time of its own.

| File in `lyrics/` | What |
|---|---|
| `lyrics.json` | `source`, `lrclib_id` (when from LRCLIB), `stems`, `language`, `language_how` (identified, leading, none), `lines`: text, start, end (seconds from the song's start), `backing`, `verse` (starts a verse), `words`: text, start, end, `backing`, `syllables` (text, start, end) |
| `lyrics_log.json` | what the tidying removed or changed, the language's shares, Echora Kara's score, words without a time, seconds |
| `raw/` | the text as given (`given.txt`), Qwen3-ASR's pieces (`transcript.json`), Echora Kara's input and output (`echora/`: `i.txt`, `o.alignment.json`, `o.ass`, `o_ruby.lrc`, `run.log`) |

## Files a song ends up with

The stems and the MIDI to use: see [README.md](README.md). Everything else a step leaves behind:

| File | From | What |
|---|---|---|
| `notebrook.json`, `video.<ext>`, `cover.<ext>`, `run.log` | the app | the model chosen (river: the stem default, canal: stem aux; songs made before 2026-12-23 say theta and omega, which the app reads the same), the file the song was made from, its title, artist and cover art (read once from the file's tags, or what the site said for a link), its video; `run.py`'s output when the app started it |
| `progress.json` | `run.py` | the run's state (running, done, failed, stopped) and every step in order: state (waiting, running, done, failed, skipped), seconds, the stems it finishes; rewritten at each change, from the run's first second. A run killed outright can't mark itself stopped: `pid` says which process to check |
| `separating.json` | separation | the share of the step that is done (0-1), counted in the chunks the models have finished; only there while it runs, for the app's progress bar |
| `run_manifest.json` | separation | models, settings, times |
| `stems/NN_6stem_*.wav`, `stems/tests/P/` | separation | the stereo run; the mono run. With the kit (`stems/NN_drumsep_*.wav`) removed by the app once the song is made; a run that needs them (stem aux, tempo, drums, flags) first makes them again from `00_original_mix.wav` (`pipeline.separate <folder> --again`: the same files, the mix and stem sets untouched) |
| `stems/tests/rebuild.json` | separation | what the rebuild took and flagged |
| `stems/tests/stem_aux/` | stem aux | six stems and `unassigned.wav` |
| `split.json`, beside the lead and backing | vocals | the backing's level against the lead. With `--stems aux` or `--out NAME` the whole split folder is a second one, ending in `_stem_aux` / `_NAME` |

| File in `midi/` | From | What |
|---|---|---|
| `tempo.json`, `tempo_correction.json` | tempo | detected tempo and its flag; one given with `--bpm` |
| `stem_flags.json` | flags | all six stems |
| `drums_log.json` | drums | file, flag, tempo, hits per drum |
| `bass_log.json`, `piano_log.json`, `guitar_log.json` | each step | flag, tuning and `daw_detune_cents`, tempo, what each rule removed, timing, chunks |
| `other_log.json` | other | flag, tuning and `daw_detune_cents`, tempo, label rules, notes per track, timing |
| `bass_muscriptor_stem_retuned.mid`, `piano_muscriptor_raw.mid`, `guitar_muscriptor_raw.mid`, `other_dettato_raw.json` | 5, 7 | raw notes: rules can be redone without the GPU (`--from-raw`; `other` does it by itself unless `--redo`) |
| `rap_regions.json`, `backing_regions.json` | vocals | rap times (`rap_s`, `rap_bars`), where no lead notes may be (`blocked_s`), where the backing sings |
| `vocals_raw/` | vocals, spare | raw notes and log (tuning, chunks, both vocal flags); `--start clean` redoes the clean-up from them. The spare's: `vocals_game_medium_*` |
| `vocals/clean_log.json` | vocals | the parts' flags, what each rule removed |
| `score/structure.json` | score | what SheetSage2-Refined heard; `--redo` listens again |
| `score/harmony.json` | score | the chords Tsumugi-Chords heard; `--redo` listens again |
| `score/song_map.json` | score | bars, beats, swing, keys |
| `score/timing.json` | score | [bar, place in the bar, ms] of every beat, for a player that moves along |
| `score/score_log.json` | score | what was tidied; notes, delay and tuning per part |
