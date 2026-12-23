# Notebrook

Notebrook takes a song apart and writes every part out for you to learn: sheet music and tab for each instrument, MIDI to rebuild it in a DAW, and a practice screen where the sheet follows the sound,
at any speed, with any part soloed or muted. Add a song file or a video of a song you own; Notebrook separates the instruments, transcribes each one and opens the song when it is done.

How it works, step by step, with every rule and number: [PIPELINE.md](PIPELINE.md).

## What it needs

- Windows 10 or 11 with an NVIDIA graphics card from the RTX 20 or GTX 16 series or newer, 6 GB or more (it was made on an RTX 3060 Laptop GPU), with a driver from version 525 on (the newest is best). The setup page checks both before fetching anything.
- **On a laptop, keep the charger plugged in while a song is made.** On battery the graphics card gets much less power: separating a 5-minute song took 12 minutes instead of 2.
- About 13 GB of disk for the install, 25 GB with the lyrics add-on, and for each song about 3 GB while it is made and 1.2 GB kept (a 5-minute song with its video).
- An internet connection for the setup: about 11 GB of downloads, under an hour at 2-3 MB/s; about 21 GB with the lyrics add-on.
- For the lyrics add-on, an NVIDIA driver from version 580 on.

## Install

1. Download the code: the zip from the latest release (or "Code", then "Download ZIP"), and unzip it into a folder of its own.
2. Double-click **Start Notebrook.bat**. Windows may warn before running a script from the internet; it is this folder's `Start Notebrook.bat`, which you can read first.
3. The first time, it gets uv (which brings its own Python) and opens a setup page in the browser. The page checks the graphics card and the disk; "Set up" then fetches the rest, each step with its progress:
   git and ffmpeg (only if the computer has none), the code of six other projects at the versions tested, Python with PyTorch, and the models. A download that breaks off is continued, and anything that
   could not be fetched is named, with "Try again". **Lyrics** is a box to tick before "Set up" (ticked unless unticked): finding a song's words, timing them to the singing and writing them down
   from it, about 11.6 GB more. Without it, the library's menu (top right, with the version) offers "Add lyrics", which sets it up at the next start. With a graphics driver older than version 580 it is left out, and the rest is set up.
4. **One step by hand: MuScriptor.** Its makers ask everyone to get it from them and accept its licence. The page links [its page](https://huggingface.co/MuScriptor/muscriptor-medium): sign in to Hugging Face (free),
   accept the licence and download MuScriptor medium's `model.safetensors` and `config.json`. Drop them on the setup page, or leave them in your Downloads folder, where the page finds them.
5. "Start Notebrook" opens the library. From then on, the start script opens it straight away. Its window is the app's: closing it stops Notebrook.

**Updating:** download the new release and unzip it over your Notebrook folder, replacing its files. Your songs, models, settings and the rest of the install stay. The next start opens the setup page, where "Set up" fetches only what the new version adds or changes (lyrics too, if the box is ticked) and checks the rest. Notebrook doesn't check for new versions itself.

Everything stays in the folder (uv, Python and the downloads in `tools/`): deleting the folder removes it. `Start Notebrook.bat --setup` opens the setup page again (it checks every file and fetches what is missing,
also after an update); `--port N` uses another port than 8770, `--no-browser` opens nothing. Notebrook runs on this computer only (127.0.0.1) and answers only its own pages.

## Using it

**The library** lists every song in `results/`, finished or being made. Add a song by dropping a sound file or a video on it (or "Add a song"), or by pasting a video link (YouTube and the other sites yt-dlp knows; an MP4 up to 1080p is fetched, named after the video): it is copied to `songs/` (with a number, "Bistro 2.mp3", if that name was used before), you choose
River (the standard separation) or Canal (an alternative for songs whose instruments bleed into each other; see "Stem default (River) or stem aux (Canal)?" below), and `run.py` makes it. One song at a time: while one is being made, no other can be added (the library says which one to wait for). While it runs, the song's closed book shows the progress and each part as it is ready;
a run that failed or was stopped can be tried again from where it stopped. A video is moved into the song's folder (`video.<ext>`) once the song is made; a song made from the command line has none unless one is put there.
A song's title, artist and cover art come from its file's tags (or, for a link, from the site), shown tidied ("Artist - Title (Official Video)" becomes Title by Artist); the cover art shows where a video would. A video whose picture never changes (an album cover with the sound) is shown as a picture: its frame becomes the cover art. Fetching from a link first asks to confirm you own the song.
Clicking a book zooms into it and unfolds it onto the sheet; the bin on a book (shown on hover) deletes the song, after asking: its folder and the app's copy of its file. A finished song's menu (its key and tempo, at the top) can make the other model ("Make Canal too") and switch between the two; the Vocals details offer the spare
(GAME; a last resort, one line only; a spare lead on "likely bad split" songs; none when no backing was heard), which then is a choice above the vocal sheet. These also run one at a time, and the song stays playable meanwhile.

**A song's practice screen.** A sticky note per part (vocals, drums, bass, guitar, piano, others), each with volume, solo and mute; the vocals' note holds lead and backing. The picked part's sheet follows the sound
(click a bar to go to its start), with Tab / Notes / Both, size and bars per line; its notes go by in the stream below the notes (in the bottom bar when the window leaves too little room there). Speed 40-100%, count-in, click, standard tuning (song menu, for songs 5 cents or more off),
repeating bars (hold the right mouse button and drag over them; a click outside them, on the sheet or the waveform, ends it, as do Escape and "Stop repeating"; Shift+arrows widen it), and downloads of sound, MIDI and sheets (PDF made when asked for; the sheets also with the lyrics under their bars). The flags show as warnings and plain pages.
**Lyrics:** "Add lyrics" (in the band over the sheet, or in the Vocals details) finds them by the song's sound and LRCLIB, writes them down from the singing (Auto transcribe), or takes them pasted; they are then timed to the singing (about a minute). The Lyrics switch in the bottom bar shows them in the top bar, the line being sung with each word marked, or in the score, under the bars (chosen in the Vocals details). Backing vocals (words in parentheses) show in italics in the top bar, beside the lead line they are sung with; in the score they are on the backing vocals' sheet, and on the other sheets only where no lead line is sung. The band's × hides it for good; that and the lyrics' place are kept in `tools/settings.json`.
The leftovers that fit no part (`unassigned.wav`) aren't played.

Clicking the waveform goes to the nearest bar's start; the bar along the bottom of the video goes exactly where it is dragged. A click on the video, or its button in the middle, plays or pauses.

Keys: space plays and pauses (and does nothing else), left and right go a bar back or on.

## Only songs you own

Notebrook may only transcribe songs you own, and only for non-commercial use: MuScriptor's terms, accepted on its page, forbid transcribing music without the rights to it, also privately, and several models'
licences rule out commercial use (below).

## From the command line

The app runs these same steps; from the command line they also work on their own (use `.venv/Scripts/python`, made by the setup).

```sh
.venv/Scripts/python run.py songs/<song>.wav                       # everything (mp3, flac ... also work)
.venv/Scripts/python run.py songs/<song>.wav --bpm 94              # with the real tempo, if you know it
.venv/Scripts/python run.py results/<folder> --steps bass,vocals   # some steps again
.venv/Scripts/python run.py results/<folder> --stems aux           # the same song from stem aux (below) -> midi/stem_aux/
```

Steps: `separate`, `aux`, `tempo`, `drums`, `flags`, `bass`, `piano`, `guitar`, `vocals`, `spare`, `other`, `score`, `lyrics` (`aux`, `spare` and `lyrics` only when asked for). A 5-minute song takes about 8 minutes on an RTX 3060 Laptop, with no other program using the GPU; the vocals are about 4 of those, and more when a song mixes rap and singing.

Other formats are converted to `songs/<song>.wav`, a `.wav` at another rate than 44.1 kHz to `songs/<song>_44100.wav`. If that file is already there, it is used as it is: give a different song a different name.
`--out NAME` writes the MIDI to `midi/NAME/` instead, to try something beside the real files.

The app removes the separation's two runs and the drum kit (`stems/NN_6stem_*.wav`, `stems/NN_drumsep_*.wav`, `stems/tests/P/`) once a song is made: about 1.9 GB of a 5-minute song's 3. Only the steps up to the drums and stem aux read them, and `run.py` makes them again from the song's own mix when one of those steps runs, as when the other model is made later (a few minutes more). The command line never removes them.

### What you get, in `results/<date_time_song>/`

| | Files |
|---|---|
| Progress of the run | `progress.json`: each step's state and seconds, while it runs and after |
| Reference mix | `stems/00_original_mix.wav` |
| Stems | `stems/tests/MS-chain-AB-HL16FWbGR-W3Vg4-noAp/` ("stem default"): vocals, drums, bass, guitar, piano, other, and `unassigned.wav` (leftovers that fit no stem) |
| Drum kit | `stems/NN_drumsep_*.wav`: kick, snare, toms, hi-hat, ride, crash (the app removes these, below) |
| Lead and backing vocals | `stems/tests/vocal_split_mm_aufr33+gabox2/` |
| Drums | `midi/drums_boost_c.mid` (after `--bpm`: `drums_boost_c_<bpm>bpm.mid`) |
| Bass | `midi/bass_muscriptor_stem_clean.mid` |
| Piano, guitar | `midi/piano_muscriptor_clean.mid`, `midi/guitar_muscriptor_clean.mid`; `..._labels.mid` = one track per kind of instrument |
| Other | `midi/other_dettato.mid`, one track per instrument |
| Vocals | `midi/vocals/vocals_lead.mid`, `vocals_backing.mid` |
| Lyrics, when asked for | `lyrics/lyrics.json`: every line, word and syllable with its time (below) |
| Sheet music | `midi/score/<part>.musicxml`: drums, bass and guitar (with tab), piano, one per instrument in `other`, lead and backing vocals, and a chord chart to strum (`chords`). Opens in MuseScore and other notation programs |

### In the DAW

1. Set the project to the song's BPM (`python -m pipeline.tempo results/<folder> --show`) and turn Warp off. Every stem and MIDI file starts at bar 1 and lines up.
2. Detune the pitched instruments by the song's `daw_detune_cents` (one value per song, in `midi/bass_log.json`, `piano_log.json`, `guitar_log.json` and `other_log.json`; for the vocals in `midi/vocals_raw/vocals_muscriptor_log.json`): the notes are on whole semitones, the recording may not be.
3. Check the tempo by ear: line up an early beat with the metronome, then jump near the end. If it has drifted:
   `python -m pipeline.tempo results/<folder> --bpm <real tempo>`, then run bass, piano, guitar, vocals and other again (and the spare and stem aux, if you made them; the command lists every file still at the old tempo).

### The sheet music

Made from the finished MIDI, which it doesn't change. It is simplified to be read and played: rhythms are rounded, overlaps shortened, and notes a player can't play together are left out; where that happens on the guitar or in `other`, `<part>_full.musicxml` has them all.
Wind instruments are written in their own key. Its bar 1 is the song's first full bar, not the start of the file, so its bar numbers differ from the DAW's.
`timing.json` beside it says when every beat sounds.

As PDF, only when asked for (5 s for a song with 12 parts; needs Edge, which Windows has, or Chrome): `python -m pipeline.score.pdf results/<folder>`, with `--parts bass,chords` for some and `--paper letter` for US paper. They are written beside the MusicXML files.

### Flags

Information only; nothing stops on them.

| Flag | Meaning | Where |
|---|---|---|
| no instrument | the stem is empty; no MIDI is made (drums: a file without hits) | `midi/stem_flags.json` |
| likely extraneous | the stem is probably only bleed; its MIDI is made, distrust it | `midi/stem_flags.json` |
| CHECK BY EAR | the tempo may be wrong | `check_by_ear` in `midi/tempo.json` |
| likely bad split | lead and backing vocals couldn't be told apart; both come from the whole vocal stem | `bad_split` in `midi/vocals/clean_log.json` |

The first two can also apply to the backing vocals alone: see `flags` in `midi/vocals/clean_log.json`; a "no instrument" backing just has no file.

### The spare vocal part

Not made unless you ask: `run.py results/<folder> --steps spare` (about 20-85 s per song), or `--spare` with a new song. The vocals have to be done first.

- `midi/vocals/vocals_backing_aux_game_medium.mid` is **a last resort, only for when a lot of the backing vocals are missing** from `vocals_backing.mid`. (An empty backing can be right: ad-libs get no notes.) It writes **a single line only**, so no harmonies, and it isn't filtered: ad-libs get notes too.
- On "likely bad split" songs it is `midi/vocals/vocals_lead_aux_game_medium.mid` instead, for when the lead is wrong.

### Lyrics

Not made unless you ask, from lyrics you give or by transcribing the vocals:

```sh
.venv/Scripts/python run.py results/<folder> --steps lyrics --lyrics lyrics.txt     # your lyrics, one sung line per line
.venv/Scripts/python run.py results/<folder> --steps lyrics --lyrics transcribe     # Qwen3-ASR writes them first
```

Echora Kara times every line, word and syllable on the vocal stem (about 30 s; transcribing first adds 15-60 s), in the song's language, identified from the lyrics (English, German, French, Spanish, Japanese, Korean or Chinese; a song mixing two takes the one with most of the words). The result is `lyrics/lyrics.json`, one per song (`--stems aux` times it on stem aux's vocals).
Lines in parentheses are taken as backing vocals, and so are words in parentheses inside a line. Before timing, the text is tidied: anything in square or curly brackets ("[Chorus]"), lines that only name a section or a singer ("Verse 2:", "Kokayi:"), repeat marks ("x2", "Repeat chorus"), credits ("Lyrics by ...", "作词 : ...", web addresses) and lines without letters ("♪") are removed. A repeat can't be timed unless it is written out.
`--lyrics-source tags|lrclib|pasted` and `--lyrics-id` (an LRCLIB entry's number) are kept in `lyrics.json`. This step is the lyrics add-on (`install.py --lyrics`): `.venv-lyrics`, `.venv-echora`, `third_party/echora-kara` with its resources, the three models in `models/lyrics/` and `tools/fpcalc/`. The app finds lyrics from the file's tags, AcoustID and LRCLIB; when used, it sends a fingerprint of the song and its length to AcoustID, and a title and artist to LRCLIB, nothing else.

### Stem default (River) or stem aux (Canal)?

The app calls them River and Canal. Use the stem default. Stem aux is for a song where the default's stems bleed into each other and sound unclear: it separates single instruments more cleanly, but more often puts a whole
instrument in the wrong stem. With `--stems aux` all instruments are transcribed from it, the drums excepted: their MIDI always comes from the same separate drum stem and kit.

### Installing without the start script

It needs [uv](https://docs.astral.sh/uv/) and curl (Windows has it). git and ffmpeg are fetched into `tools/` if the computer has none; `run.py` then needs `tools/ffmpeg/bin` on the PATH (the start script puts it there).

```sh
python install.py            # git and ffmpeg if missing, third-party code, two Python environments, models, a graphics card test; run again any time, it only fetches what is missing
                             # (about 11 GB of downloads, under an hour on 2-3 MB/s; a download that breaks off is tried again and continued)
python install.py --check    # only report
python install.py --lyrics   # with the lyrics add-on from now on (about 10.5 GB more to fetch); --no-lyrics: without it
```

MuScriptor's weights are downloaded by hand, because its licence has to be accepted: get `model.safetensors` and `config.json` from
https://huggingface.co/MuScriptor/muscriptor-medium and put them in `models/muscriptor/medium/`.

## Licences

Notebrook's own code is under the MIT licence ([LICENSE](LICENSE)). It includes no model and no other project's code except where noted below: the setup fetches each from its makers' own page, under their
licences. Licences were read at their sources on 2026-12-20.

| Model or code | What it does here | Licence |
|---|---|---|
| [BS-RoFormer-SW (6stem)](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed) | separates the instruments | no licence stated |
| [DrumSep](https://github.com/openmirlab/mdxnet-infer) (aufr33, jarredou) | separates the drum kit | no licence stated |
| aufr33 / viperx karaoke ([copy used](https://github.com/nomadkaraoke/python-audio-separator)) | lead and backing vocals | no licence stated |
| [Gabox karaoke v2](https://huggingface.co/GaboxR67/MelBandRoformers) | lead and backing vocals | no licence stated |
| [Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) | runs the separation models | MIT |
| [ADTOF](https://github.com/MZehren/ADTOF) | drum hits | weights CC BY-NC-SA 4.0 (non-commercial) |
| [ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch) | runs ADTOF | no licence: fetched by the setup, never included |
| [drum2midi](https://github.com/miraer/drum2midi) | drum velocity | MIT (its notice is in `pipeline/drums.py`); trained on the Groove MIDI Dataset, CC BY 4.0 |
| [MuScriptor](https://huggingface.co/MuScriptor/muscriptor-medium) | bass, piano, guitar, vocals | code MIT; weights CC BY-NC 4.0 (non-commercial) and its terms of use |
| [dettato](https://github.com/kobimusic/dettato) | the other instruments | Apache 2.0 |
| [Beat This!](https://github.com/CPJKU/beat_this) | tempo | MIT |
| [PretrainedSED](https://github.com/fschmid56/PretrainedSED) (BEATs) | finds rap | code MIT; the weights state nothing separate |
| [SheetSage2-Refined](https://github.com/anime-song/SheetSage2-Refined) | beats, bars and keys of the sheets | code MIT; weights CC BY-NC 4.0 (non-commercial) |
| [Tsumugi-Chords](https://github.com/anime-song/Tsumugi-Chords) | chords | code MIT; weights CC BY-NC 4.0 (non-commercial) |
| [GAME](https://github.com/openvpi/GAME) | the spare vocal part | MIT; the weights state nothing separate. It forbids making someone's singing or speech without their consent |
| [alphaTab](https://github.com/CoderLine/alphaTab) 1.9.0 | draws the sheets and PDFs | MPL-2.0; its credit on the page stays. Its music font Bravura: SIL OFL |
| [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) | slows and retunes the sound | MIT; the copy in `app/static/vendor/` carries one fix of ours |
| [Instrument Sans](https://github.com/Instrument/instrument-sans) | the app's typeface | SIL OFL (`app/static/fonts/OFL.txt`) |
| [yt-dlp](https://github.com/yt-dlp/yt-dlp) | fetches a song from a video link | Unlicense (public domain); what it fetches stays its owners' |
| [Echora Kara](https://github.com/hcx-labs/echora-kara) ([700M-MuQ weights](https://huggingface.co/hcxlabs/echora-kara-700m-muq)) | times the lyrics (add-on) | code AGPL-3.0: fetched by the setup, never included; weights CC BY-NC 4.0 (non-commercial) |
| [MuQ-large-msd-iter](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) | Echora Kara's listening model (add-on) | CC BY-NC 4.0 (non-commercial) |
| [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Auto transcribe (add-on) | Apache 2.0 (the model and the qwen-asr package) |
| [espeak-ng](https://github.com/espeak-ng/espeak-ng) 1.52.0 | pronunciations for the timing (add-on) | GPLv3 |
| [CMU Pronouncing Dictionary](https://github.com/nltk/nltk_data), [fastText lid.176](https://fasttext.cc/docs/en/language-identification.html), [JmdictFurigana](https://github.com/Doublevil/JmdictFurigana), [KANJIDIC2](https://www.edrdg.org/kanjidic/kanjidic2.html) | English pronunciations, the lyrics' language, Japanese readings (add-on) | BSD-style; CC BY-SA 3.0; CC BY-SA 4.0 (EDRDG); CC BY-SA 4.0 (EDRDG) |
| [Chromaprint](https://github.com/acoustid/chromaprint) (fpcalc 1.6.2) | the song's fingerprint for AcoustID (add-on) | MIT, with parts of FFmpeg: LGPL 2.1 as a whole |

The tools the setup fetches keep their own licences: uv (MIT or Apache 2.0), MinGit (GPLv2) and the FFmpeg build (GPLv3), from their makers' releases; so do the Python packages, among them praat-parselmouth (GPLv3)
and soxr (LGPL).
