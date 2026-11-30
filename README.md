# transcribe

A command-line tool that takes a folder of audio or video recordings and, for each one:

1. converts and splits the audio into chunks with **ffmpeg** (16 kHz mono mp3, up to 10 minutes each,
   cut in a pause where there is one so no word is split in half);
2. transcribes every chunk with **`microsoft/mai-transcribe-2`** via [OpenRouter](https://openrouter.ai);
3. cleans up grammar, punctuation and mis-heard words with **`tencent/hy4-flash`**;
4. *(optional, `--notes`)* generates structured study notes in Markdown with the same model.

The clean-up and the notes are always written **in the language of the recording**: an Italian
lecture gives Italian notes, an English meeting gives English notes. Nothing gets translated.

## Requirements

- Python 3.12+
- [ffmpeg](https://ffmpeg.org) (it includes `ffprobe`)
- An [OpenRouter API key](https://openrouter.ai/keys)

Install ffmpeg:

```bash
brew install ffmpeg          # macOS
sudo apt install ffmpeg      # Debian / Ubuntu
winget install ffmpeg        # Windows
```

## Installation

Install it as a standalone command with [uv](https://docs.astral.sh/uv/) (recommended) or [pipx](https://pipx.pypa.io).
Either one puts `transcribe` on your `PATH` in its own isolated environment.

```bash
# straight from GitHub
uv tool install git+https://github.com/nicecraftz/transcribe

# or from a local clone
git clone https://github.com/nicecraftz/transcribe
cd transcribe
uv tool install .
```

With pipx, replace `uv tool install` with `pipx install`.

Update or uninstall it later with:

```bash
uv tool upgrade transcribe
uv tool uninstall transcribe
```

> If `transcribe` isn't found after installing, run `uv tool update-shell` (or `pipx ensurepath`) and open a new terminal.

### API key

`transcribe` looks for `OPENROUTER_API_KEY` in this order:

1. an environment variable that is already set (`export OPENROUTER_API_KEY=...`);
2. a `.env` file in the current folder or one of its parent folders;
3. the user config file `~/.config/transcribe/.env` (or `$XDG_CONFIG_HOME/transcribe/.env`).

The simplest setup is the config file, which works from any folder:

```bash
mkdir -p ~/.config/transcribe
echo 'OPENROUTER_API_KEY=sk-or-v1-...' > ~/.config/transcribe/.env
```

See [.env.example](.env.example) for the other variables you can set there.

## Usage

```bash
transcribe ~/Recordings            # transcript + cleaned-up transcript
transcribe ~/Recordings --notes    # ...plus study notes
```

| Option | What it does |
| --- | --- |
| `-n`, `--notes` | also generate structured notes (`notes.md`) |
| `--raw` | skip the clean-up pass and keep only the raw transcript (combine with `--notes` to make notes from the raw text) |
| `-o DIR` | output folder (default: `<folder>/transcripts`) |
| `-r` | include subfolders |
| `-l it` / `-l auto` | language of the audio (default: `auto`). Setting it can improve accuracy |
| `-p "Computer networks, TCP, Dijkstra"` | gives the transcription model hints: the topic, technical terms, names |
| `--chunk-minutes 5` | shorter chunks if the provider times out |
| `-j 8`, `--jobs 8` | chunks transcribed and cleaned up at the same time (default: 4, or `TRANSCRIBE_JOBS`). `-j 1` goes one at a time |
| `--redo STEP` | redo `transcription`, `cleanup` or `notes` and the steps after it, keeping earlier steps cached (e.g. `--redo notes` regenerates only the notes) |
| `--dry-run` | list the recordings, their durations, estimated chunks and whether they'd be skipped, without calling the API or writing anything (no API key needed) |
| `--force` | redo everything, even for recordings that are already done (the same as `--redo transcription`) |
| `--keep-audio` | keep the temporary audio chunks |
| `--transcribe-model`, `--llm-model` | change the models (you can also set them in `.env`) |
| `--cleanup-reasoning` | let the model reason during clean-up (or `CLEANUP_REASONING=on`). Off by default: see below |

Supported formats: mp3, wav, m4a, aac, flac, ogg, opus, webm, aiff, amr, and video files
(mp4, mov, mkv…), from which only the audio track is extracted.

## Output

```
<folder>/transcripts/<recording name>/
├── transcript_raw.md   # the text exactly as the speech-to-text model returned it
├── transcript.md       # after the clean-up pass
├── transcript.srt      # subtitles, timed from the raw transcript's word timings
├── transcript.vtt      # the same subtitles in WebVTT
├── notes.md            # structured notes (only with --notes), citing where each point is, e.g. (12:34)
└── .work/              # per-chunk cache
```

If two recordings in the same folder share a name (`lesson.mp3` and `lesson.mp4`), each one's
output folder keeps its extension (`lesson.mp3/`, `lesson.mp4/`) so they never mix.

Each chunk is saved to `.work/` as soon as it's done. If the command is interrupted (rate limit,
network), run it again and it resumes where it stopped without paying for the transcription twice.
Recordings that are already done are skipped.

If the clean-up returns much less text than it was given (under 75% for chunks of 500+ characters),
which usually means the model summarized instead of correcting, it's retried once. If it's still
short, the longer result is kept and a warning names the chunk so you can check it.

Clean-up asks the model to turn its reasoning off. For fixing punctuation and mis-heard words
it isn't needed: on the default model it makes a call about 20× slower and 10–20× costlier, and the
model starts rewriting instead of correcting. Notes keep the model's default. If a model can't turn
reasoning off, clean-up uses its default instead.

In a terminal, each step shows how it's going: transcription and clean-up get a bar with the chunks
done, the elapsed time and an estimate of the time left; the notes get a spinner that says whether
the model is still waiting, thinking or writing, with a rough count of the tokens so far. When the
API fails and the request is retried (rate limit, timeout, server error), a line says so and why.
The notes arrive as a stream: if it is cut off partway, or sends nothing for 10 minutes (30 before
the model's first words, since some models think without showing it), the notes are asked for
again from the start, up to twice. Notes that stop at the model's output limit count
as a failure rather than being saved as if complete; what arrived is kept in
`.work/notes.md.partial`, and the next run makes them again.
When the output isn't a terminal (a pipe, a log file) nothing is redrawn: each chunk gets its own
line instead.

After each recording, `transcribe` prints how long each step that did work took (`time 7:21
(transcription 2:51 · clean-up 0:48 · notes 3:42)`), and the notes line splits the model's time
into thinking and writing. The run ends with its total time.

After each recording, and at the end of the run, `transcribe` prints what the API calls cost, as
reported by OpenRouter. Cached steps make no calls, so they cost nothing. If a response carries
no cost, the total is shown as a lower bound (`≥ $0.0123`) rather than a wrong figure.

The cache also makes `--notes` something you can add later: run `transcribe folder/` first, and
when you run `transcribe folder/ --notes` only the notes get generated, from the cached transcripts.

The cache remembers the settings each step was made with (`.work/manifest.json`). If you change
one, only the affected step and the steps after it are redone, and the run says why:

| You change | Redone |
| --- | --- |
| `--transcribe-model`, `-l`, `-p`, `--chunk-minutes` | transcription, clean-up, notes |
| `--llm-model`, `--cleanup-reasoning`, or the clean-up prompt | clean-up, notes |
| the notes prompt, or `--raw` while using `--notes` | notes |

Output made by a version of `transcribe` without a manifest is trusted as it is the first time
the new version sees it: if you also changed a setting since then, use `--force` once.

## Customizing

To change the clean-up style or the notes layout without reinstalling, put your own system prompt
in the user config folder, `~/.config/transcribe/prompts/` (or `$XDG_CONFIG_HOME/transcribe/prompts/`):

| File | Replaces |
| --- | --- |
| `cleanup.md` | the clean-up instructions (`correction_system` in [prompts.py](src/transcribe/prompts.py)) |
| `notes.md` | the notes instructions and layout (`notes_system` in [prompts.py](src/transcribe/prompts.py)) |

Copy the built-in prompt from [src/transcribe/prompts.py](src/transcribe/prompts.py) as a starting
point. Write `{language_rule}` where the instruction to answer in the recording's language should
go. Other braces are left as they are. A missing or empty file means the built-in prompt is used.
The run prints which custom prompts are in use.

The transcript itself is always sent the same way, so you only control the instructions. Editing a
prompt file counts as a settings change: the next run redoes clean-up and notes (for `cleanup.md`)
or only the notes (for `notes.md`), and never re-transcribes.

### Development

```bash
uv sync
uv run transcribe ~/Recordings
uv run pytest        # offline tests: a fake OpenRouter client and tiny generated audio (needs ffmpeg)
uv run ruff check .
```
