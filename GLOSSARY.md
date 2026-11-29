# Transcribe

Turns a folder of audio or video recordings into transcripts, subtitles and optional notes.

## Language

### Audio

**Recording**:
One audio or video file found in the input folder; the unit that gets its own output folder.
_Avoid_: File, input, track

**Chunk**:
A consecutive slice of a recording, sent to the transcription model on its own.
_Avoid_: Part, piece, segment

**Cut**:
Where one chunk ends and the next begins, placed in the nearest silence before the target chunk length so no word is split.
_Avoid_: Split point, boundary

**Chunk offset**:
Where a chunk starts within its recording, measured from the chunks' actual lengths rather than the nominal chunk length.
_Avoid_: Chunk start, shift

### Text

**Raw transcript**:
The transcription model's text for a recording, before any LLM rewriting.
_Avoid_: Original transcript

**Clean-up**:
The LLM pass that turns the raw transcript into the readable transcript, one chunk at a time.
_Avoid_: Correction, polishing

**Notes**:
Structured Markdown study notes generated from the transcript.
_Avoid_: Summary

**Prompt override**:
A user's own system prompt for the clean-up or the notes, read from the config folder in place of the built-in one.
_Avoid_: Custom template, prompt file (on its own)

### Pipeline

**Step**:
One of the cached stages a recording goes through, in order: transcription, clean-up, notes. Redoing a step redoes every step after it.
_Avoid_: Stage, phase, pass (except "clean-up pass")

**Work folder**:
The `.work/` folder inside a recording's output folder, holding each step's cached results so an interrupted run resumes without paying twice.
_Avoid_: Temp folder, cache dir

**Manifest**:
`.work/manifest.json`: the fingerprint of the settings each step's cached result was made with. When a step's settings change, that step and the ones after it are redone.
_Avoid_: Config, settings file

**Run cost**:
What a run's API calls cost, as reported by OpenRouter, per recording and in total; a lower bound when some response carried no cost.
_Avoid_: Price, estimate

### Timing

**Word timing**:
A word of the raw transcript with its start and end time in the recording.
_Avoid_: Timestamp (on its own), token

**Segment**:
A span of the raw transcript with a start and end time, as returned by the transcription model; not used for subtitles because the default model returns one segment per chunk.
_Avoid_: Using it to mean a chunk or a cue

**Cue**:
One subtitle entry: a short run of consecutive word timings shown on screen together.
_Avoid_: Subtitle line, caption, segment
