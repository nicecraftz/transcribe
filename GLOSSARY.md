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
