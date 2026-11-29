# Notes per section for long recordings

`transcribe` makes the notes for a recording in one call, with the whole transcript.
It does not split long transcripts into sections, note each one, and merge the results.

## Why this is out of scope

The worry was that a 2–3 hour recording (40k+ tokens of transcript) would go past the
model's context limit or make the notes worse. In practice the models used for notes
have context windows of up to a million tokens, so even a full day of recordings fits
in one call with plenty of room to spare.

Splitting and merging would cost a lot for little gain:

- an extra call per section, plus a merge call that has to rebuild one coherent
  document (one title, no repeated headings, sections in order);
- a per-section cache, and a threshold that decides which path a recording takes;
- keeping the `[mm:ss]` markers from the notes timestamps intact through the merge.

If a long recording ever produces notes that are too thin, the first thing to try is a
different `--llm-model` or a notes prompt override (`~/.config/transcribe/prompts/notes.md`),
not a second notes pipeline.

## Prior requests

- #12: "Notes for long recordings are made per section and then merged"
