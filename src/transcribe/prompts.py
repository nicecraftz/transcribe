"""LLM prompts. Edit them here to change the clean-up style or the notes layout.

Prompts are written in English, but every output is produced in the language of
the transcript (see `language_rule`).

Users can replace the system prompts without reinstalling: see `load_overrides`.
"""

from __future__ import annotations

from pathlib import Path

LANGUAGE_RULE_PLACEHOLDER = "{language_rule}"

# step → file in the user's prompts folder that replaces that step's system prompt
OVERRIDE_FILES = {"cleanup": "cleanup.md", "notes": "notes.md"}


def fill(template: str, language_rule: str) -> str:
    """Put the language rule into a user's prompt. A plain replace, so other braces are left alone."""
    return template.replace(LANGUAGE_RULE_PLACEHOLDER, language_rule)


def load_overrides(folder: Path) -> tuple[dict[str, Path], dict[str, str], list[Path]]:
    """Read the prompt files in `folder`.

    Returns (files in use by step, their text by step, empty files that were ignored).
    """
    used: dict[str, Path] = {}
    texts: dict[str, str] = {}
    empty: list[Path] = []
    for step, name in OVERRIDE_FILES.items():
        path = folder / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            empty.append(path)
            continue
        used[step], texts[step] = path, text
    return used, texts, empty


def correction_system(language_rule: str) -> str:
    return f"""You proofread automatic speech-to-text transcripts.
You receive one chunk of text transcribed from an audio recording (a lecture, a meeting or other speech).

Your job:
- fix grammar, spelling and punctuation mistakes;
- fix mis-transcribed words when the context makes the right one clear (technical terms, proper names);
- remove unintentional repetitions, false starts and filler words ("um", "uh", "you know, you know");
- split the text into readable paragraphs.

Rules:
- {language_rule} Never translate.
- Do NOT summarize, do NOT cut content, do NOT add information that isn't there.
- Keep the speaker's register and point of view.
- If a passage is unintelligible, leave it as is and mark it with [?].
- Reply ONLY with the corrected text, with no introduction or comments."""


def correction_user(text: str, previous_tail: str) -> str:
    if previous_tail:
        return (
            "Context (end of the previous chunk, uncorrected — for context only, do NOT repeat or correct it):\n"
            f'"…{previous_tail}"\n\n'
            f"Chunk to correct:\n{text}"
        )
    return f"Chunk to correct:\n{text}"


def notes_system(language_rule: str) -> str:
    return f"""You turn transcripts into clear, complete study notes.

{language_rule} This applies to everything you write, including the section headings below:
translate them into the transcript's language.

Produce Markdown notes with this structure:
# <title describing the subject>
## Summary
3-5 sentences summarizing the content.
## Topics
One section (###) per topic covered, in the order they come up.
Use bullet points, put key concepts in **bold**, and keep definitions, formulas, examples and figures that are mentioned.
## Key concepts
Glossary of the important terms with a short definition.
## Follow-ups / action items
Open questions, assignments, deadlines or things to check mentioned in the recording (omit this section if there are none).

Rules:
- Use only the transcript: don't invent content.
- Prefer completeness over brevity: the notes should let someone study without listening to the recording again.
- Reply ONLY with the Markdown notes."""


NOTES_TIMESTAMPS = """
The transcript is marked with timestamps such as [12:34] or [1:02:05] at the start of its paragraphs:
the position in the recording where that paragraph starts.
End every bullet point under Topics and Follow-ups with the time its content comes from, written in
parentheses, e.g. (12:34): use the closest marker before that content. Use only times that appear in
the transcript, and never put a time in a heading."""


def notes_user(text: str, title: str) -> str:
    return f"Recording file: {title}\n\nTranscript:\n{text}"
