from pathlib import Path

import pytest
from fakes import FakeClient

from transcribe.pipeline import output_folders

SRC = Path("/in")
OUT = Path("/in/transcripts")


def folders(*names: str) -> dict[str, str]:
    mapping = output_folders([SRC / n for n in names], SRC, OUT)
    return {str(r.relative_to(SRC)): str(f.relative_to(OUT)) for r, f in mapping.items()}


def test_recordings_without_a_clash_keep_their_folder_name():
    assert folders("lesson.mp3", "meeting.m4a", "sub/lesson.mp4") == {
        "lesson.mp3": "lesson",
        "meeting.m4a": "meeting",
        "sub/lesson.mp4": "sub/lesson",
    }


def test_clashing_names_keep_their_extension():
    assert folders("lesson.mp3", "lesson.mp4", "other.wav") == {
        "lesson.mp3": "lesson.mp3",
        "lesson.mp4": "lesson.mp4",
        "other.wav": "other",
    }


def test_names_that_differ_only_in_case_clash():
    assert folders("Lesson.wav", "lesson.mp3") == {"Lesson.wav": "Lesson.wav", "lesson.mp3": "lesson.mp3"}


def test_a_clash_that_cannot_be_resolved_stops_the_run():
    # lesson.mp3 keeps its extension because of lesson.mp4; lesson.mp3.wav is named lesson.mp3 anyway
    with pytest.raises(SystemExit, match=r"lesson\.mp3 and lesson\.mp3\.wav would share"):
        folders("lesson.mp3", "lesson.mp4", "lesson.mp3.wav")


def test_two_recordings_with_the_same_name_get_separate_outputs_and_caches(run, recordings, sample_audio):
    (recordings / "lecture.mp4").write_bytes(sample_audio.read_bytes())
    client = FakeClient()

    assert run(client) == 0

    assert len(client.of("transcription")) == 6
    root = recordings / "transcripts"
    assert sorted(p.name for p in root.iterdir()) == ["lecture.mp3", "lecture.mp4"]
    assert (root / "lecture.mp3" / "transcript.md").exists()
    assert (root / "lecture.mp4" / "transcript.md").exists()
