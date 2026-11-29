import subprocess

import pytest

from transcribe import audio
from transcribe.audio import cut_times, search_window


def test_the_cut_moves_back_to_the_middle_of_a_silence_in_the_window():
    assert cut_times(1200, [(590, 592)], 600, 30) == [591, 1191]


def test_without_a_silence_in_the_window_the_cut_stays_at_the_fixed_time():
    assert cut_times(1500, [(100, 101), (560, 565)], 600, 30) == [600, 1200]


def test_a_silence_after_the_target_is_never_used_so_no_chunk_is_too_long():
    cuts = cut_times(1300, [(605, 606), (1190, 1210)], 600, 30)

    assert cuts[0] == 600
    edges = [0, *cuts, 1300]
    assert all(b - a <= 600 for a, b in zip(edges, edges[1:], strict=False))


def test_only_the_part_of_a_silence_inside_the_window_counts():
    assert cut_times(700, [(595, 610)], 600, 30) == [597.5]


def test_the_closest_silence_to_the_target_wins():
    assert cut_times(700, [(575, 576), (590, 592)], 600, 30) == [591]


def test_the_next_target_is_measured_from_the_actual_cut():
    assert cut_times(1250, [(580, 582)], 600, 30) == [581, 1181]


def test_short_recordings_are_not_cut():
    assert cut_times(599, [(100, 200)], 600, 30) == []


def test_the_window_is_ten_percent_of_the_chunk_length_up_to_thirty_seconds():
    assert search_window(600) == 30
    assert search_window(60) == 6


def tone_silence_tone(path, tone1=5.0, silence=1.0, tone2=4.0):
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={tone1}",
         "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=mono:d={silence}",
         "-f", "lavfi", "-i", f"sine=frequency=440:duration={tone2}",
         "-filter_complex", "[0][1][2]concat=n=3:v=0:a=1", str(path)],
        check=True,
    )
    return path


def test_silences_are_detected(tmp_path):
    [(start, end)] = audio.detect_silences(tone_silence_tone(tmp_path / "a.wav"))

    assert start == pytest.approx(5.0, abs=0.05)
    assert end == pytest.approx(6.0, abs=0.05)


def test_the_real_split_cuts_inside_the_silence(tmp_path):
    src = tone_silence_tone(tmp_path / "a.wav")

    # 6 s chunks → window [5.4, 6.0], inside the silence at 5.0–6.0 → cut at ~5.7 s instead of 6 s
    chunks = audio.split_audio(src, tmp_path / "chunks", 0.1)

    assert len(chunks) == 2
    first = audio.duration_seconds(chunks[0])
    assert 5.0 < first < 6.0
    assert first == pytest.approx(5.7, abs=0.1)
