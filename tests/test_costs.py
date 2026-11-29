import re

import pytest
from fakes import FakeClient, fail_on
from openai.types.audio import TranscriptionVerbose
from openai.types.chat import ChatCompletion

from transcribe.costs import Costs
from transcribe.openrouter import _cost


def cost_lines(output: str) -> list[str]:
    return re.findall(r"^\s*(?:total )?cost .*$", output, flags=re.M)


def test_each_recording_and_the_run_print_the_sum_of_their_calls(run, capsys):
    # 3 transcriptions × 0.001 + 3 clean-ups × 0.0002 + 1 notes × 0.0005 = 0.0041
    assert run(FakeClient(), "--notes") == 0

    assert [line.strip() for line in cost_lines(capsys.readouterr().out)] == [
        "cost $0.0041", "total cost $0.0041",
    ]


def test_the_total_adds_up_every_recording(run, recordings, sample_audio, capsys):
    (recordings / "second.mp3").write_bytes(sample_audio.read_bytes())

    assert run(FakeClient()) == 0

    lines = [line.strip() for line in cost_lines(capsys.readouterr().out)]
    assert lines == ["cost $0.0036", "cost $0.0036", "total cost $0.0072"]


def test_a_fully_cached_run_costs_nothing(run, capsys):
    assert run(FakeClient(), "--notes") == 0
    capsys.readouterr()

    client = FakeClient()
    assert run(client, "--notes") == 0

    assert client.calls == []
    assert [line.strip() for line in cost_lines(capsys.readouterr().out)] == ["total cost $0.0000"]


def test_a_missing_cost_is_never_shown_as_zero(run, capsys):
    client = FakeClient(costs={"transcription": 0.001, "cleanup": None})

    assert run(client, "--jobs", "1") == 0

    out = capsys.readouterr().out
    assert "cost ≥ $0.0030 (3 calls without cost info)" in out
    assert "total cost ≥ $0.0030 (3 calls without cost info)" in out


def test_no_cost_info_at_all_says_unknown(run, capsys):
    assert run(FakeClient(costs={}), "--raw") == 0

    assert "total cost unknown (3 calls without cost info)" in capsys.readouterr().out


def test_a_recording_that_fails_partway_still_counts_its_calls(run, capsys):
    assert run(FakeClient(transcript=fail_on({2})), "--jobs", "1") == 1

    out = capsys.readouterr().out
    assert "cost $0.0020" in out  # chunks 0 and 1 were billed; chunk 2's call raised
    assert "total cost $0.0020" in out


def test_cost_is_read_from_real_sdk_responses_where_it_is_an_extra_field():
    transcription = TranscriptionVerbose.model_validate({
        "duration": 4, "language": "en", "text": "hi",
        "usage": {"type": "duration", "seconds": 4, "cost": 0.000111},
    })
    chat = ChatCompletion.model_validate({
        "id": "x", "created": 0, "model": "m", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
        "usage": {"prompt_tokens": 24, "completion_tokens": 5, "total_tokens": 29, "cost": 3.085e-06},
    })
    no_usage = ChatCompletion.model_validate({
        "id": "x", "created": 0, "model": "m", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    })

    assert _cost(transcription) == pytest.approx(0.000111)
    assert _cost(chat) == pytest.approx(3.085e-06)
    assert _cost(no_usage) is None


def test_costs_can_be_added_from_several_threads():
    import threading

    costs = Costs()
    threads = [threading.Thread(target=lambda: [costs.add(0.001) for _ in range(1000)]) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert costs.calls == 8000
    assert costs.known == pytest.approx(8.0)
