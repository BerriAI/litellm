import gzip
import json
import random
from types import MappingProxyType

import pytest

from litellm.integrations.corveil.upload import build_upload, keys_by_email
from litellm.types.integrations.corveil import Conversation, CorveilSettings

NOW = 1_760_000_000.0
SETTINGS = CorveilSettings(
    api_key="sk-citadel-TESTTESTTEST", keys_by_email=MappingProxyType({}), url="https://corveil.test"
)


def _conversation(messages: tuple[object, ...], final: str = "done") -> Conversation:
    return Conversation(
        messages=messages,
        times=tuple(NOW + index for index in range(len(messages))),
        final=final,
        final_ts=NOW + len(messages),
        email="dana@example.com",
        key_alias="",
        team_alias="",
        provider="openai",
        call_type="acompletion",
        models=("gpt-5",),
        calls=len(messages),
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        cost=None,
        last_seen=NOW,
    )


def _lines(body: bytes) -> list[dict[str, object]]:
    return [json.loads(line) for line in gzip.decompress(body).decode().splitlines()]


@pytest.mark.parametrize("raw", ["[]", "null", "1", "true", '"x"', "{bad", ""])
def test_a_keys_by_email_that_is_not_a_json_object_is_ignored(raw: str) -> None:
    assert dict(keys_by_email(raw)) == {}


def test_keys_by_email_keeps_string_keys_and_matches_emails_in_any_case() -> None:
    raw = json.dumps(
        {" Dana@Example.com ": " sk-citadel-TESTTESTTEST ", "erin@example.com": 7, "fay@example.com": "  "}
    )

    assert dict(keys_by_email(raw)) == {"dana@example.com": "sk-citadel-TESTTESTTEST"}


def test_a_long_conversation_keeps_its_usage_and_opening_turn_and_says_it_was_cut() -> None:
    turns = tuple(
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"turn {index} " + random.Random(index).randbytes(1000).hex(),
        }
        for index in range(200)
    )
    settings = CorveilSettings(
        api_key="sk-citadel-TESTTESTTEST",
        keys_by_email=MappingProxyType({}),
        url="https://corveil.test",
        max_upload_bytes=4000,
    )

    upload = build_upload("conv-long", _conversation(turns), settings)

    assert upload is not None
    assert upload.params["truncated"] == "true"
    lines = _lines(upload.body)
    assert lines[0]["type"] == "litellm_usage"
    assert lines[1]["message"]["content"].startswith("turn 0 ")
    assert len(lines) - 1 == upload.turns < len(turns) + 1
    assert upload.params["event_count"] == str(len(lines))


def _numbered_turns(count: int) -> tuple[dict[str, str], ...]:
    return tuple(
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"turn {index} " + random.Random(index).randbytes(1000).hex(),
        }
        for index in range(count)
    )


def _settings_with_upload_limit(max_upload_bytes: int) -> CorveilSettings:
    return CorveilSettings(
        api_key="sk-citadel-TESTTESTTEST",
        keys_by_email=MappingProxyType({}),
        url="https://corveil.test",
        max_upload_bytes=max_upload_bytes,
    )


def _turn_numbers(body: bytes) -> list[int]:
    """The number of each recorded turn in the body, skipping the usage line and the latest answer."""
    return [int(str(line["message"]["content"]).split()[1]) for line in _lines(body)[1:-1]]


def test_a_conversation_under_the_byte_limit_is_sent_whole() -> None:
    turns = _numbered_turns(10)

    upload = build_upload("conv-whole", _conversation(turns), _settings_with_upload_limit(10_000_000))

    assert upload is not None
    assert "truncated" not in upload.params
    assert upload.turns == len(turns) + 1
    assert _turn_numbers(upload.body) == list(range(len(turns)))


def test_a_cut_keeps_the_opening_turn_and_the_newest_turns_in_order() -> None:
    turns = _numbered_turns(200)

    upload = build_upload("conv-cut", _conversation(turns), _settings_with_upload_limit(20_000))

    assert upload is not None
    assert upload.params["truncated"] == "true"
    assert len(upload.body) <= 20_000
    numbers = _turn_numbers(upload.body)
    assert len(numbers) > 4
    assert numbers == [0, *range(len(turns) - len(numbers) + 1, len(turns))]
    assert _lines(upload.body)[-1]["message"] == {"role": "assistant", "content": [{"type": "text", "text": "done"}]}


def test_a_limit_no_turn_fits_under_still_sends_the_opening_turn_and_the_latest_answer() -> None:
    turns = _numbered_turns(200)

    upload = build_upload("conv-tiny", _conversation(turns), _settings_with_upload_limit(1))

    assert upload is not None
    assert upload.params["truncated"] == "true"
    assert upload.turns <= 4
    numbers = _turn_numbers(upload.body)
    assert numbers[0] == 0
    assert numbers[1:] == list(range(len(turns) - len(numbers) + 1, len(turns)))
    assert _lines(upload.body)[-1]["message"] == {"role": "assistant", "content": [{"type": "text", "text": "done"}]}


def test_system_prompts_are_left_out() -> None:
    messages = (
        {"role": "system", "content": "secret rules"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    )

    upload = build_upload("conv-sys", _conversation(messages), SETTINGS)

    assert upload is not None
    assert [line["type"] for line in _lines(upload.body)] == ["litellm_usage", "user", "user", "assistant"]
