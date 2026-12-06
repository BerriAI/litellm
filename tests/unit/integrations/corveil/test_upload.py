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


def test_long_tool_output_is_cut_and_images_are_left_out() -> None:
    tool_result = {"type": "tool_result", "tool_use_id": "t1", "content": "y" * 5000}
    image = {"type": "image", "source": {"type": "base64", "data": "aGk="}}
    messages = (
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": [tool_result, image]},
    )

    upload = build_upload("conv-tools", _conversation(messages), SETTINGS)

    assert upload is not None
    blocks = _lines(upload.body)[3]["message"]["content"]
    assert blocks[0]["tool_use_id"] == "t1"
    assert blocks[0]["content"] == "y" * 2000 + "\n[cut 3000 chars]"
    assert blocks[1] == {"type": "text", "text": "[image]"}


def test_system_prompts_are_left_out() -> None:
    messages = (
        {"role": "system", "content": "secret rules"},
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    )

    upload = build_upload("conv-sys", _conversation(messages), SETTINGS)

    assert upload is not None
    assert [line["type"] for line in _lines(upload.body)] == ["litellm_usage", "user", "user", "assistant"]
