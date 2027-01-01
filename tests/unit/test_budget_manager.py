import base64
import struct
import zlib
from pathlib import Path
from typing import Final

import pytest

import litellm
from litellm.litellm_core_utils import token_counter
from litellm.types.llms.openai import AllMessageValues

_MODEL: Final = "gpt-4o"
_CURRENT_COST: Final = 0.25
_TOOL_CALLS: Final = [
    {
        "id": "call_1",
        "type": "function",
        "function": {
            "name": "get_weather",
            "arguments": '{"city": "Paris"}',
        },
    }
]


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def _inline_png(side: int) -> str:
    header: Final = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
    return (
        "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + header + _png_chunk(b"IEND", b"")).decode()
    )


def _image_message(url: str) -> list[AllMessageValues]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image."},
                {"type": "image_url", "image_url": {"url": url, "detail": "high"}},
            ],
        }
    ]


def _prompt_cost(prompt_tokens: int) -> float:
    prompt_cost, _ = litellm.cost_per_token(model=_MODEL, prompt_tokens=prompt_tokens, completion_tokens=0)
    return prompt_cost


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> litellm.BudgetManager:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "user_cost.json").write_text(f'{{"reader": {{"current_cost": {_CURRENT_COST}}}}}', encoding="utf-8")
    return litellm.BudgetManager(project_name="projection")


def test_projected_cost_of_string_only_messages_prices_the_joined_content(manager: litellm.BudgetManager) -> None:
    messages: Final[list[AllMessageValues]] = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Hello"},
    ]
    content_cost: Final = _prompt_cost(litellm.token_counter(model=_MODEL, text="Answer briefly.Hello"))

    projected: Final = manager.projected_cost(model=_MODEL, messages=messages, user="reader")

    assert content_cost > 0, f"{_MODEL} must price the joined content above zero"
    assert projected == pytest.approx(_CURRENT_COST + content_cost)


@pytest.mark.parametrize(
    "assistant_message",
    [
        {"role": "assistant", "content": None, "tool_calls": _TOOL_CALLS},
        {"role": "assistant", "tool_calls": _TOOL_CALLS},
    ],
    ids=["null-content", "no-content-key"],
)
def test_projected_cost_prices_a_tool_call_message_without_text_content(
    manager: litellm.BudgetManager, assistant_message: AllMessageValues
) -> None:
    question: Final[AllMessageValues] = {"role": "user", "content": "What is the weather in Paris?"}
    question_only: Final = manager.projected_cost(model=_MODEL, messages=[question], user="reader")

    projected: Final = manager.projected_cost(model=_MODEL, messages=[question, assistant_message], user="reader")

    assert projected > question_only > _CURRENT_COST


def test_projected_cost_grows_with_the_size_of_an_inline_image(manager: litellm.BudgetManager) -> None:
    small: Final = manager.projected_cost(model=_MODEL, messages=_image_message(_inline_png(64)), user="reader")
    large: Final = manager.projected_cost(model=_MODEL, messages=_image_message(_inline_png(2048)), user="reader")

    assert large > small > _CURRENT_COST


def test_projected_cost_still_prices_a_message_whose_image_cannot_be_read(manager: litellm.BudgetManager) -> None:
    text_only: Final[list[AllMessageValues]] = [
        {"role": "user", "content": [{"type": "text", "text": "Describe the image."}]}
    ]
    text_cost: Final = manager.projected_cost(model=_MODEL, messages=text_only, user="reader")

    projected: Final = manager.projected_cost(
        model=_MODEL, messages=_image_message("data:image/png;base64,AAAA"), user="reader"
    )

    assert projected > text_cost > _CURRENT_COST


def test_projected_cost_prices_the_tool_calls_of_a_message_that_also_has_text(manager: litellm.BudgetManager) -> None:
    question: Final[AllMessageValues] = {"role": "user", "content": "What is the weather in Paris?"}
    plain: Final[AllMessageValues] = {"role": "assistant", "content": ""}
    calling: Final[AllMessageValues] = {"role": "assistant", "content": "", "tool_calls": _TOOL_CALLS}

    without_call: Final = manager.projected_cost(model=_MODEL, messages=[question, plain], user="reader")
    with_call: Final = manager.projected_cost(model=_MODEL, messages=[question, calling], user="reader")

    assert with_call > without_call > _CURRENT_COST


def test_projected_cost_prices_a_remote_image_without_downloading_it(
    manager: litellm.BudgetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: Final[list[object]] = []
    monkeypatch.setattr(token_counter, "get_httpx_client", lambda *args, **kwargs: downloads.append(args))
    text_only: Final[list[AllMessageValues]] = [
        {"role": "user", "content": [{"type": "text", "text": "Describe the image."}]}
    ]
    text_cost: Final = manager.projected_cost(model=_MODEL, messages=text_only, user="reader")

    projected: Final = manager.projected_cost(
        model=_MODEL, messages=_image_message("https://example.com/image.png"), user="reader"
    )

    assert projected > text_cost > _CURRENT_COST
    assert downloads == [], "a projection must not open a connection to the image host"


def test_projected_cost_sizes_an_inline_image_that_shares_a_chat_with_a_remote_image(
    manager: litellm.BudgetManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads: Final[list[object]] = []
    monkeypatch.setattr(token_counter, "get_httpx_client", lambda *args, **kwargs: downloads.append(args))
    remote: Final = _image_message("https://example.com/image.png")

    small: Final = manager.projected_cost(
        model=_MODEL, messages=remote + _image_message(_inline_png(64)), user="reader"
    )
    large: Final = manager.projected_cost(
        model=_MODEL, messages=remote + _image_message(_inline_png(2048)), user="reader"
    )

    assert large > small > _CURRENT_COST
    assert downloads == [], "a projection must not open a connection to the image host"


def test_projected_cost_of_messages_from_a_generator_matches_the_same_messages_in_a_list(
    manager: litellm.BudgetManager,
) -> None:
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": _TOOL_CALLS},
    ]
    listed: Final = manager.projected_cost(model=_MODEL, messages=messages, user="reader")

    generated: Final = manager.projected_cost(model=_MODEL, messages=(message for message in messages), user="reader")

    assert generated == listed > _CURRENT_COST


def _file_message(file_data: str, filename: str = "image.png") -> list[AllMessageValues]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe the image."},
                {"type": "file", "file": {"file_data": file_data, "filename": filename}},
            ],
        }
    ]


def test_projected_cost_grows_with_the_size_of_an_image_sent_as_inline_file_data(
    manager: litellm.BudgetManager,
) -> None:
    small: Final = manager.projected_cost(model=_MODEL, messages=_file_message(_inline_png(64)), user="reader")
    large: Final = manager.projected_cost(model=_MODEL, messages=_file_message(_inline_png(2048)), user="reader")

    assert large > small > _CURRENT_COST


def test_projected_cost_sizes_an_inline_file_whose_filename_is_a_url(manager: litellm.BudgetManager) -> None:
    filename: Final = "https://example.com/image.png"
    small: Final = manager.projected_cost(
        model=_MODEL, messages=_file_message(_inline_png(64), filename), user="reader"
    )
    large: Final = manager.projected_cost(
        model=_MODEL, messages=_file_message(_inline_png(2048), filename), user="reader"
    )

    assert large > small > _CURRENT_COST


def test_create_budget_uses_call_time_instead_of_import_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import budget_manager as budget_manager_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(litellm.BudgetManager, "_save_data_thread", lambda self: None)
    call_time: Final = 2_000_000_000.0
    monkeypatch.setattr(budget_manager_module.time, "time", lambda: call_time)

    bm: Final = litellm.BudgetManager(project_name="call-time")
    budget: Final = bm.create_budget(total_budget=10.0, user="alice", duration="daily")

    assert budget["created_at"] == call_time
    assert budget["last_updated_at"] == call_time

    bm.user_dict["alice"]["current_cost"] = 5.0
    bm.reset_on_duration("alice")
    assert bm.get_current_cost("alice") == 5.0

    explicit_time: Final = 1_900_000_000.0
    explicit_budget: Final = bm.create_budget(total_budget=10.0, user="bob", duration="daily", created_at=explicit_time)
    assert explicit_budget["created_at"] == explicit_time
    assert explicit_budget["last_updated_at"] == explicit_time
