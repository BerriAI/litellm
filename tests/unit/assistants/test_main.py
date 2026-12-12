from collections.abc import Callable
from typing import Final

import pytest

import litellm
from litellm.assistants.main import (
    add_message,
    create_assistants,
    get_assistants,
    get_messages,
    get_thread,
    run_thread,
)

UNSUPPORTED: Final = "unsupported_provider"

CASES: Final[tuple[tuple[str, Callable[[], object]], ...]] = (
    ("get_assistants", lambda: get_assistants(custom_llm_provider=UNSUPPORTED)),
    ("create_assistants", lambda: create_assistants(custom_llm_provider=UNSUPPORTED, model="gpt-4o")),
    ("get_thread", lambda: get_thread(custom_llm_provider=UNSUPPORTED, thread_id="thread-1")),
    (
        "add_message",
        lambda: add_message(custom_llm_provider=UNSUPPORTED, thread_id="thread-1", role="user", content="hello"),
    ),
    ("get_messages", lambda: get_messages(custom_llm_provider=UNSUPPORTED, thread_id="thread-1")),
    (
        "run_thread",
        lambda: run_thread(custom_llm_provider=UNSUPPORTED, thread_id="thread-1", assistant_id="assistant-1"),
    ),
)


@pytest.mark.parametrize("operation,call", CASES, ids=[case[0] for case in CASES])
def test_unsupported_provider_error_names_the_operation(operation: str, call: Callable[[], object]) -> None:
    with pytest.raises(litellm.BadRequestError) as exc_info:
        call()

    assert f"for '{operation}'" in str(exc_info.value)
    assert exc_info.value.response.request.method == operation.upper()
