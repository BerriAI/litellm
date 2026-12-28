import asyncio, concurrent.futures, datetime, httpx, importlib, json, litellm, logging, os, pytest, sys, threading
import types


from litellm.integrations.helicone import HeliconeLogger
from litellm.llms.custom_httpx.http_handler import HTTPHandler
from collections.abc import Iterator
from pathlib import Path
from typing import Final
from litellm.litellm_core_utils import litellm_logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.model_cost_table import publish
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from unittest.mock import MagicMock


def _claude_mapping(messages, response_obj):
    logger = HeliconeLogger.__new__(HeliconeLogger)
    return logger.claude_mapping(model="gpt-5.6", messages=messages, response_obj=response_obj)


@pytest.fixture()
def anthropic_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Stub the anthropic module unconditionally: the SDK may be absent (it lives in the
    proxy-runtime extra), and the tests/unit/llms/anthropic test package can
    shadow it on sys.path, so an import probe proves nothing about the real SDK.
    """
    stub = types.ModuleType("anthropic")
    stub.HUMAN_PROMPT = "\n\nHuman:"
    stub.AI_PROMPT = "\n\nAssistant:"
    monkeypatch.setitem(sys.modules, "anthropic", stub)


@pytest.mark.usefixtures("anthropic_prompts")
def test_claude_mapping_serializes_custom_tool_calls():
    response_obj = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_c",
                            "type": "custom",
                            "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"},
                        },
                        {
                            "id": "call_f",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }
    mapped = _claude_mapping([{"role": "user", "content": "hi"}], response_obj)
    tool_use_blocks = [b for b in mapped["content"] if b["type"] == "tool_use"]
    assert {"type": "tool_use", "id": "call_c", "name": "ApplyPatch", "input": "*** Begin Patch"} in tool_use_blocks
    assert {"type": "tool_use", "id": "call_f", "name": "read_file", "input": '{"path": "a.py"}'} in tool_use_blocks


@pytest.mark.usefixtures("anthropic_prompts")
def test_claude_mapping_puts_server_tool_calls_first_as_tool_use_blocks():
    response_obj: Final = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_f",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                        },
                    ],
                    "provider_specific_fields": {
                        "server_tool_calls": [
                            {
                                "id": "srvtoolu_01",
                                "type": "function",
                                "function": {"name": "web_search", "arguments": '{"query": "persimmon"}'},
                            }
                        ]
                    },
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2},
    }
    mapped: Final = _claude_mapping([{"role": "user", "content": "hi"}], response_obj)
    assert mapped["content"] == [
        {"type": "tool_use", "id": "srvtoolu_01", "name": "web_search", "input": '{"query": "persimmon"}'},
        {"type": "tool_use", "id": "call_f", "name": "read_file", "input": '{"path": "a.py"}'},
    ]


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)

@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)

_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}

@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield

@pytest.fixture
def helicone_global_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Path]:
    root_logger: Final = logging.getLogger()
    original_handlers: Final = tuple(root_logger.handlers)
    original_level: Final = root_logger.level
    try:
        root_logger.setLevel(logging.DEBUG)
        logging.basicConfig(level=logging.DEBUG)
        monkeypatch.setattr(litellm, "num_retries", 3)
        monkeypatch.setattr(litellm, "success_callback", ["helicone"])
        monkeypatch.setenv("HELICONE_DEBUG", "True")
        monkeypatch.setenv("LITELLM_LOG", "DEBUG")
        yield tmp_path
    finally:
        added_handlers: Final = tuple(
            handler for handler in root_logger.handlers if handler not in original_handlers
        )
        root_logger.handlers = list(original_handlers)
        root_logger.setLevel(original_level)
        for handler in added_handlers:
            handler.close()

def pre_helicone_setup(log_path: Path) -> None:
    """
    Set up the logging for the 'pre_helicone_setup' function.
    """
    import logging

    logging.basicConfig(filename=log_path, level=logging.DEBUG)
    logger = logging.getLogger()

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)

class _HeldHeliconeApi:
    """Helicone's HTTP API, answering each log only once the test releases it."""

    def __init__(self) -> None:
        self.release: Final = threading.Event()
        self.received: Final = threading.Semaphore(0)
        self.timeline: Final[list[str]] = []  # mutable-ok: appended by the logging threads and the test

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.release.wait()
        self.timeline.append("released log")
        self.received.release()
        return httpx.Response(200, request=request)


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown", "helicone_global_state")
def test_helicone_logging_async(helicone_global_state: Path, monkeypatch: pytest.MonkeyPatch):
    pre_helicone_setup(helicone_global_state / "helicone.log")
    helicone: Final = _HeldHeliconeApi()
    monkeypatch.setattr(
        litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(helicone.answer)))
    )
    monkeypatch.setenv("HELICONE_API_KEY", "<API_KEY>")
    monkeypatch.delenv("HELICONE_MOCK", raising=False)
    monkeypatch.setattr(litellm_logging, "heliconeLogger", HeliconeLogger())
    litellm.success_callback = ["helicone"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as completions_thread:
        completions: Final = completions_thread.submit(lambda: asyncio.run(make_async_calls()))
        try:
            responses: Final = completions.result(timeout=30)
            helicone.timeline.append("completions returned")
        except concurrent.futures.TimeoutError:
            pytest.fail("completions did not return while Helicone held its replies")
        finally:
            helicone.release.set()
    logs_received: Final = [helicone.received.acquire(timeout=10) for _ in responses]

    assert [response.choices[0].message.content for response in responses] == [
        "It's simple to use and easy to get started"
    ] * 5
    assert logs_received == [True] * 5, f"Helicone received {logs_received.count(True)} of 5 logs"
    assert helicone.timeline == ["completions returned"] + ["released log"] * 5


async def make_async_calls():
    return await asyncio.gather(*(create_async_task() for _ in range(5)))


def create_async_task(**completion_kwargs):
    completion_args = {
        "model": "azure/gpt-4.1-mini",
        "api_version": "2024-02-01",
        "messages": [{"role": "user", "content": "This is a test"}],
        "max_tokens": 5,
        "temperature": 0.7,
        "timeout": 5,
        "user": "helicone_latency_test_user",
        "mock_response": "It's simple to use and easy to get started",
    }
    completion_args.update(completion_kwargs)
    return asyncio.create_task(litellm.acompletion(**completion_args))

@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown", "helicone_global_state")
def test_helicone_removes_otel_span_from_metadata():
    """
    Test that HeliconeLogger removes litellm_parent_otel_span from metadata
    to prevent JSON serialization errors.
    """
    from litellm.integrations.helicone import HeliconeLogger

    # Create a mock span object (similar to what OpenTelemetry would create)
    mock_span = MagicMock()
    mock_span.__class__.__name__ = "_Span"

    # Create metadata with the problematic span object
    metadata = {
        "user_id": "test_user",
        "request_id": "test_request_123",
        "litellm_parent_otel_span": mock_span,  # This would cause JSON serialization error
        "other_metadata": "some_value",
    }

    # Create HeliconeLogger instance
    logger = HeliconeLogger()

    # Test the add_metadata_from_header method
    litellm_params = {"proxy_server_request": {"headers": {}}}
    result_metadata = logger.add_metadata_from_header(litellm_params, metadata)

    # Verify that litellm_parent_otel_span was removed
    assert "litellm_parent_otel_span" not in result_metadata
    assert "user_id" in result_metadata
    assert "request_id" in result_metadata
    assert "other_metadata" in result_metadata
    assert result_metadata["user_id"] == "test_user"
    assert result_metadata["request_id"] == "test_request_123"
    assert result_metadata["other_metadata"] == "some_value"

    print("✅ Test passed: litellm_parent_otel_span was successfully removed from metadata")


@pytest.mark.usefixtures("anthropic_prompts")
@pytest.mark.parametrize("strip", [True, False])
@pytest.mark.parametrize("model", ["gpt-4o", "claude-opus-5-5"])
def test_helicone_request_drops_attachments_only_when_strip_base64_files_from_logs_is_on(
    monkeypatch: pytest.MonkeyPatch, strip: bool, model: str
) -> None:
    question: Final = {"type": "text", "text": "What is in this scan?"}
    image: Final = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    client: Final = MagicMock()
    monkeypatch.setenv("HELICONE_API_KEY", "sk-helicone")
    monkeypatch.setattr(litellm, "strip_base64_files_from_logs", strip)
    monkeypatch.setattr(litellm, "module_level_client", client)
    now: Final = datetime.datetime(2026, 1, 1)

    HeliconeLogger().log_success(
        model=model,
        messages=[{"role": "user", "content": [image, question]}],
        response_obj={
            "id": "chatcmpl-1",
            "choices": [{"message": {"role": "assistant", "content": "a scan"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        },
        start_time=now,
        end_time=now,
        print_verbose=lambda *_: None,
        kwargs={},
    )

    assert client.post.call_args.kwargs["json"]["providerRequest"]["json"]["messages"] == [
        {"role": "user", "content": [question] if strip else [image, question]}
    ]


def test_helicone_logs_an_sdk_request_whose_metadata_carries_the_callers_otel_span(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: Final[list[dict[str, object]]] = []

    def helicone(request: httpx.Request) -> httpx.Response:
        posted.append(json.loads(request.content))
        return httpx.Response(200, json={})

    monkeypatch.setenv("HELICONE_API_KEY", "helicone-key")
    monkeypatch.setattr(
        litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(helicone)))
    )
    now: Final = datetime.datetime(2026, 1, 1)
    logged: Final[list[str]] = []

    HeliconeLogger().log_success(
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        response_obj={"id": "chatcmpl-1"},
        start_time=now,
        end_time=now,
        print_verbose=logged.append,
        kwargs={"litellm_params": {"metadata": {"customer": "acme", "litellm_parent_otel_span": object()}}},
    )

    assert [log["providerRequest"]["meta"] for log in posted] == [
        {"Helicone-Auth": "Bearer helicone-key", "customer": "acme"}
    ], logged
