from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from tests.test_litellm_rust.decisions.data import Format, call
from tests.test_litellm_rust.support.callback_recorder import RecordingLogger
from tests.test_litellm_rust.support.isolation import rebound
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec

pytestmark = pytest.mark.requires_rust_extension

_PRICE: Final = {
    "openai/judge": {"input_cost_per_token": 0.001, "output_cost_per_token": 0.01},
    "typesafe/judge": {"input_cost_per_token": 0.001, "output_cost_per_token": 0.01},
}
_CALL_TYPES: Final = {
    "openai": {False: "decisions", True: "adecisions"},
    "system_one": {False: "systemone", True: "asystemone"},
}


@pytest.fixture(autouse=True)
def priced(monkeypatch: pytest.MonkeyPatch) -> None:
    for model, price in _PRICE.items():
        monkeypatch.setitem(
            litellm.model_cost, model, {**price, "mode": "decisions", "litellm_provider": model.split("/")[0]}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_success_is_logged_and_priced_once(
    server: RecordingServer, request_format: Format, asynchronous: bool
) -> None:
    logger: Final = RecordingLogger()
    with rebound(litellm, "callbacks", [logger]):
        reply: Final = await call(server, request_format, asynchronous=asynchronous)
        [success] = await logger.wait_for_async("async_log_success_event" if asynchronous else "log_success_event")

    assert isinstance(success.kwargs, Mapping)
    assert success.kwargs["call_type"] == _CALL_TYPES[request_format][asynchronous]
    assert success.kwargs["response_cost"] == pytest.approx(12 * 0.001 + 3 * 0.01)
    assert success.kwargs["custom_llm_provider"] in ("openai", "typesafe")
    assert success.kwargs["standard_logging_object"]["prompt_tokens"] == 12
    assert getattr(reply, "_hidden_params")["response_cost"] == pytest.approx(12 * 0.001 + 3 * 0.01)  # noqa: B009  # union result has no common attribute


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_failure_is_logged_once(server: RecordingServer, request_format: Format, asynchronous: bool) -> None:
    server.enqueue(ResponseSpec(body={"error": "no"}, status=400))
    logger: Final = RecordingLogger()
    with rebound(litellm, "callbacks", [logger]):
        with pytest.raises(litellm.BadRequestError) as caught:
            await call(server, request_format, asynchronous=asynchronous, num_retries=0)
        [failure] = await logger.wait_for_async("async_log_failure_event" if asynchronous else "log_failure_event")

    assert isinstance(failure.kwargs, Mapping)
    assert failure.kwargs["exception"] is caught.value


@pytest.mark.asyncio
async def test_a_pre_call_edit_of_the_body_is_what_the_provider_gets(
    server: RecordingServer, request_format: Format
) -> None:
    class Edit(CustomLogger):
        def log_pre_api_call(
            self, model: str, messages: object, kwargs: dict[str, object]
        ) -> None:  # mutable-ok: the hook edits the request in place
            additional: Final = kwargs["additional_args"]
            assert isinstance(additional, dict)
            additional["complete_input_dict"]["edited"] = True

    with rebound(litellm, "callbacks", [Edit()]):
        _ = await call(server, request_format, asynchronous=True)

    sent: Final = server.requests[0].body
    assert isinstance(sent, Mapping)
    assert sent["edited"] is True
