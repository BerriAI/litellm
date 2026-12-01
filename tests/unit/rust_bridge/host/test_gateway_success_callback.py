import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

from litellm.constants import REDACTED_BY_LITELLM
from litellm.rust_bridge.host.gateway_success_callback import load
from litellm.types.utils import ModelResponse

_PAYLOAD: Final = (
    Path(__file__).resolve().parents[4] / "litellm/rust/crates/standard-logging/tests/goldens/unary_success.json"
)
_DOCUMENT: Final = TypeAdapter(dict[str, object])
_MODULE: Final = """
import json
from litellm.integrations.custom_logger import CustomLogger

class Sink(CustomLogger):
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        payload = kwargs["standard_logging_object"]
        print(json.dumps([
            kwargs["messages"], payload["messages"], response_obj.choices[0].message.content,
            response_obj.usage.total_tokens, start_time.timestamp(), end_time.timestamp(), payload["x_trace"],
        ]))

class AsyncSink(Sink):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        pass

sink = Sink()
redacted = Sink(message_logging=False)
both = AsyncSink()
"""


@pytest.mark.parametrize("redact", [False, True])
def test_config_relative_logger_gets_typed_success_and_its_own_redaction(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], redact: bool
) -> None:
    (tmp_path / "hooks.py").write_text(_MODULE)
    callback: Final = load("hooks.redacted" if redact else "hooks.sink", str(tmp_path / "config.yaml"))
    payload: Final = {
        **_DOCUMENT.validate_json(_PAYLOAD.read_bytes()),
        "x_trace": "trace-extension",
    }
    callback(json.dumps(payload))
    messages: Final = [{"role": "user", "content": REDACTED_BY_LITELLM}] if redact else payload["messages"]
    original: Final = ModelResponse.model_validate(payload["response"]).choices[0].message.content
    assert json.loads(capsys.readouterr().out) == [
        messages,
        messages,
        REDACTED_BY_LITELLM if redact else original,
        payload["total_tokens"],
        payload["startTime"],
        payload["endTime"],
        "trace-extension",
    ]


def test_logger_that_prefers_async_success_cannot_be_registered_as_synchronous(tmp_path: Path) -> None:
    (tmp_path / "hooks.py").write_text(_MODULE)
    with pytest.raises(ValueError, match="hooks.both"):
        load("hooks.both", str(tmp_path / "config.yaml"))
