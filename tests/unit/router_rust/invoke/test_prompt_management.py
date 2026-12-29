from collections.abc import Mapping
from typing import Final

import pytest

from litellm.proxy._types import UserAPIKeyAuth
from tests.unit.test_router.core.fallbacks_helpers import complete
from tests.unit.test_router.core.scripted_host import ScriptedHost, rust_core

_BEDROCK: Final = {
    "model": "bedrock/converse/anthropic.claude-haiku-4-5-20251001-v1:0",
    "aws_region_name": "us-east-1",
}


class _RenderedPrompt:
    def __init__(self, model: str) -> None:
        self._model = model

    def get_chat_completion_prompt(self, **_: object) -> tuple[str, object, Mapping[str, object]]:  # kwargs-ok: stub
        return self._model, [{"role": "user", "content": "hi"}], {}


@pytest.mark.parametrize(
    ("prompt_model", "rendered_model", "sent_region"),
    [
        pytest.param("langfuse/openai/gpt-6-luna", "region-opted-in", "us-west-2", id="routed to an opted-in group"),
        pytest.param("langfuse/openai/gpt-6-luna", "pinned", "us-east-1", id="routed to a pinned group"),
        pytest.param(f"langfuse/{_BEDROCK['model']}", _BEDROCK["model"], "us-east-1", id="called directly on bedrock"),
    ],
)
@pytest.mark.asyncio
async def test_a_prompt_managed_call_keeps_a_caller_region_only_where_the_deployment_that_runs_it_opts_in(
    monkeypatch: pytest.MonkeyPatch, prompt_model: str, rendered_model: str, sent_region: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[
            {
                "model_name": "prompted",
                "litellm_params": {**_BEDROCK, "model": prompt_model, "prompt_id": "p"},
                "model_info": {"id": "prompted"},
            },
            {"model_name": "pinned", "litellm_params": dict(_BEDROCK), "model_info": {"id": "pinned"}},
            {
                "model_name": "region-opted-in",
                "litellm_params": {**_BEDROCK, "configurable_clientside_auth_params": ["aws_region_name"]},
                "model_info": {"id": "region-opted-in"},
            },
        ],
        num_retries=0,
    )

    await complete(
        core,
        model="prompted",
        aws_region_name="us-west-2",
        metadata={"user_api_key_auth": UserAPIKeyAuth(api_key="<API_KEY>")},
        litellm_logging_obj=_RenderedPrompt(rendered_model),
    )

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["aws_region_name"] == sent_region
