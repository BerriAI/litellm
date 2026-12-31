from collections.abc import Mapping
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.enterprise.enterprise_hooks.openai_moderation import ENTERPRISE_OpenAI_Moderation
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral


class _ModerationRouter:
    def __init__(self) -> None:
        self.moderated: list[str] = []

    async def amoderation(self, model: str, input: str) -> SimpleNamespace:
        self.moderated.append(input)
        return SimpleNamespace(results=[SimpleNamespace(flagged=False)])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "request_body", "moderated"),
    (
        pytest.param(
            "rerank", {"model": "rerank-model", "query": "q", "documents": ["a", "b"]}, [], id="request_without_text"
        ),
        pytest.param(
            "acompletion", {"messages": [{"role": "user", "content": "hello there"}]}, ["hello there"], id="chat"
        ),
        pytest.param("aspeech", {"input": "read this aloud"}, ["read this aloud"], id="speech"),
        pytest.param("moderation", {"input": "classify this"}, [], id="moderation_request"),
    ),
)
async def test_the_moderation_callback_moderates_only_requests_that_carry_text_to_answer(
    monkeypatch: pytest.MonkeyPatch,
    call_type: CallTypesLiteral,
    request_body: Mapping[str, object],
    moderated: list[str],
) -> None:
    router: Final = _ModerationRouter()
    monkeypatch.setattr(proxy_server, "llm_router", router)

    await ENTERPRISE_OpenAI_Moderation().async_moderation_hook(
        data=dict(request_body), user_api_key_dict=UserAPIKeyAuth(), call_type=call_type
    )

    assert router.moderated == moderated
