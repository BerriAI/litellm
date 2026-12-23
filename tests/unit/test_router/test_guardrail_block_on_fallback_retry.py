from collections import Counter
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.exceptions import GuardrailRaisedException, InternalServerError, SensitiveDataRouteException
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.router import RetryPolicy


class _FailsThenBlocksTheBackupRetry(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.attempts: Final[Counter[str]] = Counter()

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        model: Final = str(kwargs["model"])
        self.attempts[model] += 1
        if model == "openai/backup-model" and self.attempts[model] == 2:
            raise GuardrailRaisedException(guardrail_name="deny-list", message="blocked on the retry")
        raise InternalServerError(message="provider is down", model=model, llm_provider="openai")


@pytest.mark.asyncio
async def test_a_guardrail_block_on_a_fallback_retry_is_what_the_caller_gets(monkeypatch: pytest.MonkeyPatch) -> None:
    gate: Final = _FailsThenBlocksTheBackupRetry()
    monkeypatch.setattr(litellm, "callbacks", [gate])
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/primary-model", "api_key": "<API_KEY>"}},
            {"model_name": "backup", "litellm_params": {"model": "openai/backup-model", "api_key": "<API_KEY>"}},
        ],
        fallbacks=[{"primary": ["backup"]}],
        num_retries=2,
        retry_policy=RetryPolicy(InternalServerErrorRetries=2),
        retry_after=0,
        disable_cooldowns=True,
    )

    with pytest.raises(GuardrailRaisedException, match="blocked on the retry"):
        await router.acompletion(model="primary", messages=[{"role": "user", "content": "hello"}])

    assert gate.attempts == {"openai/primary-model": 3, "openai/backup-model": 2}


class _FailsThenReroutesTheRetry(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.attempts = 0

    async def async_pre_call_deployment_hook(self, kwargs: dict[str, object], call_type: object) -> dict[str, object]:
        self.attempts += 1
        if self.attempts == 2:
            raise SensitiveDataRouteException(
                guardrail_name="pii-router", session_id="session-1", route_to_model="on-prem"
            )
        raise InternalServerError(message="provider is down", model=str(kwargs["model"]), llm_provider="openai")


@pytest.mark.asyncio
async def test_a_sensitive_data_reroute_on_a_retry_sends_the_content_to_no_other_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate: Final = _FailsThenReroutesTheRetry()
    monkeypatch.setattr(litellm, "callbacks", [gate])
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/primary-model", "api_key": "<API_KEY>"}},
            {"model_name": "primary", "litellm_params": {"model": "openai/sibling-model", "api_key": "<API_KEY>"}},
        ],
        num_retries=3,
        retry_policy=RetryPolicy(InternalServerErrorRetries=3),
        retry_after=0,
        disable_cooldowns=True,
    )

    with pytest.raises(SensitiveDataRouteException) as rerouted:
        await router.acompletion(model="primary", messages=[{"role": "user", "content": "hello"}])

    assert (rerouted.value.route_to_model, gate.attempts) == ("on-prem", 2)
