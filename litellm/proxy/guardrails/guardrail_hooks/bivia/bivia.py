"""Bivia (Articul8) relevance-based compaction guardrail.

Evaluates completed tool exchanges over ``POST {api_base}/v1/systemone`` using
Bivia's calibrated yes/no (`noul`) decision primitive and removes tool results
that Bivia judges no longer relevant to the current task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.guardrails.guardrail_hooks.typesafe.typesafe import TypeSafeGuardrail
from litellm.secret_managers.main import get_secret_str
from litellm.types.guardrails import GuardrailEventHooks, Mode

if TYPE_CHECKING:
    from litellm.types.proxy.guardrails.guardrail_hooks.bivia import (
        BiviaGuardrailConfigModel,
    )

DEFAULT_API_BASE: Final = "https://api.articul8.ai/bivia"
DEFAULT_MODEL: Final = "dec-1"
BIVIA_DROPPED_RESULT_TEXT: Final = (
    "[Tool result removed by Bivia compaction: judged no longer relevant to the current task]"
)


class BiviaGuardrail(TypeSafeGuardrail):
    """Relevance-based tool-result compaction guardrail backed by Articul8 Bivia."""

    _provider_id: str = "bivia"
    _provider_label: str = "Bivia"
    _dropped_result_text: str = BIVIA_DROPPED_RESULT_TEXT
    _serialize_state_as_json_string: bool = True

    def __init__(
        self,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        relevance_threshold: float | None = None,
        min_chars_to_evaluate: int | None = None,
        max_result_chars_in_state: int | None = None,
        guardrail_name: str | None = None,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,
        default_on: bool = False,
        async_handler: AsyncHTTPHandler | None = None,
        timeout: float | None = None,
        unreachable_fallback: Literal["fail_closed", "fail_open"] | None = None,
    ) -> None:
        resolved_base: Final = (
            (api_base or get_secret_str("BIVIA_API_BASE") or DEFAULT_API_BASE).rstrip("/").removesuffix("/v1")
        )
        resolved_key: Final = api_key or get_secret_str("A8_API_KEY") or get_secret_str("BIVIA_API_KEY")
        if not resolved_key:
            raise ValueError(
                "Bivia guardrail requires an API key. Set `api_key` in the "
                "guardrail config, or the A8_API_KEY / BIVIA_API_KEY env var."
            )
        super().__init__(
            api_base=resolved_base,
            api_key=resolved_key,
            model=model or DEFAULT_MODEL,
            relevance_threshold=relevance_threshold,
            min_chars_to_evaluate=min_chars_to_evaluate,
            max_result_chars_in_state=max_result_chars_in_state,
            guardrail_name=guardrail_name,
            event_hook=event_hook,
            default_on=default_on,
            async_handler=async_handler,
            timeout=timeout,
            unreachable_fallback=unreachable_fallback,
        )

    @staticmethod
    def get_config_model() -> type[BiviaGuardrailConfigModel] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.bivia import (
            BiviaGuardrailConfigModel,
        )

        return BiviaGuardrailConfigModel
