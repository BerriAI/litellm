import asyncio
import os
import re
import subprocess
import tempfile
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm._version import version as litellm_version
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    PaymentRequiredError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.llms.anthropic.chat.transformation import AnthropicConfig
from litellm.llms.anthropic.common_utils import claude_code_billing_header_text
from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig
from litellm.llms.base_llm.auth.provider_oauth import oauth_credential_free_headers
from litellm.types.completion import CompletionDispatchContext
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX, AnthropicSystemMessageContent
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import ModelResponse, Usage

PROVIDER: Final = "anthropic"
MESSAGES_URL: Final = "https://api.anthropic.com/v1/messages"
_SYSTEM_BLOCKS: Final = TypeAdapter(tuple[object, ...])


def validate_anthropic_auth_type(mode: object, model: str, provider: str | None) -> None:
    if mode not in ("api_key", "claude_subscription") or provider != PROVIDER:
        raise BadRequestError(
            message="Use anthropic_auth_type api_key or claude_subscription with the Anthropic provider.",
            model=model,
            llm_provider=provider,
        )


def subscription_token(token: str | None, model: str) -> str:
    if not token or not token.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX) or any(c.isspace() for c in token):
        raise AuthenticationError(
            message="Claude subscriptions require an OAuth token from claude setup-token. "
            "Set api_key explicitly on each deployment. API keys are not accepted.",
            llm_provider=PROVIDER,
            model=model,
        )
    return token


def subscription_url(api_base: str | None, model: str) -> str:
    if api_base is not None and api_base.rstrip("/") not in (
        "https://api.anthropic.com",
        "https://api.anthropic.com/v1",
        MESSAGES_URL,
    ):
        raise BadRequestError(
            message="Claude subscription tokens can only be sent to https://api.anthropic.com/v1/messages",
            llm_provider=PROVIDER,
            model=model,
        )
    return MESSAGES_URL


def _billing_cc_version() -> str:
    version: Final = re.match(r"\d+\.\d+\.\d+", litellm_version)
    return version.group(0) if version else "0.0.0"


def subscription_billing_attribution() -> AnthropicSystemMessageContent:
    return AnthropicSystemMessageContent(
        type="text",
        text=f"x-anthropic-billing-header: cc_version={_billing_cc_version()}; cc_entrypoint=litellm;",
    )


def with_subscription_billing_attribution(system: object) -> object:
    if isinstance(system, tuple):
        return with_subscription_billing_attribution([*_SYSTEM_BLOCKS.validate_python(system)])
    if claude_code_billing_header_text(system) is not None:
        return system
    attribution: Final = subscription_billing_attribution()
    if isinstance(system, str):
        if not system.strip():
            return [attribution]
        return [attribution, AnthropicSystemMessageContent(type="text", text=system)]
    if isinstance(system, list):
        return [attribution, *_SYSTEM_BLOCKS.validate_python(system)]
    return [attribution] if system is None else system


class ClaudeSubscriptionConfig(AnthropicConfig):
    def _resolve_chat_auth(
        self,
        headers: Mapping[str, str],
        model: str,
        params_mapping: Mapping[str, object] | None,
        api_key: str | None,
        api_base: str | None,
    ) -> tuple[Mapping[str, str], str | None, str | None, bool]:
        subscription_url(api_base, model)
        return (
            oauth_credential_free_headers(headers),
            subscription_token(api_key, model),
            None,
            False,
        )


class ClaudeSubscriptionMessagesConfig(AnthropicMessagesConfig):
    def _provider_oauth_token(self, params: Mapping[str, object], api_base: str | None, model: str) -> None:
        return None

    def validate_anthropic_messages_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: Sequence[object],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> tuple[dict[str, object], str | None]:  # mutable-ok: the native Messages handler updates returned headers
        token: Final = subscription_token(api_key, model)
        return super().validate_anthropic_messages_environment(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # base returns an unparameterized headers dict
            headers=oauth_credential_free_headers(headers),
            model=model,
            messages=messages,
            optional_params=dict(optional_params),
            litellm_params=dict(litellm_params),
            api_key=token,
            api_base=subscription_url(api_base, model),
        )

    def transform_anthropic_messages_request(
        self,
        model: str,
        messages: list[dict[str, object]],  # mutable-ok: mirrors override contract
        anthropic_messages_optional_request_params: dict[str, object],  # mutable-ok: mirrors override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> dict[str, object]:  # mutable-ok: mirrors override contract
        return super().transform_anthropic_messages_request(  # pyright: ignore[reportUnknownMemberType]  # base takes unparameterized dicts
            model=model,
            messages=messages,
            anthropic_messages_optional_request_params={
                **anthropic_messages_optional_request_params,
                "system": with_subscription_billing_attribution(
                    anthropic_messages_optional_request_params.get("system")
                ),
            },
            litellm_params=litellm_params,
            headers=headers,
        )


class _TokenUsage(BaseModel, frozen=True):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class _PrintResult(BaseModel, frozen=True):
    is_error: bool
    api_error_status: int | None = None
    stop_reason: str | None = None
    result: str | None = None
    usage: _TokenUsage | None = None


def _user_prompt(message: Mapping[str, object]) -> str | None:
    if set(message) != {"role", "content"} or message["role"] != "user":
        return None
    content: Final = message["content"]
    return content if isinstance(content, str) and content.strip() else None


@dataclass(frozen=True)
class ClaudeCodeSubscriptionClient:
    """Opt in to a trusted local Claude Code binary for single-turn text requests."""

    executable: Path

    def __post_init__(self) -> None:
        if not self.executable.is_absolute():
            raise ValueError("Provide the absolute path to your Claude Code executable")

    def completion(self, ctx: CompletionDispatchContext) -> ModelResponse | Coroutine[object, object, ModelResponse]:
        model: Final = ctx.model
        subscription_url(ctx.api_base, model)
        token: Final = subscription_token(ctx.api_key, model)
        if ctx.stream or ctx.optional_params.keys() - {"stream"} or not re.fullmatch(r"claude-[a-zA-Z0-9.-]+", model):
            raise BadRequestError(
                message="The local Claude Code client requires a Claude model without tools, streaming or generation options.",
                model=model,
                llm_provider=PROVIDER,
            )
        prompt: Final = _user_prompt(ctx.messages[0]) if len(ctx.messages) == 1 else None
        if prompt is None:
            raise BadRequestError(
                message="The local Claude Code client requires one plain user message.",
                model=model,
                llm_provider=PROVIDER,
            )
        timeout: Final = ctx.timeout.read if isinstance(ctx.timeout, httpx.Timeout) else ctx.timeout
        # The local process takes its credential only through its isolated environment.
        ctx.logging.pre_call(input=ctx.messages, api_key=None)
        if ctx.acompletion:
            return self._run_async(model, token, prompt, timeout)
        return self._run(model, token, prompt, timeout)

    def _command(self, model: str) -> tuple[str, ...]:
        return (
            str(self.executable),
            "--print",
            "--model",
            model,
            "--no-session-persistence",
            "--output-format",
            "json",
            "--safe-mode",
            "--tools",
            "",
            "--disable-slash-commands",
            "--strict-mcp-config",
            "--mcp-config",
            '{"mcpServers":{}}',
            "--setting-sources",
            "",
        )

    @staticmethod
    def _environment(root: str, token: str) -> Mapping[str, str]:
        return {
            "HOME": root,
            "PATH": os.defpath,
            "CLAUDE_CONFIG_DIR": str(Path(root) / ".claude"),
            "CLAUDE_CODE_OAUTH_TOKEN": token,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_AUTOUPDATER": "1",
            "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        }

    @staticmethod
    def _client_error(model: str) -> BadRequestError:
        return BadRequestError(
            message="Cannot run Claude Code or read its result. Check the executable and version.",
            model=model,
            llm_provider=PROVIDER,
        )

    def _run(self, model: str, token: str, prompt: str, timeout: float | None) -> ModelResponse:
        with tempfile.TemporaryDirectory() as root:
            try:
                completed: Final = subprocess.run(
                    self._command(model),
                    input=prompt.encode(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    cwd=root,
                    env=self._environment(root, token),
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise Timeout("Claude Code timed out", model=model, llm_provider=PROVIDER) from None
            except OSError:
                raise self._client_error(model) from None
        return self._response(model, completed.stdout, completed.returncode)

    async def _run_async(self, model: str, token: str, prompt: str, timeout: float | None) -> ModelResponse:
        with tempfile.TemporaryDirectory() as root:
            try:
                process: Final = await asyncio.create_subprocess_exec(
                    *self._command(model),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    cwd=root,
                    env=self._environment(root, token),
                )
                try:
                    output, _ = await asyncio.wait_for(process.communicate(prompt.encode()), timeout)
                finally:
                    if process.returncode is None:
                        with suppress(ProcessLookupError):
                            process.kill()
                        await process.communicate()
            except asyncio.TimeoutError:
                raise Timeout("Claude Code timed out", model=model, llm_provider=PROVIDER) from None
            except OSError:
                raise self._client_error(model) from None
        return self._response(model, output, process.returncode)

    def _response(self, model: str, output: bytes, returncode: int | None) -> ModelResponse:
        try:
            outcome: Final = _PrintResult.model_validate_json(output, strict=True)
        except ValidationError:
            raise self._client_error(model) from None

        if returncode != 0 or outcome.is_error or outcome.result is None:
            status: Final = outcome.api_error_status
            if status in (401, 403):
                raise AuthenticationError(message="Claude Code rejected this login", model=model, llm_provider=PROVIDER)
            if status == 402:
                raise PaymentRequiredError(
                    message="Claude subscription payment required", model=model, llm_provider=PROVIDER
                )
            if status == 408:
                raise Timeout("Claude Code upstream timed out", model=model, llm_provider=PROVIDER)
            if status == 429:
                raise RateLimitError(message="Claude subscription rate limited", model=model, llm_provider=PROVIDER)
            if status is not None and 500 <= status < 600:
                raise ServiceUnavailableError(message="Claude Code upstream failed", model=model, llm_provider=PROVIDER)
            raise BadRequestError(message="Claude Code did not return an answer", model=model, llm_provider=PROVIDER)

        usage: Final = outcome.usage or _TokenUsage()
        inputs: Final = usage.input_tokens + usage.cache_creation_input_tokens + usage.cache_read_input_tokens
        response: Final = ModelResponse(
            model=model,
            choices=[
                {
                    "finish_reason": "length" if outcome.stop_reason == "max_tokens" else "stop",
                    "message": {"role": "assistant", "content": outcome.result},
                }
            ],
            usage=Usage(
                prompt_tokens=inputs,
                completion_tokens=usage.output_tokens,
                total_tokens=inputs + usage.output_tokens,
                cache_creation_input_tokens=usage.cache_creation_input_tokens,
                cache_read_input_tokens=usage.cache_read_input_tokens,
            ),
        )
        set_hidden_param(response, "custom_llm_provider", PROVIDER)
        set_hidden_param(response, "anthropic_auth_type", "claude_subscription")
        return response
