import os
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional

from fastapi import HTTPException
from pydantic import ConfigDict, TypeAdapter, ValidationError
from typing_extensions import override

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # untyped decorator upstream
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,
    httpxSpecialProvider,
)
from litellm.proxy.common_utils.callback_utils import add_guardrail_to_applied_guardrails_header
from litellm.types.guardrails import GuardrailEventHooks, LitellmParams, Mode
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.proxy.guardrails.guardrail_hooks.netzilo_aidr import (
    NetziloAIDRGuardrailConfigModelOptionalParams,
)
from litellm.types.utils import GenericGuardrailAPIInputs

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.types.proxy.guardrails.guardrail_hooks.netzilo_aidr import (
        NetziloAIDRGuardrailConfigModel,
    )

NETZILO_AIDR_PATH: Final = "/beta/litellm_basic_guardrail_api"

_DECODED_JSON: Final = TypeAdapter(object)

_VERDICT_INPUTS: Final = TypeAdapter(GenericGuardrailAPIInputs)

_STRING_KEYED: Final = TypeAdapter(Mapping[str, object])

_CARRIED_INPUTS: Final = ("images", "tools", "tool_calls", "structured_messages", "model")

_METADATA_FIELDS: Final = (
    "user_api_key_hash",
    "user_api_key_alias",
    "user_api_key_user_id",
    "user_api_key_user_email",
    "user_api_key_team_id",
    "user_api_key_team_alias",
    "user_api_key_end_user_id",
    "user_api_key_org_id",
)


class NetziloAIDRGuardrailMissingSecrets(Exception):
    """Raised when the Netzilo AIDR access token or gateway URL is not configured."""


class _NetziloAIDRVerdict(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    action: Literal["NONE", "BLOCKED", "GUARDRAIL_INTERVENED"]
    blocked_reason: str | None = None
    texts: Sequence[str] | None = None
    images: Sequence[str] | None = None
    structured_messages: Sequence[Mapping[str, object]] | None = None


def optional_params_from_litellm_params(
    litellm_params: LitellmParams,
) -> NetziloAIDRGuardrailConfigModelOptionalParams:
    extras: Final[Mapping[str, object]] = litellm_params.model_extra or {}
    nested: Final = litellm_params.optional_params
    nested_params: Final[Mapping[str, object]] = {} if nested is None else nested.model_dump()
    return NetziloAIDRGuardrailConfigModelOptionalParams.model_validate(
        {
            name: value
            for name in NetziloAIDRGuardrailConfigModelOptionalParams.model_fields
            if (value := nested_params.get(name, extras.get(name))) is not None
        }
    )


def _metadata_items(request_data: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    for name in ("metadata", "litellm_metadata"):
        try:
            bag: Mapping[str, object] = _STRING_KEYED.validate_python(request_data.get(name))
        except ValidationError:
            continue
        yield from bag.items()


def _merged_metadata(request_data: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType(dict(_metadata_items(request_data)))


def _request_data_payload(request_data: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = _merged_metadata(request_data)
    named: Final = {name: metadata[name] for name in _METADATA_FIELDS if metadata.get(name) is not None}
    token: Final = metadata.get("user_api_key_token")
    fallback: Final = {"user_api_key_hash": token} if token is not None and "user_api_key_hash" not in named else {}
    return MappingProxyType({**fallback, **named})


def _event_hooks(
    event_hook: str | Sequence[str] | Mode | None,
) -> GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None:  # mutable-ok: the type CustomGuardrail declares
    if event_hook is None or isinstance(event_hook, Mode):
        return event_hook
    if isinstance(event_hook, str):
        return GuardrailEventHooks(event_hook)
    return [GuardrailEventHooks(hook) for hook in event_hook]


def _asserted_groups(metadata: Mapping[str, object], configured: Sequence[str], assert_team: bool) -> tuple[str, ...]:
    team: Final = metadata.get("user_api_key_team_alias") if assert_team else None
    return ((str(team),) if isinstance(team, str) and team else ()) + tuple(configured)


class NetziloAIDRHandler(CustomGuardrail):
    """
    Netzilo AIDR guardrail. Judges prompts, answers, tool definitions, and tool calls against the
    guardrails of the calling user's own Netzilo filters, resolved through their Netzilo groups.
    """

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: base class returns list
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.during_call,
            GuardrailEventHooks.post_call,
        ]

    def __init__(
        self,
        guardrail_name: str,
        api_key: str | None = None,
        api_base: str | None = None,
        fail_on_error: bool | None = True,
        assert_team_as_group: bool | None = None,
        groups: Sequence[str] | None = None,
        detect_only: bool | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        event_hook: str | Sequence[str] | Mode | None = None,
        default_on: bool | None = None,
        timeout: float | None = None,
    ) -> None:
        """
        Initializes the NetziloAIDRHandler.

        Args:
            guardrail_name (str): The name of the guardrail instance.
            api_key (str | None): The Netzilo AIDR access token. Reads from NETZILO_AIDR_TOKEN env var if None.
            fail_on_error (bool | None): When False, a failed call to the gateway lets the request through
                unchanged. Defaults to True.
            api_base (str | None): The Netzilo AI gateway URL. Reads from NETZILO_AIDR_BASE_URL env var if None.
            assert_team_as_group (bool | None): Assert the LiteLLM team alias as a Netzilo group. Defaults to True.
            groups (Sequence[str] | None): Extra Netzilo groups asserted for every call.
            detect_only (bool | None): Log the verdict and let the call through unchanged. Defaults to False.
            async_handler (AsyncHTTPHandler | None): HTTP client to call the gateway with. Defaults to the shared
                guardrail-callback client.
            event_hook (str | Sequence[str] | Mode | None): When the guardrail runs.
            default_on (bool | None): Run the guardrail on every request without naming it. Defaults to False.
            timeout (float | None): Seconds to wait for the gateway.
        """
        self.async_handler = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self.fail_on_error: bool = True if fail_on_error is None else fail_on_error

        self.api_key = api_key or os.environ.get("NETZILO_AIDR_TOKEN")
        if not self.api_key:
            raise NetziloAIDRGuardrailMissingSecrets(
                "Netzilo AIDR access token not found. Set the NETZILO_AIDR_TOKEN environment variable or pass "
                "api_key in litellm_params."
            )

        base: Final = api_base or os.environ.get("NETZILO_AIDR_BASE_URL")
        if not base:
            raise NetziloAIDRGuardrailMissingSecrets(
                "Netzilo AI gateway URL not found. Set the NETZILO_AIDR_BASE_URL environment variable or pass "
                "api_base in litellm_params."
            )
        self.api_base = base if base.endswith(NETZILO_AIDR_PATH) else f"{base.rstrip('/')}{NETZILO_AIDR_PATH}"

        self._set_optional_params(
            NetziloAIDRGuardrailConfigModelOptionalParams(
                assert_team_as_group=assert_team_as_group,
                groups=list(groups) if groups else None,
                detect_only=detect_only,
            )
        )

        hooks: Final = list(self.get_supported_event_hooks())
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # CustomGuardrail.__init__ declares untyped **kwargs
            guardrail_name=guardrail_name,
            supported_event_hooks=hooks,
            event_hook=_event_hooks(event_hook),
            default_on=bool(default_on),
            timeout=timeout,
        )
        verbose_proxy_logger.debug(
            "Initialized Netzilo AIDR guardrail: name=%s api_base=%s", guardrail_name, self.api_base
        )

    def _set_optional_params(self, params: NetziloAIDRGuardrailConfigModelOptionalParams) -> None:
        self.assert_team_as_group: bool = True if params.assert_team_as_group is None else params.assert_team_as_group
        self.groups: tuple[str, ...] = tuple(params.groups or ())
        self.detect_only: bool = bool(params.detect_only)

    @override
    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        super().update_in_memory_litellm_params(litellm_params)
        self._set_optional_params(optional_params_from_litellm_params(litellm_params))

    def _build_payload(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"],
    ) -> Mapping[str, object]:
        metadata: Final = _merged_metadata(request_data)
        dynamic: Final[Mapping[str, object]] = _STRING_KEYED.validate_python(
            self.get_guardrail_dynamic_request_body_params(  # pyright: ignore[reportUnknownMemberType]  # base returns a bare dict
                dict(request_data)
            )
            or {}
        )
        provider_params: Final[Mapping[str, object]] = {
            **dynamic,
            "netzilo_groups": list(_asserted_groups(metadata, self.groups, self.assert_team_as_group)),
        }
        carried: Final[Mapping[str, object]] = {name: value for name in _CARRIED_INPUTS if (value := inputs.get(name))}
        call: Final[Mapping[str, object]] = (
            {"litellm_call_id": logging_obj.litellm_call_id, "litellm_trace_id": logging_obj.litellm_trace_id}
            if logging_obj is not None
            else {}
        )
        return MappingProxyType(
            {
                **carried,
                **call,
                "texts": list(inputs.get("texts", [])),
                "request_data": dict(_request_data_payload(request_data)),
                "input_type": input_type,
                "additional_provider_specific_params": dict(provider_params),
            }
        )

    async def _check(self, payload: Mapping[str, object]) -> _NetziloAIDRVerdict:
        headers: Final = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        response: Final = await self.async_handler.post(
            url=self.api_base, json=dict(payload), headers=headers, timeout=self.timeout
        )
        assert response is not None
        response.raise_for_status()
        body: Final = _DECODED_JSON.validate_python(response.json())
        try:
            return _NetziloAIDRVerdict.model_validate(body)
        except ValidationError:
            verbose_proxy_logger.error("Netzilo AIDR returned a reply litellm could not read: %s", body)
            raise

    def _rewritten(self, inputs: GenericGuardrailAPIInputs, verdict: _NetziloAIDRVerdict) -> GenericGuardrailAPIInputs:
        rows: Final[Mapping[str, object]] = (
            {"structured_messages": [dict(row) for row in verdict.structured_messages]}
            if verdict.structured_messages is not None
            else {}
        )
        changed: Final[Mapping[str, object]] = {
            name: list(value)
            for name, value in (("texts", verdict.texts), ("images", verdict.images))
            if value is not None
        }
        return _VERDICT_INPUTS.validate_python({**inputs, **changed, **rows})

    @log_guardrail_information
    @override
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],  # mutable-ok: the signature CustomGuardrail.apply_guardrail declares
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        if not inputs.get("texts") and not inputs.get("tools") and not inputs.get("tool_calls"):
            return inputs

        payload: Final = self._build_payload(inputs, request_data, input_type, logging_obj)
        try:
            verdict: Final = await self._check(payload)
        except Exception as error:
            if self.fail_on_error:
                raise
            verbose_proxy_logger.error("Netzilo AIDR guardrail failed open: %s", error, exc_info=True)
            return inputs

        if "body" in request_data or "messages" in request_data:
            add_guardrail_to_applied_guardrails_header(request_data=request_data, guardrail_name=self.guardrail_name)

        if self.detect_only:
            verbose_proxy_logger.info(
                "Netzilo AIDR guardrail (detect only) verdict=%s reason=%s", verdict.action, verdict.blocked_reason
            )
            return inputs

        if verdict.action == "BLOCKED":
            raise HTTPException(
                status_code=400,
                detail={
                    "error": verdict.blocked_reason or "Refused by a Netzilo AIDR guardrail",
                    "guardrail_name": self.guardrail_name,
                },
            )
        if verdict.action == "GUARDRAIL_INTERVENED":
            return self._rewritten(inputs, verdict)
        return inputs

    @override
    @staticmethod
    def get_config_model() -> type["NetziloAIDRGuardrailConfigModel"] | None:
        from litellm.types.proxy.guardrails.guardrail_hooks.netzilo_aidr import (
            NetziloAIDRGuardrailConfigModel,
        )

        return NetziloAIDRGuardrailConfigModel
