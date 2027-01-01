from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Annotated, Any, Final

from pydantic import AfterValidator, Field

from litellm.types.litellm_params import AgenticSurface
from litellm.types.llms.base import LiteLLMBaseModel

CHAT_COMPLETION_AGENTIC_SURFACE: Final[AgenticSurface] = "chat_completions"
RESPONSES_AGENTIC_SURFACE: Final[AgenticSurface] = "responses"
CODE_INTERPRETER_INTERCEPTION_PREFIX: Final = "_code_interpreter_interception"
HEADROOM_INTERCEPTION_PREFIX: Final = "_headroom_interception"
WEBSEARCH_INTERCEPTION_PREFIX: Final = "_websearch_interception"
HEADROOM_CONVERTED_STREAM_KEY: Final = f"{HEADROOM_INTERCEPTION_PREFIX}_converted_stream"
WEBSEARCH_CONVERTED_STREAM_KEY: Final = f"{WEBSEARCH_INTERCEPTION_PREFIX}_converted_stream"
WEBSEARCH_PROVIDER_STREAM_OPTIONS_KEY: Final = f"{WEBSEARCH_INTERCEPTION_PREFIX}_provider_stream_options"
WEBSEARCH_STREAM_OPTIONS_KEY: Final = f"{WEBSEARCH_INTERCEPTION_PREFIX}_stream_options"
CODE_INTERPRETER_STREAM_OPTIONS_KEY: Final = f"{CODE_INTERPRETER_INTERCEPTION_PREFIX}_stream_options"
HEADROOM_STREAM_OPTIONS_KEY: Final = f"{HEADROOM_INTERCEPTION_PREFIX}_stream_options"
STREAM_OPTIONS_STASH_KEYS: Final = (
    CODE_INTERPRETER_STREAM_OPTIONS_KEY,
    HEADROOM_STREAM_OPTIONS_KEY,
    WEBSEARCH_STREAM_OPTIONS_KEY,
)
NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES: Final = frozenset(
    (
        WEBSEARCH_INTERCEPTION_PREFIX,
        "_compression_interception",
        HEADROOM_INTERCEPTION_PREFIX,
    )
)
INTERCEPTION_INTERNAL_PREFIXES: Final = frozenset(
    (
        *NON_CODE_INTERPRETER_INTERCEPTION_INTERNAL_PREFIXES,
        CODE_INTERPRETER_INTERCEPTION_PREFIX,
    )
)


def is_interception_internal_key(
    key: str,
    prefixes: frozenset[str] = INTERCEPTION_INTERNAL_PREFIXES,
) -> bool:
    return any(key.startswith(prefix) for prefix in prefixes)


CONVERTED_STREAM_KEYS: Final = frozenset(f"{prefix}_converted_stream" for prefix in INTERCEPTION_INTERNAL_PREFIXES)


def converted_stream_requested(params: Mapping[str, object]) -> bool:
    return any(bool(params.get(key)) for key in CONVERTED_STREAM_KEYS)


def bridged_from_chat_completion(params: Mapping[str, object]) -> bool:
    return params.get("_agentic_loop_api_surface") == CHAT_COMPLETION_AGENTIC_SURFACE


_CONVERTED_STREAM_EXTRA_BODY_KEYS: Final = frozenset(("stream", "stream_options"))


def _as_mapping(value: object) -> Mapping[object, object] | None:
    return value if isinstance(value, Mapping) else None


def as_converted_stream(
    params: Mapping[str, object], prefix: str
) -> dict[str, object]:  # mutable-ok: deployment hooks hand back the kwargs dict their caller keeps editing
    extra_body: Final = _as_mapping(params.get("extra_body"))
    strips_extra_body: Final = extra_body is not None and any(
        key in extra_body for key in _CONVERTED_STREAM_EXTRA_BODY_KEYS
    )
    stream_options: Final = (
        extra_body["stream_options"]
        if extra_body is not None and "stream_options" in extra_body
        else params.get("stream_options")
    )
    cleaned_extra_body: Final = (
        {key: value for key, value in extra_body.items() if key not in _CONVERTED_STREAM_EXTRA_BODY_KEYS}
        if strips_extra_body and extra_body is not None
        else None
    )
    extra_body_entry: Final = {"extra_body": cleaned_extra_body} if cleaned_extra_body else {}
    stash: Final = {} if stream_options is None else {f"{prefix}_stream_options": stream_options}
    drop_keys: Final = (
        frozenset(("stream_options", "extra_body")) if strips_extra_body else frozenset(("stream_options",))
    )
    return {
        **{key: value for key, value in params.items() if key not in drop_keys},
        **extra_body_entry,
        "stream": False,
        f"{prefix}_converted_stream": True,
        **stash,
    }


def stashed_stream_options(params: Mapping[str, object]) -> object:
    return next((params[key] for key in STREAM_OPTIONS_STASH_KEYS if params.get(key) is not None), None)


def provider_stream_params(params: Mapping[str, object]) -> Mapping[str, object]:
    """Streaming from the provider on a converted request keeps its timeout bounding each read, not the generation"""
    stream_options: Final = params.get(WEBSEARCH_PROVIDER_STREAM_OPTIONS_KEY)
    if stream_options is None:
        return MappingProxyType({})
    return MappingProxyType({"stream": True, "stream_options": stream_options or None})


class AgenticLoopSafetyError(ValueError):
    """
    Raised when an agentic-loop safety rail refuses a rerun.

    Covers both rails: the bounded-loop cap (``max_agentic_loops``) and the
    repeated tool-call fingerprint cycle break. Subclasses ``ValueError`` so
    callers that already catch the broader type keep working.
    """


class AgenticLoopLimitError(AgenticLoopSafetyError):
    pass


class AgenticLoopToolChoiceError(AgenticLoopSafetyError):
    def __init__(self, model: str) -> None:
        super().__init__(f"The allowed_tools tool_choice excludes a tool call the model made, model={model}")


class StandardCustomLoggerInitParams(LiteLLMBaseModel):
    """
    Params for initializing a CustomLogger.
    """

    turn_off_message_logging: bool | None = False


class AgenticLoopRequestPatch(LiteLLMBaseModel):
    """
    Patch returned by callbacks to request a follow-up LLM call.
    """

    model: str | None = None
    messages: Annotated[Sequence[Mapping[str, object]], AfterValidator(list)] | None = None
    tools: list[dict[str, object]] | None = None
    max_tokens: int | None = None
    optional_params: dict[str, object] = Field(default_factory=dict)
    kwargs: dict[str, object] = Field(default_factory=dict)


class AgenticLoopPlan(LiteLLMBaseModel):
    """
    Typed callback response for agentic-loop reruns.
    """

    run_agentic_loop: bool = False
    request_patch: AgenticLoopRequestPatch | None = None
    response_override: Any | None = None
    terminate: bool = False
    stop_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    bills_every_round: bool = False
