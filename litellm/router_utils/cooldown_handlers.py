"""
Router cooldown handlers
- _set_cooldown_deployments: puts a deployment in the cooldown list
- get_cooldown_deployments: returns the list of deployments in the cooldown list
- async_get_cooldown_deployments: ASYNC: returns the list of deployments in the cooldown list

"""

import asyncio
import functools
import itertools
import math
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias

from pydantic import TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_router_logger
from litellm.constants import (
    DEFAULT_COOLDOWN_TIME_SECONDS,
    DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS,
    DEFAULT_FAILURE_THRESHOLD_PERCENT,
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD,
)
from litellm.exceptions import (
    MidStreamFallbackError,
    MissingMessageRoleError,
    UnresolvablePreviousResponseError,
    is_stream_ttft_expiry,
)
from litellm.litellm_core_utils.clientside_credential_handler import is_blank_credential
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.get_litellm_params import AWS_CREDENTIAL_KWARGS_KEYS
from litellm.litellm_core_utils.get_llm_provider_logic import (
    get_llm_provider,
    inferred_provider,
    text_completion_provider,
)
from litellm.litellm_core_utils.litellm_logging import mask_api_base_credentials
from litellm.llms.gemini.empty_image_response import is_answer_without_an_image
from litellm.router_deprecated import renamed_router_param
from litellm.router_utils.cooldown_cache import CooldownCacheValue
from litellm.router_utils.cooldown_callbacks import router_cooldown_event_callback
from litellm.types.llms.anthropic import ANTHROPIC_OAUTH_TOKEN_PREFIX, MESSAGE_THREAD_NOT_FOUND_ERROR_CODE
from litellm.types.router import Deployment
from litellm.types.utils import (
    BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN,
    BACKGROUND_RESPONSE_STATUS_POLL_CALL_ORIGIN,
    CooldownDeploymentInfo,
    InternalCallOrigin,
)
from litellm.types.videos.utils import VIDEO_ID_CALL_TYPES
from litellm.types.workload_identity import WIF_SECRET_BEARING_KEYS

from .router_callbacks.track_deployment_metrics import (
    get_deployment_failures_for_current_minute,
    get_deployment_successes_for_current_minute,
)

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.router_api import RoutingContext

    Span = _Span
else:
    Span = Any

_ADVISOR_ORCHESTRATION_FAILURE_ATTR: Final = "_litellm_advisor_orchestration_failure"
_DEPLOYMENT_SELECTION_FAILURE_ATTR: Final = "_litellm_deployment_selection_failure"
_CREDENTIAL_VALUES_ADAPTER: Final = TypeAdapter(Mapping[str, object])


@dataclass(frozen=True, slots=True)
class _AnyFailure:
    pass


@dataclass(frozen=True, slots=True)
class _OnlyStatuses:
    statuses: frozenset[int]


@dataclass(frozen=True, slots=True)
class _CallerField:
    name: str
    blamed_for: _AnyFailure | _OnlyStatuses
    configured_as: tuple[str, ...] = ()
    selects_account: bool = False


_ANY_FAILURE: Final = _AnyFailure()
_NOT_FOUND: Final = _OnlyStatuses(frozenset({404}))
_AUTH_REJECTED: Final = _OnlyStatuses(frozenset({401, 403}))
_AUTH_REJECTED_OR_NOT_FOUND: Final = _OnlyStatuses(frozenset({401, 403, 404}))
_AWS_FIELDS: Final = (
    *(_CallerField(name, _ANY_FAILURE) for name in sorted(AWS_CREDENTIAL_KWARGS_KEYS - {"aws_region_name"})),
    _CallerField("aws_region_name", _NOT_FOUND),
)
_VERTEX_FIELDS: Final = (
    _CallerField("vertex_credentials", _AUTH_REJECTED_OR_NOT_FOUND, ("vertex_ai_credentials",)),
    _CallerField("vertex_ai_credentials", _AUTH_REJECTED_OR_NOT_FOUND, ("vertex_credentials",)),
    _CallerField("vertex_project", _NOT_FOUND, ("vertex_ai_project",)),
    _CallerField("vertex_ai_project", _NOT_FOUND, ("vertex_project",)),
    _CallerField("vertex_location", _NOT_FOUND, ("vertex_ai_location",)),
    _CallerField("vertex_ai_location", _NOT_FOUND, ("vertex_location",)),
)
_AZURE_FIELDS: Final = (_CallerField("azure_ad_token", _AUTH_REJECTED), _CallerField("api_version", _NOT_FOUND))
_OPENAI_FIELDS: Final = (_CallerField("organization", _AUTH_REJECTED, selects_account=True),)
_CALLER_FIELDS_BY_PROVIDER: Final[Mapping[str, tuple[_CallerField, ...]]] = MappingProxyType(
    {
        "bedrock": _AWS_FIELDS,
        "bedrock_mantle": _AWS_FIELDS,
        "sagemaker": _AWS_FIELDS,
        "sagemaker_chat": _AWS_FIELDS,
        "sagemaker_nova": _AWS_FIELDS,
        "vertex_ai": _VERTEX_FIELDS,
        "vertex_ai_beta": _VERTEX_FIELDS,
        "azure": _AZURE_FIELDS,
        "azure_text": _AZURE_FIELDS,
        "azure_ai": _AZURE_FIELDS,
        "openai": _OPENAI_FIELDS,
        "text-completion-openai": _OPENAI_FIELDS,
    }
)
_ACCOUNT_HEADERS: Final = frozenset({"openai-organization", "openai-project"})
_OPENAI_CREDENTIAL_HEADERS: Final = frozenset({"authorization"}) | _ACCOUNT_HEADERS
_ACCOUNT_REJECTION_CODES_BY_HEADER: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "openai-organization": frozenset({"mismatched_organization"}),
        "openai-project": frozenset({"invalid_project", "mismatched_project"}),
    }
)
_OWN_AUTHORIZATION_HANDLER_FLAG: Final = "EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER"
_KEY_HEADERS: Final = frozenset({"authorization", "x-api-key", "x-goog-api-key"})
_ENV_REFERENCE_PREFIX: Final = "os.environ/"
_OIDC_REFERENCE_PREFIX: Final = "oidc/"
_OPENAI_PROVIDERS: Final = frozenset({"openai", "text-completion-openai"})
_KEY_REJECTION_CODE: Final = "invalid_api_key"
_KEY_REJECTION_MESSAGE: Final = "Incorrect API key provided"
_NATIVE_MESSAGES_PROVIDERS: Final = frozenset({"anthropic"})
_NATIVE_MESSAGES_CALL_TYPES: Final = frozenset({"anthropic_messages", "aanthropic_messages"})
_CHAT_CALL_TYPES: Final = frozenset({"completion", "acompletion"})
_RESPONSES_CALL_TYPES: Final = frozenset({"responses", "aresponses"})
_TEXT_COMPLETION_CALL_TYPES: Final = frozenset({"text_completion", "atext_completion"})
_EMBEDDING_CALL_TYPES: Final = frozenset({"embedding", "aembedding"})
_IMAGE_GENERATION_CALL_TYPES: Final = frozenset({"image_generation", "aimage_generation"})
_PROVIDER_SPECIFIC_HEADER_CALL_TYPES: Final = (
    _CHAT_CALL_TYPES | _RESPONSES_CALL_TYPES | _TEXT_COMPLETION_CALL_TYPES | _NATIVE_MESSAGES_CALL_TYPES
)
_OPENAI_HEADER_CALL_TYPES: Final = (
    _PROVIDER_SPECIFIC_HEADER_CALL_TYPES | _EMBEDDING_CALL_TYPES | _IMAGE_GENERATION_CALL_TYPES
)
_CHAT_BRIDGED_CALL_TYPES: Final = (
    _CHAT_CALL_TYPES | _TEXT_COMPLETION_CALL_TYPES | _RESPONSES_CALL_TYPES | _NATIVE_MESSAGES_CALL_TYPES
)
_OWN_AUTHORIZATION_HANDLER_CALL_TYPES: Final = _CHAT_BRIDGED_CALL_TYPES
_PROXY_AUTH_CALL_TYPES: Final = _CHAT_BRIDGED_CALL_TYPES | _EMBEDDING_CALL_TYPES


@dataclass(frozen=True, slots=True)
class _CallerHeaders:
    names: frozenset[str]
    call_types: frozenset[str]


_OPENAI_CALLER_HEADERS: Final = _CallerHeaders(_OPENAI_CREDENTIAL_HEADERS, _OPENAI_HEADER_CALL_TYPES)
_CALLER_HEADERS_BY_PROVIDER: Final[Mapping[str, _CallerHeaders]] = MappingProxyType(
    {
        "openai": _OPENAI_CALLER_HEADERS,
        "text-completion-openai": _OPENAI_CALLER_HEADERS,
        "gemini": _CallerHeaders(
            frozenset({"x-goog-api-key"}), _CHAT_CALL_TYPES | _RESPONSES_CALL_TYPES | _EMBEDDING_CALL_TYPES
        ),
        "anthropic": _CallerHeaders(frozenset({"x-api-key", "authorization"}), _NATIVE_MESSAGES_CALL_TYPES),
    }
)
_NO_HEADERS: Final[frozenset[str]] = frozenset()
_PROVIDER_CREDENTIAL_HEADERS: Final = frozenset(
    itertools.chain.from_iterable(headers.names for headers in _CALLER_HEADERS_BY_PROVIDER.values())
)
_API_KEY_HEADERS: Final = ("x-api-key", "x-goog-api-key")
_HEADER_FIELDS: Final = ("extra_headers", "headers")
_HEADERS_ADAPTER: Final = TypeAdapter(Mapping[object, object])
_SCOPED_HEADER_ENTRIES_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_CallRoute: TypeAlias = Literal["responses", "chat", "image", "other"]
_OBJECTS_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def mark_advisor_orchestration_failure(exception: BaseException) -> None:
    """Tag an exception as originating from advisor orchestration rather than the
    health of the router-selected deployment.

    Advisor orchestration failures (an advisor sub-call that targets different
    provider/credentials, or the orchestration loop exceeding max_uses) are not
    caused by the selected deployment, so they must not be attributed to (and
    cool down) that otherwise-healthy deployment. The exception object is tagged
    rather than wrapped so its type is preserved and the router's retry/fallback
    classification and the client-facing error are unchanged.
    """
    setattr(exception, _ADVISOR_ORCHESTRATION_FAILURE_ATTR, True)


def is_advisor_orchestration_failure(exception: BaseException | None) -> bool:
    """Whether ``exception`` was tagged by ``mark_advisor_orchestration_failure``."""
    return bool(getattr(exception, _ADVISOR_ORCHESTRATION_FAILURE_ATTR, False))


def mark_deployment_selection_failure(exception: BaseException) -> None:
    setattr(exception, _DEPLOYMENT_SELECTION_FAILURE_ATTR, True)


def is_failure_outside_selected_deployment(exception: BaseException | None) -> bool:
    return (
        is_advisor_orchestration_failure(exception)
        or isinstance(exception, (MissingMessageRoleError, UnresolvablePreviousResponseError))
        or is_previous_response_rejected(exception)
        or is_answer_without_an_image(exception)
        or bool(getattr(exception, _DEPLOYMENT_SELECTION_FAILURE_ATTR, False))
    )


def is_previous_response_rejected(exception: BaseException | None) -> bool:
    rejected_param: Final[object] = getattr(exception, "param", None)
    return rejected_param == "previous_response_id"


_BACKGROUND_RESPONSE_POLL_CALL_ORIGINS: Final[frozenset[InternalCallOrigin]] = frozenset(
    {BACKGROUND_RESPONSE_COST_POLL_CALL_ORIGIN, BACKGROUND_RESPONSE_STATUS_POLL_CALL_ORIGIN}
)


def is_background_response_poll_not_found(exception: Exception, litellm_params: Mapping[str, object]) -> bool:
    """Whether a background response poll, a status check or the billed read, failed with a provider 404."""
    return getattr(exception, "status_code", None) == 404 and any(
        isinstance(candidate, Mapping)
        and candidate.get(INTERNAL_CALL_ORIGIN_METADATA_KEY) in _BACKGROUND_RESPONSE_POLL_CALL_ORIGINS
        for candidate in (litellm_params.get("metadata"), litellm_params.get("litellm_metadata"))
    )


def is_video_lookup_not_found(exception: object, failure_kwargs: Mapping[str, object]) -> bool:
    """Whether a call on an existing video id failed with a provider 404: the video is not on that account."""
    return getattr(exception, "status_code", None) == 404 and failure_kwargs.get("call_type") in VIDEO_ID_CALL_TYPES


def is_message_thread_not_found(exception: object) -> bool:
    """Whether a message-thread continue failed with Anthropic's 404 ``thread_not_found``: the caller's
    ``previous_message_id`` is stale and the SDK replays the conversation, the deployment is healthy."""
    return getattr(exception, "status_code", None) == 404 and MESSAGE_THREAD_NOT_FOUND_ERROR_CODE in str(exception)


# The calls on an existing response id. ``compact_responses`` is left out: it sends a model and input,
# so its 404 can mean a missing model rather than a missing response.
RESPONSE_ID_CALL_TYPES: Final = frozenset(
    {
        "aget_responses",
        "get_responses",
        "adelete_responses",
        "delete_responses",
        "acancel_responses",
        "cancel_responses",
        "alist_input_items",
    }
)


def is_response_lookup_not_found(exception: object, failure_kwargs: Mapping[str, object]) -> bool:
    """Whether a call on an existing response id failed with a provider 404: the response is not on that account."""
    return getattr(exception, "status_code", None) == 404 and failure_kwargs.get("call_type") in RESPONSE_ID_CALL_TYPES


_EXCEPTION_POLICY_FIELDS: Final[tuple[tuple[type, str], ...]] = (
    # ContentPolicyViolationError subclasses BadRequestError, so it must be checked first.
    (litellm.ContentPolicyViolationError, "ContentPolicyViolationErrorAllowedFails"),
    (litellm.BadRequestError, "BadRequestErrorAllowedFails"),
    (litellm.AuthenticationError, "AuthenticationErrorAllowedFails"),
    (litellm.Timeout, "TimeoutErrorAllowedFails"),
    (litellm.RateLimitError, "RateLimitErrorAllowedFails"),
    (litellm.InternalServerError, "InternalServerErrorAllowedFails"),
    (litellm.ServiceUnavailableError, "ServiceUnavailableErrorAllowedFails"),
    (litellm.BadGatewayError, "BadGatewayErrorAllowedFails"),
    (litellm.NotFoundError, "NotFoundErrorAllowedFails"),
)


def _first_present(*sources: Mapping[str, object] | None, key: str) -> int | float | None:
    """Return *key* from the first source mapping where it's set, so callers can
    support a setting living in more than one deployment config location. Sources
    are checked in order from most to least specific to that setting. Only a number
    counts: a bool or a string is skipped, so the router default applies."""
    for source in sources:
        if source is None:
            continue
        value = source.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
    return None


class _CooldownPolicyModelInfo(TypedDict, total=False):
    allowed_fails_policy: ReadOnly[object]
    allowed_fails: ReadOnly[int | None]


def _get_deployment_cooldown_policy(
    ctx: "RoutingContext",
    deployment: str,
) -> tuple[Mapping[str, int] | None, int | None]:
    """Return (allowed_fails_policy, allowed_fails) from deployment model_info, or (None, None).

    `model_info` is the only supported location for these two fields (unlike
    `cooldown_time`, they have no pre-existing `litellm_params` precedent): `litellm_params`
    gets copied wholesale into the actual provider call kwargs (see e.g.
    Router._image_generation's `data = deployment["litellm_params"].copy()`), so a new
    field placed there would leak into the outgoing LLM request instead of staying
    router-internal.
    """
    dep: Final = ctx.registry().deployment_dict(deployment)
    if dep is None:
        return None, None
    mi: Final[_CooldownPolicyModelInfo] = dep.get("model_info") or _CooldownPolicyModelInfo()
    raw: Final = mi.get("allowed_fails_policy")
    policy: Final[Mapping[str, int] | None] = raw if isinstance(raw, dict) else None
    allowed: Final[int | None] = mi.get("allowed_fails")
    return policy, allowed


def _resolve_allowed_fails_from_policy(
    policy: Mapping[str, int] | None,
    exception: Exception,
) -> int | None:
    """Match *exception* against *policy* and return the configured allowed-fail count, or None."""
    if policy is None:
        return None
    for exc_type, field in _EXCEPTION_POLICY_FIELDS:
        if isinstance(exception, exc_type):
            value = policy.get(field)
            if value is not None:
                return value
    return None


def _should_cooldown_based_on_deployment_policy(
    ctx: "RoutingContext",
    deployment: str,
    original_exception: Exception,
    dep_policy: Mapping[str, int] | None,
    dep_allowed_fails: int | None,
    is_single_deployment_model_group: bool,
) -> bool:
    """Resolve deployment-level allowed-fails and delegate to the shared counting logic.

    When the deployment's policy doesn't cover *original_exception*'s type and no
    deployment-wide `allowed_fails` is set either, defer to router-level behavior
    instead of forcing an immediate cooldown.

    A generic, deployment-wide `allowed_fails` predates this feature's per-exception-type
    policy and is a much less deliberate opt-in, so on a single-deployment model group it
    still defers to the "avoid cooldowns on single deployment model groups" safety net
    (see `_should_cooldown_deployment`'s BASE CASE) rather than silently disabling it. An
    explicit, named-exception-type `allowed_fails_policy` entry is unambiguous enough to
    override that safety net, matching `_has_explicit_allowed_fails_policy_for_exception`.
    """
    allowed_fails_from_policy: Final = _resolve_allowed_fails_from_policy(dep_policy, original_exception)
    if (
        allowed_fails_from_policy is None
        and is_single_deployment_model_group
        and (dep_allowed_fails is not None or ctx.settings().allowed_fails_for(original_exception) is None)
    ):
        return False

    allowed_fails_override: Final[int | None] = (
        allowed_fails_from_policy if allowed_fails_from_policy is not None else dep_allowed_fails
    )
    cache_key_suffix: Final[str | None] = (
        type(original_exception).__name__
        if allowed_fails_from_policy is not None
        else ("generic" if dep_allowed_fails is not None else None)
    )

    dep: Final = ctx.registry().deployment_dict(deployment)
    cooldown_time_override: Final = (
        _first_present(dep.get("model_info"), dep.get("litellm_params"), key="cooldown_time")
        if dep is not None
        else None
    )

    return should_cooldown_based_on_allowed_fails_policy(
        ctx=ctx,
        deployment=deployment,
        original_exception=original_exception,
        allowed_fails_override=allowed_fails_override,
        cooldown_time_override=cooldown_time_override,
        cache_key_suffix=cache_key_suffix,
    )


def _has_explicit_allowed_fails_policy_for_exception(
    ctx: "RoutingContext",
    deployment: str | None,
    original_exception: Exception,
) -> bool:
    """True if this deployment has an explicit, deployment-level allowed_fails_policy
    entry matching *original_exception*'s type.

    `_is_cooldown_required` skips cooldown evaluation for most 4XX errors (BadRequestError,
    ContentPolicyViolationError) by default, since a generic client error is usually not the
    deployment's fault. A deployment-level allowed_fails_policy entry naming that exact
    exception type is this PR's own per-deployment opt-in, so it overrides that default.

    Deliberately scoped to the deployment level only, and to the named-exception-type
    policy dict rather than a plain `allowed_fails` integer: a pre-existing router-wide
    `allowed_fails_policy` (or a deployment's generic `allowed_fails`) predates this
    feature and must keep its existing behavior for 4XX types `_is_cooldown_required`
    already excludes, rather than silently start cooling down deployments whose configs
    never opted into this specific override.
    """
    if deployment is None:
        return False
    dep_policy, _ = _get_deployment_cooldown_policy(ctx, deployment)
    return _resolve_allowed_fails_from_policy(dep_policy, original_exception) is not None


def _is_cooldown_required(
    ctx: "RoutingContext",
    model_id: str,
    exception_status: str | int,
    exception_str: str | None = None,
) -> bool:
    """
    A function to determine if a cooldown is required based on the exception status.

    Parameters:
        model_id (str) The id of the model in the model list
        exception_status (Union[str, int]): The status of the exception.

    Returns:
        bool: True if a cooldown is required, False otherwise.
    """
    try:
        ignored_strings: Final = ["APIConnectionError"]
        if exception_str is not None:  # don't cooldown on litellm api connection errors errors
            for ignored_string in ignored_strings:
                if ignored_string in exception_str:
                    return False

        if isinstance(exception_status, str):
            if len(exception_status) == 0:
                return False
            exception_status = int(exception_status)

        if exception_status >= 400 and exception_status < 500:
            if exception_status == 429:
                # Cool down 429 Rate Limit Errors
                return True

            elif exception_status in (401, 402, 408, 404):
                return True

            else:
                # Do NOT cool down all other 4XX Errors
                return False

        else:
            # should cool down for all other errors
            return True

    except Exception:
        # Catch all - if any exceptions default to cooling down
        return True


def _is_per_user_provider_request(request_kwargs: Mapping[str, object]) -> bool:
    from litellm.llms.github_copilot.per_user_auth import (
        is_github_copilot_per_user_request,
    )

    return is_github_copilot_per_user_request(request_kwargs) or is_github_copilot_per_user_request(
        request_kwargs.get("litellm_params")
    )


def _should_run_cooldown_logic(
    ctx: "RoutingContext",
    deployment: str | None,
    exception_status: str | int,
    original_exception: Exception,
    time_to_cooldown: float | None = None,
    request_kwargs: Mapping[str, object] | None = None,
) -> bool:
    """
    Helper that decides if cooldown logic should be run
    Returns False if cooldown logic should not be run

    Does not run cooldown logic when:
    - router.disable_cooldowns is True
    - deployment is None
    - _is_cooldown_required() returns False
    - deployment is in ctx.settings().provider_default_deployment_ids
    - exception_status is not one that should be immediately retried (e.g. 401)
    """
    if deployment is None or ctx.registry().resolve(deployment, kind="group_of_id") is None:
        verbose_router_logger.debug(
            "Should Not Run Cooldown Logic: deployment id is none or model group can't be found."
        )
        return False

    if isinstance(
        original_exception,
        (
            litellm.CallerCredentialAuthenticationError,
            litellm.CallerCredentialRateLimitError,
        ),
    ):
        verbose_router_logger.debug(
            "Should Not Run Cooldown Logic: caller-credential errors are scoped to one user's connection"
        )
        return False

    if isinstance(
        original_exception,
        (litellm.MalformedRequestFieldError, litellm.UnsupportedEndpointError, litellm.DocumentFetchError),
    ):
        verbose_router_logger.debug(
            "Should Not Run Cooldown Logic: litellm rejected the request before calling the deployment"
        )
        return False

    if request_kwargs is not None and _is_per_user_provider_request(request_kwargs):
        verbose_router_logger.debug(
            "Should Not Run Cooldown Logic: the failure came from one caller's per-user provider session"
        )
        return False

    if deployment is not None:
        failed_deployment: Final = ctx.registry().deployment(deployment)
        if failed_deployment is not None:
            from litellm.llms.github_copilot.per_user_auth import (
                github_copilot_per_user_credential_name,
            )

            failed_litellm_params: Final = getattr(failed_deployment, "litellm_params", None)
            if github_copilot_per_user_credential_name(failed_litellm_params) is not None:
                verbose_router_logger.debug(
                    "Should Not Run Cooldown Logic: the failed deployment authenticates per caller"
                )
                return False

    #########################################################
    # If time_to_cooldown is 0 or 0.0000000, don't run cooldown logic
    #########################################################
    if time_to_cooldown is not None and math.isclose(a=time_to_cooldown, b=0.0, abs_tol=1e-9):
        verbose_router_logger.debug("Should Not Run Cooldown Logic: time_to_cooldown is effectively 0")
        return False

    if ctx.settings().disable_cooldowns:
        verbose_router_logger.debug("Should Not Run Cooldown Logic: disable_cooldowns is True")
        return False

    if deployment is None:
        verbose_router_logger.debug("Should Not Run Cooldown Logic: deployment is None")
        return False

    if not _is_cooldown_required(
        ctx=ctx,
        model_id=deployment,
        exception_status=exception_status,
        exception_str=str(original_exception),
    ) and not _has_explicit_allowed_fails_policy_for_exception(
        ctx=ctx,
        deployment=deployment,
        original_exception=original_exception,
    ):
        verbose_router_logger.debug("Should Not Run Cooldown Logic: _is_cooldown_required returned False")
        return False

    if deployment in ctx.settings().provider_default_deployment_ids:
        verbose_router_logger.debug("Should Not Run Cooldown Logic: deployment is in provider_default_deployment_ids")
        return False

    return True


_FALLBACK_ENTRIES_ADAPTER: Final = TypeAdapter(tuple[object, ...])
_FALLBACK_ENTRY_ADAPTER: Final = TypeAdapter(Mapping[str, list[str | Mapping[str, object]] | str])


def _fallback_target_name(target: str | Mapping[str, object]) -> str:
    return target if isinstance(target, str) else str(target.get("model", ""))


def _fallback_target_names(
    targets: Sequence[str | Mapping[str, object]] | str,
) -> list[str]:  # mutable-ok: mirrors get_fallback_model_group's fallbacks shape
    return [targets] if isinstance(targets, str) else [_fallback_target_name(target) for target in targets]


def _fallback_chain_names(
    entry: object,
) -> Mapping[str, list[str]] | None:  # mutable-ok: mirrors get_fallback_model_group's fallbacks shape
    try:
        validated: Final = _FALLBACK_ENTRY_ADAPTER.validate_python(entry)
    except ValidationError:
        return None
    return {key: _fallback_target_names(targets) for key, targets in validated.items()}


def _fallback_entries(configured: object) -> tuple[object, ...]:
    try:
        return _FALLBACK_ENTRIES_ADAPTER.validate_python(configured)
    except ValidationError:
        return ()


def _has_fallback_group(ctx: "RoutingContext", requested_model_group: str | None) -> bool:
    from litellm.router_utils.fallback_event_handlers import get_fallback_model_group

    configured: Final[object] = ctx.settings().fallbacks
    if requested_model_group is None or not configured:
        return False
    chains: Final = tuple(
        chain for chain in map(_fallback_chain_names, _fallback_entries(configured)) if chain is not None
    )
    fallback_group, _ = get_fallback_model_group(fallbacks=chains, model_group=requested_model_group)
    return bool(fallback_group)


def _should_cooldown_deployment(
    ctx: "RoutingContext",
    deployment: str,
    exception_status: str | int,
    original_exception: Exception,
    requested_model_group: str | None = None,
) -> bool:
    """
    Helper that decides if a deployment should be put in cooldown

    Returns True if the deployment should be put in cooldown
    Returns False if the deployment should not be put in cooldown


    Deployment is put in cooldown when:
    - v2 logic (Current):
    cooldown if:
        - got a 429 error from LLM API
        - if %fails/%(successes + fails) > ALLOWED_FAILURE_RATE_PER_MINUTE
        - got 401 Auth error, 404 NotFounder - checked by litellm._should_retry()



    - v1 logic (Legacy): if allowed fails or allowed fail policy set, coolsdown if num fails in this minute > allowed fails
    """
    model_group: Final = ctx.registry().resolve(deployment, kind="group_of_id")
    is_single_deployment_model_group = False
    if model_group is not None and len(model_group) == 1:
        is_single_deployment_model_group = not (
            ctx.registry().resolve(requested_model_group, kind="routing_group_alternatives")
            or ctx.registry().resolve(deployment, kind="team_model_alternatives")
        )
    is_lone_deployment: Final = is_single_deployment_model_group and not _has_fallback_group(ctx, requested_model_group)

    exception_status_int: Final = cast_exception_status_to_int(exception_status)
    dep_policy, dep_allowed_fails = _get_deployment_cooldown_policy(ctx, deployment)
    if (
        is_single_deployment_model_group
        and exception_status_int == 402
        and _resolve_allowed_fails_from_policy(dep_policy, original_exception) is None
        and ctx.settings().allowed_fails_for(original_exception) is None
    ):
        return False

    ## CHECK DEPLOYMENT-LEVEL POLICY FIRST (overrides router-level)
    if dep_policy is not None or dep_allowed_fails is not None:
        return _should_cooldown_based_on_deployment_policy(
            ctx,
            deployment,
            original_exception,
            dep_policy,
            dep_allowed_fails,
            is_lone_deployment,
        )

    ## BASE CASE - single deployment
    if ctx.settings().allowed_fails_policy is None and _is_allowed_fails_set_on_router(ctx=ctx) is False:
        num_successes_this_minute: Final = get_deployment_successes_for_current_minute(
            ctx=ctx, deployment_id=deployment
        )
        num_fails_this_minute: Final = get_deployment_failures_for_current_minute(ctx=ctx, deployment_id=deployment)

        total_requests_this_minute: Final = num_successes_this_minute + num_fails_this_minute
        percent_fails = 0.0
        if total_requests_this_minute > 0:
            percent_fails = num_fails_this_minute / (num_successes_this_minute + num_fails_this_minute)
        verbose_router_logger.debug(
            "percent fails for deployment = %s, percent fails = %s, num successes = %s, num fails = %s",
            deployment,
            percent_fails,
            num_successes_this_minute,
            num_fails_this_minute,
        )

        if exception_status_int == 429 and not is_single_deployment_model_group:
            return True
        elif percent_fails == 1.0 and total_requests_this_minute >= SINGLE_DEPLOYMENT_TRAFFIC_FAILURE_THRESHOLD:
            # Cooldown if all requests failed and we have reasonable traffic
            return True
        elif (
            percent_fails > DEFAULT_FAILURE_THRESHOLD_PERCENT
            and total_requests_this_minute >= DEFAULT_FAILURE_THRESHOLD_MINIMUM_REQUESTS
            and not is_single_deployment_model_group  # by default we should avoid cooldowns on single deployment model groups
        ):
            # Only apply error rate cooldown when we have enough requests to make the percentage meaningful
            return True

        elif litellm.should_retry(status_code=exception_status_int) is False:
            return True

        return False
    else:
        if is_lone_deployment and ctx.settings().allowed_fails_for(original_exception) is None:
            return False
        return should_cooldown_based_on_allowed_fails_policy(
            ctx=ctx,
            deployment=deployment,
            original_exception=original_exception,
        )


@renamed_router_param("litellm_router_instance")
def set_cooldown_deployments(
    ctx: "RoutingContext",
    original_exception: Exception,
    exception_status: str | int,
    deployment: str | None = None,
    time_to_cooldown: float | None = None,
    requested_model_group: str | None = None,
    request_kwargs: Mapping[str, object] | None = None,
) -> bool:
    """
    Add a model to the list of models being cooled down for that minute, if it exceeds the allowed fails / minute

    or

    the exception is not one that should be immediately retried (e.g. 401)

    Returns:
    - True if the deployment should be put in cooldown
    - False if the deployment should not be put in cooldown
    """
    verbose_router_logger.debug("checks 'should_run_cooldown_logic'")

    if (
        _should_run_cooldown_logic(
            ctx=ctx,
            deployment=deployment,
            exception_status=exception_status,
            original_exception=original_exception,
            time_to_cooldown=time_to_cooldown,
            request_kwargs=request_kwargs,
        )
        is False
        or deployment is None
    ):
        verbose_router_logger.debug("should_run_cooldown_logic returned False")
        return False

    exception_status_int: Final = cast_exception_status_to_int(exception_status)
    verbose_router_logger.debug("Attempting to add %s to cooldown list", deployment)

    if _should_cooldown_deployment(
        ctx=ctx,
        deployment=deployment,
        exception_status=exception_status,
        original_exception=original_exception,
        requested_model_group=requested_model_group,
    ):
        ctx.health().cooldowns.add_deployment_to_cooldown(
            model_id=deployment,
            original_exception=original_exception,
            exception_status=exception_status_int,
            cooldown_time=time_to_cooldown,
        )

        # Trigger cooldown callback handler
        asyncio.create_task(
            router_cooldown_event_callback(
                ctx=ctx,
                deployment_id=deployment,
                exception_status=exception_status,
                cooldown_time=time_to_cooldown,
            )
        )
        return True
    return False


_set_cooldown_deployments = set_cooldown_deployments


@renamed_router_param("litellm_router_instance")
async def async_get_cooldown_deployments(
    ctx: "RoutingContext",
    parent_otel_span: Span | None,
) -> list[str]:
    """
    Async implementation of 'get_cooldown_deployments'
    """
    model_ids: Final = ctx.registry().names(kind="ids")
    cooldown_models: Final = await ctx.health().cooldowns.async_get_active_cooldowns(
        model_ids=model_ids,
        parent_otel_span=parent_otel_span,
    )

    cached_value_deployment_ids = []
    if (
        cooldown_models is not None
        and isinstance(cooldown_models, list)
        and len(cooldown_models) > 0
        and isinstance(cooldown_models[0], tuple)
    ):
        cached_value_deployment_ids = [cv[0] for cv in cooldown_models]

    verbose_router_logger.debug("retrieve cooldown models: %s", cooldown_models)
    return cached_value_deployment_ids


_async_get_cooldown_deployments = async_get_cooldown_deployments


@renamed_router_param("litellm_router_instance")
async def async_get_cooldown_deployments_with_debug_info(
    ctx: "RoutingContext",
    parent_otel_span: Span | None,
) -> list[tuple[str, CooldownCacheValue]]:
    """
    Async implementation of 'get_cooldown_deployments'
    """
    model_ids: Final = ctx.registry().names(kind="ids")
    cooldown_models: Final = await ctx.health().cooldowns.async_get_active_cooldowns(
        model_ids=model_ids, parent_otel_span=parent_otel_span
    )

    verbose_router_logger.debug("retrieve cooldown models: %s", cooldown_models)
    return cooldown_models


_async_get_cooldown_deployments_with_debug_info = async_get_cooldown_deployments_with_debug_info


@renamed_router_param("litellm_router_instance")
def get_cooldown_deployments(ctx: "RoutingContext", parent_otel_span: Span | None) -> list[str]:
    """
    Get the list of models being cooled down for this minute
    """
    # get the current cooldown list for that minute

    # ----------------------
    # Return cooldown models
    # ----------------------
    model_ids: Final = ctx.registry().names(kind="ids")

    cooldown_models: Final = ctx.health().cooldowns.get_active_cooldowns(
        model_ids=model_ids, parent_otel_span=parent_otel_span
    )

    cached_value_deployment_ids = []
    if (
        cooldown_models is not None
        and isinstance(cooldown_models, list)
        and len(cooldown_models) > 0
        and isinstance(cooldown_models[0], tuple)
    ):
        cached_value_deployment_ids = [cv[0] for cv in cooldown_models]

    return cached_value_deployment_ids


_get_cooldown_deployments = get_cooldown_deployments


def _deployment_api_base(ctx: "RoutingContext", model_id: str) -> str | None:
    deployment: Final = ctx.registry().deployment(model_id)
    api_base: Final = deployment.litellm_params.api_base if deployment else None
    return None if api_base is None else mask_api_base_credentials(api_base)


@renamed_router_param("litellm_router_instance")
def get_cooldown_deployment_info(
    ctx: "RoutingContext", route_model_ids: Collection[str], cooldown_list: Sequence[str]
) -> tuple[CooldownDeploymentInfo, ...]:
    """
    The deployments the router resolved for this request (`route_model_ids`) that are in `cooldown_list`, each
    with its masked api_base
    """
    return tuple(
        CooldownDeploymentInfo(model_id=model_id, api_base=_deployment_api_base(ctx, model_id))
        for model_id in cooldown_list
        if model_id in route_model_ids
    )


@renamed_router_param("litellm_router_instance")
def should_cooldown_based_on_allowed_fails_policy(
    ctx: "RoutingContext",
    deployment: str,
    original_exception: Exception,
    allowed_fails_override: int | None = None,
    cooldown_time_override: float | None = None,
    cache_key_suffix: str | None = None,
) -> bool:
    """
    Check if fails are within the allowed limit and update the number of fails.

    When *allowed_fails_override* / *cooldown_time_override* are supplied they
    take precedence over the router-level values (used by deployment-level overrides).

    The counter lives in the cooldown store (Redis when configured), so
    every worker process increments the same key and the threshold applies fleet-wide.

    When *cache_key_suffix* is supplied the fail counter is keyed as
    ``deployment:{deployment}:allowed_fails:{cache_key_suffix}`` so that different
    exception types are tracked independently per deployment.

    Returns:
    - True if fails exceed the allowed limit (should cooldown)
    - False if fails are within the allowed limit (should not cooldown)
    """
    allowed_fails_from_policy: Final = ctx.settings().allowed_fails_for(original_exception)
    allowed_fails: Final = (
        allowed_fails_override
        if allowed_fails_override is not None
        else (allowed_fails_from_policy if allowed_fails_from_policy is not None else ctx.settings().allowed_fails)
    )
    cooldown_time: Final = (
        cooldown_time_override
        if cooldown_time_override is not None
        else (ctx.settings().cooldown_time or DEFAULT_COOLDOWN_TIME_SECONDS)
    )

    updated_fails: Final = ctx.health().cooldowns.cooldown_store.increment_allowed_fails(
        deployment, cache_key_suffix, cooldown_time
    )
    return updated_fails > allowed_fails


def _is_allowed_fails_set_on_router(
    ctx: "RoutingContext",
) -> bool:
    """
    Check if Router.allowed_fails was passed to the Router or is a Non-default Value

    Returns:
    - True if allowed_fails was passed to the Router, even when it equals the default
    - True if Router.allowed_fails is a Non-default Value
    - False if Router.allowed_fails is None, or is the Default Value and was not passed
    """
    if ctx.settings().allowed_fails is None:
        return False
    if ctx.explicit_allowed_fails is not None:
        return True
    if ctx.settings().allowed_fails != litellm.allowed_fails:
        return True
    return False


def cast_exception_status_to_int(exception_status: object) -> int:
    if isinstance(exception_status, str):
        try:
            exception_status = int(exception_status)
        except Exception:
            verbose_router_logger.debug(
                "Unable to cast exception status to int %s. Defaulting to status=500.", exception_status
            )
            exception_status = 500
    # A bool or a number no HTTP status can be is read as a 500, as the Rust router core reads it.
    if (
        isinstance(exception_status, bool)
        or not isinstance(exception_status, int)
        or not 0 <= exception_status <= 65535
    ):
        return 500
    return exception_status


def is_deployment_stream_ttft_expiry(exception: BaseException | None) -> bool:
    """The router's TTFT timer fired on a deadline the deployment configured, not one the caller chose."""
    expiry: Final = (
        exception.original_exception
        if isinstance(exception, MidStreamFallbackError) and exception.original_exception is not None
        else exception
    )
    return is_stream_ttft_expiry(expiry) and getattr(expiry, "stream_ttft_client_side", None) is not True


def is_caller_timeout_408(
    model_call_details: Mapping[str, object],
    exception_status: str | int,
    ended: datetime | None = None,
    *,
    exception: BaseException | None = None,
) -> bool:
    """A 408 is caller-controlled when the caller's timeout elapsed or the router's caller-selected TTFT timer fired.

    ``ended`` overrides ``model_call_details["end_time"]`` for callers that run before the
    failure logger has stamped the current API call's end time.
    """
    if cast_exception_status_to_int(exception_status) != 408:
        return False
    litellm_params: Final = as_str_mapping(model_call_details.get("litellm_params"))
    if litellm_params is None:
        return False
    if litellm_params.get("client_side_stream_ttft_timeout") and is_stream_ttft_expiry(exception):
        return True
    if not litellm_params.get("client_side_timeout"):
        return False
    timeout: Final = litellm_params.get("timeout")
    started: Final = model_call_details.get("api_call_start_time") or model_call_details.get("start_time")
    finished: Final = ended if ended is not None else model_call_details.get("end_time")
    if not isinstance(timeout, (int, float)) or not isinstance(started, datetime) or not isinstance(finished, datetime):
        return False
    return (finished - started).total_seconds() >= timeout


def is_stream_stall(exception: BaseException) -> bool:
    return (
        isinstance(exception, litellm.Timeout)
        and isinstance(exception.__cause__, MidStreamFallbackError)
        and not is_deployment_stream_ttft_expiry(exception)
    )


def is_caller_entra_credential_failure(
    deployment: Deployment | None,
    router_defaults: Mapping[str, object],
    model_call_details: Mapping[str, object],
    exception_status: str | int,
    exception: BaseException,
) -> bool:
    if cast_exception_status_to_int(exception_status) != 401 or deployment is None:
        return False

    from litellm.llms.azure.common_utils import caused_by_entra_rejection

    if not caused_by_entra_rejection(exception):
        return False
    from litellm.llms.azure_ai.common_utils import AZURE_ENTRA_LITELLM_PARAM_KEYS, azure_entra_environment_defaults

    call_params: Final = _call_credential_values(model_call_details)
    configured_by_precedence: Final = _configured_by_precedence(deployment, router_defaults)
    environment: Final = azure_entra_environment_defaults()
    return any(
        call_params.get(key) is not None
        and (call_params.get(key) or environment.get(key))
        != (_first_configured(configured_by_precedence, key) or environment.get(key))
        for key in AZURE_ENTRA_LITELLM_PARAM_KEYS
    )


def is_missing_caller_api_key_failure(
    deployment: Deployment | None,
    router_defaults: Mapping[str, object],
    model_call_details: Mapping[str, object],
    exception_status: object,
) -> bool:
    """The deployment takes its ``api_key`` from callers and holds none of its own, and this caller sent none."""
    if deployment is None or cast_exception_status_to_int(exception_status) not in (401, 403):
        return False
    if "api_key" not in (deployment.litellm_params.configurable_clientside_auth_params or ()):
        return False
    if _call_credential_values(model_call_details).get("api_key"):
        return False
    if _first_configured(_configured_by_precedence(deployment, router_defaults), "api_key"):
        return False
    return not _has_shared_provider_key(deployment)


def _has_shared_provider_key(deployment: Deployment) -> bool:
    return bool(_shared_provider_keys(deployment))


def _shared_provider_keys(deployment: Deployment) -> tuple[str, ...]:
    """The keys a keyless call to the deployment still authenticates with, which the process holds for everyone: a
    global litellm key, or a key one of the provider's own lookups resolves from the environment."""
    model: Final = deployment.litellm_params.model
    provider: Final = deployment.litellm_params.custom_llm_provider or inferred_provider(model)
    if provider is None:
        return _local_shared_provider_keys(deployment)
    return _non_blank_keys(
        (
            *_local_shared_provider_keys(deployment),
            *(_resolved_key(lookup, model, provider) for lookup in (_routing_key, _model_info_key)),
        )
    )


def _local_shared_provider_keys(deployment: Deployment) -> tuple[str, ...]:
    """The shared keys read without a provider lookup, which can reach a secret manager over the network: the global
    litellm key, the provider's own key setting, and its key variables in the environment."""
    provider: Final = deployment.litellm_params.custom_llm_provider or inferred_provider(
        deployment.litellm_params.model
    )
    if provider is None:
        return _non_blank_keys((litellm.api_key,))
    from litellm.utils import (
        _ALTERNATE_KEY_ENV_VARS,  # pyright: ignore[reportPrivateUsage]  # the names validate_environment accepts
    )

    variable: Final = f"{provider.upper()}_API_KEY"
    return _non_blank_keys(
        (
            litellm.api_key,
            getattr(litellm, f"{provider}_key", None),
            *(os.environ.get(name) for name in (variable, *_ALTERNATE_KEY_ENV_VARS.get(variable, ()))),
        )
    )


def _non_blank_keys(candidates: Sequence[object]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(key for key in candidates if isinstance(key, str) and key.strip()))


def _resolved_key(lookup: Callable[[str, str], object], model: str, provider: str) -> object:
    try:
        return lookup(model, provider)
    except Exception:  # noqa: BLE001  # a provider the lookup does not know resolves no key
        return None


def _routing_key(model: str, provider: str) -> object:
    return get_llm_provider(model=model, custom_llm_provider=provider)[2]


def _model_info_key(model: str, provider: str) -> object:
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    info: Final = ProviderConfigManager.get_provider_model_info(model=model, provider=LlmProviders(provider))
    # A lookup the provider inherits reads another provider's variable (OpenCode's reads ``OPENAI_API_KEY``).
    return info.get_api_key(None) if info is not None and "get_api_key" in vars(type(info)) else None


def is_caller_credential_failure(
    deployment: Deployment | None,
    router_defaults: Mapping[str, object],
    model_call_details: Mapping[str, object],
    exception_status: object,
    exception: object = None,
) -> bool:
    if deployment is None:
        return False
    provider: Final = deployment.litellm_params.custom_llm_provider or inferred_provider(
        deployment.litellm_params.model
    )
    status: Final = cast_exception_status_to_int(exception_status)
    call_params: Final = _call_credential_values(model_call_details)
    key_rejected: Final = _rejected_the_key(exception)
    sent: Final = tuple(
        field
        for field in _CALLER_FIELDS_BY_PROVIDER.get(provider or "", ())
        if _blamed(field.blamed_for, status)
        and call_params.get(field.name)
        and not (field.selects_account and key_rejected)
    )
    rejected_accounts: Final = _rejected_account_headers(exception)
    call_type: Final = model_call_details.get("call_type")
    route: Final[_CallRoute] = (
        _call_route(call_type, provider or "", deployment, call_params) if _blamed(_AUTH_REJECTED, status) else "other"
    )
    routed_headers: Final = (
        _caller_credential_headers(
            call_params,
            _call_value("provider_specific_header", call_params, router_defaults, deployment),
            provider or "",
            deployment.litellm_params.model,
            call_type,
            _call_extra_header_names(call_params, router_defaults, deployment),
            route == "responses",
        )
        if _blamed(_AUTH_REJECTED, status)
        else ()
    )
    key_headers_dropped: Final = any(header[0] in _KEY_HEADERS for header in routed_headers) and (
        _sends_its_own_credential(deployment, router_defaults, provider or "", call_type)
    )
    sent_headers: Final = tuple(
        header
        for header in routed_headers
        if (header[0] not in _ACCOUNT_HEADERS or header[0] in rejected_accounts)
        and not (key_headers_dropped and header[0] in _KEY_HEADERS)
    )
    if not sent and not sent_headers:
        return False
    configured_by_precedence: Final = _configured_by_precedence(deployment, router_defaults)
    return any(
        call_params.get(field.name) != _configured_value(configured_by_precedence, field) for field in sent
    ) or not _configured_credential_headers(
        _with_process_credentials(
            configured_by_precedence, deployment, provider or "", sends_process_org=route == "chat"
        ),
        provider or "",
        deployment.litellm_params.model,
        call_type,
        route in ("chat", "image"),
    ).issuperset(sent_headers)


def _with_process_credentials(
    sources: tuple[Mapping[str, object], ...], deployment: Deployment, provider: str, *, sends_process_org: bool
) -> tuple[Mapping[str, object], ...]:
    """The configured sources, plus what the process holds for every call when none of them sets it: its shared
    provider keys for a keyless deployment, and for OpenAI its global organization. A caller header holding the same
    value as the deployment's own then counts as the deployment's."""
    keys: Final = () if _first_configured(sources, "api_key") is not None else _local_shared_provider_keys(deployment)
    orgs: Final = (
        _local_process_organizations()
        if sends_process_org and provider in _OPENAI_PROVIDERS and _first_configured(sources, "organization") is None
        else ()
    )
    return (
        *sources,
        *(MappingProxyType({"api_key": key}) for key in keys),
        *(MappingProxyType({"organization": org}) for org in orgs),
    )


def _local_process_organizations() -> tuple[str, ...]:
    """The organization an OpenAI call sends when nothing configures one, read without a secret manager lookup."""
    return _non_blank_keys((litellm.organization, os.environ.get("OPENAI_ORGANIZATION")))


def _caller_credential_headers(
    call_params: Mapping[str, object],
    provider_specific_header: object,
    provider: str,
    model: str,
    call_type: object,
    deployment_header_names: frozenset[str],
    any_case: bool,
) -> tuple[tuple[str, str], ...]:
    """The credential headers the call sends that the provider authenticates it with on this route: only the
    provider and route pairs whose handler sends a caller's value in place of the deployment's own. They merge as
    the provider call merges them, ``headers`` then ``extra_headers`` then each ``provider_specific_header`` entry,
    a later header of the same spelling replacing an earlier one, while two spellings of one header both go out."""
    caller_headers: Final = _CALLER_HEADERS_BY_PROVIDER.get(provider)
    read_by_provider: Final = (
        caller_headers.names if caller_headers is not None and call_type in caller_headers.call_types else _NO_HEADERS
    )
    replaced: Final = _replaced_header_names(deployment_header_names, any_case)
    headers_field: Final = MappingProxyType(
        {
            name: value
            for name, value in _spelled_credential_headers(call_params.get("headers")).items()
            if _header_key(name, any_case) not in replaced
        }
    )
    scoped: Final = tuple(
        _spelled_credential_headers(entry.get("extra_headers"))
        for entry in _applied_provider_specific_entries(provider_specific_header, provider, model, call_type)
    )
    on_the_wire: Final = functools.reduce(
        lambda merged, later: {**merged, **later},
        (_spelled_credential_headers(call_params.get("extra_headers")), *scoped),
        dict(headers_field),
    )
    return tuple((name.lower(), value) for name, value in on_the_wire.items() if name.lower() in read_by_provider)


def _call_value(
    name: str, call_params: Mapping[str, object], router_defaults: Mapping[str, object], deployment: Deployment
) -> object:
    """A field as the provider call gets it: the request's own whenever the request carries the key, even as null,
    else a router default that is set, else the deployment's, as the router merges them, and the call's named
    credential fills it when that leaves it blank."""
    default: Final = router_defaults.get(name)
    merged: Final = (
        call_params[name]
        if name in call_params
        else default
        if default is not None
        else deployment.litellm_params.model_dump(exclude_none=True).get(name)
    )
    if not is_blank_credential(merged):
        return merged
    return _named_credential_values(_call_credential_name(deployment, router_defaults)).get(name, merged)


def _applied_provider_specific_entries(
    value: object, provider: str, model: str, call_type: object
) -> tuple[Mapping[str, object], ...]:
    """The ``provider_specific_header`` entries the provider call sends on this route, matched against the provider
    it runs under, which on text completions can be ``text-completion-openai`` for an ``openai`` deployment."""
    if call_type not in _PROVIDER_SPECIFIC_HEADER_CALL_TYPES:
        return ()
    runs_under: Final = (
        text_completion_provider(model.removeprefix(f"{provider}/"), provider)
        if call_type in _TEXT_COMPLETION_CALL_TYPES
        else provider
    )
    native_messages: Final = call_type in _NATIVE_MESSAGES_CALL_TYPES and provider in _NATIVE_MESSAGES_PROVIDERS
    return tuple(
        entry for entry in _provider_specific_entries(value) if runs_under in _entry_providers(entry, native_messages)
    )


def _configured_credential_headers(
    sources: Sequence[Mapping[str, object]], provider: str, model: str, call_type: object, sends_organization: bool
) -> frozenset[tuple[str, str]]:
    explicit: Final = itertools.chain.from_iterable(headers.items() for headers in _credential_header_mappings(sources))
    scoped_entries: Final = itertools.chain.from_iterable(
        _applied_provider_specific_entries(source.get("provider_specific_header"), provider, model, call_type)
        for source in sources
    )
    scoped: Final = itertools.chain.from_iterable(
        _credential_headers(entry.get("extra_headers")).items() for entry in scoped_entries
    )
    from_params: Final = itertools.chain.from_iterable(
        _credential_params_as_headers(source, sends_organization) for source in sources
    )
    return frozenset(itertools.chain(explicit, scoped, from_params))


def _credential_params_as_headers(
    source: Mapping[str, object], sends_organization: bool
) -> tuple[tuple[str, str], ...]:
    """The headers configured params put on the wire, an ``organization`` only on a route that sends it."""
    api_key: Final = _resolved_text(source.get("api_key"))
    organization: Final = _resolved_text(source.get("organization")) if sends_organization else None
    bearer_tokens: Final = tuple(
        token for token in (api_key, _resolved_text(source.get("azure_ad_token"))) if token is not None
    )
    return (
        *(((name, api_key) for name in _API_KEY_HEADERS) if api_key is not None else ()),
        *(("authorization", f"Bearer {token}") for token in bearer_tokens),
        *((("openai-organization", organization),) if organization is not None else ()),
    )


def _non_blank_text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _resolved_text(value: object) -> str | None:
    """The value a configured ``oidc/`` or ``os.environ/`` reference puts on the wire, read as the reference checks
    read it."""
    text: Final = _non_blank_text(value)
    return None if text is None else _non_blank_text(_read_key(text))


def _provider_specific_entries(value: object) -> tuple[Mapping[str, object], ...]:
    single: Final = as_str_mapping(value)
    if single is not None:
        return (single,)
    if not isinstance(value, (list, tuple)):
        return ()
    entries: Final = tuple(map(as_str_mapping, _SCOPED_HEADER_ENTRIES_ADAPTER.validate_python(value)))
    return tuple(entry for entry in entries if entry is not None)


def _entry_providers(entry: Mapping[str, object], native_messages: bool) -> frozenset[str]:
    providers: Final = entry.get("custom_llm_provider")
    if (entry.get("native_anthropic_messages_only") and not native_messages) or not isinstance(providers, str):
        return frozenset()
    return frozenset(name.strip() for name in providers.split(","))


def _credential_header_mappings(sources: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, str], ...]:
    return tuple(_credential_headers(source.get(field)) for source, field in itertools.product(sources, _HEADER_FIELDS))


def _credential_headers(headers: object) -> Mapping[str, str]:
    return MappingProxyType({name.lower(): value for name, value in _spelled_credential_headers(headers).items()})


def _spelled_credential_headers(headers: object) -> Mapping[str, str]:
    """Values as they go on the wire, stripped, under the spelling they were sent with, and a blank one still
    replaces any other value of that header, so it is kept on both sides."""
    mapping: Final = as_str_mapping(headers)
    if mapping is None:
        return MappingProxyType({})
    return MappingProxyType(
        {
            name: value.strip()
            for name, value in _HEADERS_ADAPTER.validate_python(mapping).items()
            if isinstance(name, str) and name.lower() in _PROVIDER_CREDENTIAL_HEADERS and isinstance(value, str)
        }
    )


def _rejected_the_key(exception: object) -> bool:
    """The provider said the API key itself is wrong, so an organization the caller picked did not cause it."""
    return getattr(exception, "code", None) == _KEY_REJECTION_CODE or _KEY_REJECTION_MESSAGE in str(exception)


def _rejected_account_headers(exception: object) -> frozenset[str]:
    """The account headers the provider named as what it rejected: OpenAI's error ``code``, or the error body litellm
    kept in the message on routes that drop the code."""
    code: Final = getattr(exception, "code", None)
    message: Final = str(exception)
    return frozenset(
        header
        for header, rejected in _ACCOUNT_REJECTION_CODES_BY_HEADER.items()
        if code in rejected or any(rejection in message for rejection in rejected)
    )


def _sends_its_own_credential(
    deployment: Deployment, router_defaults: Mapping[str, object], provider: str, call_type: object
) -> bool:
    """The deployment's handler drops or overwrites a caller's key header with a credential of its own: an OAuth
    client-credentials or workload identity deployment, an Anthropic deployment on a Claude OAuth token or
    subscription, OpenAI's experimental HTTP handler, or the SDK's ``litellm.proxy_auth`` token. Those two replace
    the caller's header on chat completions, and text completions, Responses, and Messages can be bridged to chat
    completions depending on the model and request, so a caller's key header is not counted on any of them. The
    deployment's settings come from its own params, the router defaults, or its named credential."""
    from litellm.secret_managers.main import get_secret_bool

    sources: Final = _configured_by_precedence(deployment, router_defaults)
    own_keys: Final = _call_api_keys(deployment, router_defaults)
    return (
        any(source.get("oauth_client_credentials") is True for source in sources)
        or any(not WIF_SECRET_BEARING_KEYS.isdisjoint(source) for source in sources)
        or any(source.get("anthropic_auth_type") == "claude_subscription" for source in sources)
        or any(map(_is_unreadable_key, own_keys))
        or (provider == "anthropic" and any(map(_is_claude_oauth_token, own_keys)))
        or (provider in _OPENAI_PROVIDERS and _uses_openai_workload_identity(sources))
        or (litellm.proxy_auth is not None and call_type in _PROXY_AUTH_CALL_TYPES)
        or (
            provider in _OPENAI_PROVIDERS
            and call_type in _OWN_AUTHORIZATION_HANDLER_CALL_TYPES
            and get_secret_bool(_OWN_AUTHORIZATION_HANDLER_FLAG) is True
        )
    )


def _call_api_keys(deployment: Deployment, router_defaults: Mapping[str, object]) -> tuple[object, ...]:
    """The api_key values a call can send. The deployment's own api_key beats a credential the router defaults name."""
    own_key: Final = deployment.litellm_params.api_key
    credential_name: Final = _call_credential_name(deployment, router_defaults)
    credential_applies: Final = own_key is None or credential_name == deployment.litellm_params.litellm_credential_name
    return (
        router_defaults.get("api_key"),
        own_key,
        _named_credential_values(credential_name if credential_applies else None).get("api_key"),
    )


def _is_unreadable_key(api_key: object) -> bool:
    """A key reference that cannot be read fails the call before it reaches the provider, so the deployment's own
    setup is at fault whatever headers the caller sent."""
    return isinstance(api_key, str) and _read_key(api_key) is None


def _is_claude_oauth_token(api_key: object) -> bool:
    if not isinstance(api_key, str):
        return False
    own_key: Final = _read_key(api_key)
    return own_key is not None and own_key.startswith(ANTHROPIC_OAUTH_TOKEN_PREFIX)


def _read_key(api_key: str) -> str | None:
    """The key a reference names, read without network I/O on this failure path (an ``oidc/`` reference only from a
    local kind or the token cache), or None when it cannot be read that way or reads as empty."""
    reference: Final = (
        api_key.removeprefix(_ENV_REFERENCE_PREFIX)
        if api_key.startswith(_ENV_REFERENCE_PREFIX + _OIDC_REFERENCE_PREFIX)
        else api_key
    )
    if reference.startswith(_OIDC_REFERENCE_PREFIX):
        return _local_oidc_secret(reference)
    if reference.startswith(_ENV_REFERENCE_PREFIX):
        return _env_secret(reference)
    return reference


def _local_oidc_secret(reference: str) -> str | None:
    from litellm.secret_managers.main import cached_oidc_token, resolve_local_oidc_reference

    local: Final = resolve_local_oidc_reference(reference)
    if not isinstance(local, str):
        return None
    return cached_oidc_token(reference) if local == reference else local


def _env_secret(reference: str) -> str | None:
    from litellm.secret_managers.main import get_secret_str

    try:
        return get_secret_str(reference) or None
    except Exception:  # noqa: BLE001  # a secret manager failure keeps the old cooldown
        return None


def _uses_openai_workload_identity(sources: tuple[Mapping[str, object], ...]) -> bool:
    """The OpenAI handler's own check for a workload identity token, which reads the identity env vars too."""
    from litellm.llms.openai.workload_identity import resolve_openai_workload_identity_config

    api_key: Final = _first_configured(sources, "api_key")
    api_base: Final = _first_configured(sources, "api_base")
    try:
        config: Final = resolve_openai_workload_identity_config(
            api_key=api_key if isinstance(api_key, str) else None,
            api_base=api_base if isinstance(api_base, str) else None,
            litellm_params=MappingProxyType(
                dict(itertools.chain.from_iterable(source.items() for source in reversed(sources)))
            ),
        )
    except Exception:  # noqa: BLE001  # an incomplete identity raises in the handler too, so keep the old cooldown
        return True
    return config is not None


def _call_extra_header_names(
    call_params: Mapping[str, object], router_defaults: Mapping[str, object], deployment: Deployment
) -> frozenset[str]:
    """The header names, as spelled, that the call's ``extra_headers`` set over a caller's ``headers``."""
    return frozenset(
        _spelled_credential_headers(_call_value("extra_headers", call_params, router_defaults, deployment))
    )


def _call_route(
    call_type: object, provider: str, deployment: Deployment, call_params: Mapping[str, object]
) -> _CallRoute:
    """The wire the call goes out on. The Responses API replaces a caller's ``headers`` entry with an ``extra_headers``
    one in any letter case and sends no organization. Chat and text completions keep both spellings and send the
    configured organization, else the process one. Image generation sends only the configured one, and other routes
    none. A chat, text, or Messages call litellm bridges goes by where it lands."""
    if call_type in _RESPONSES_CALL_TYPES:
        return "responses"
    if call_type in _IMAGE_GENERATION_CALL_TYPES:
        return "image"
    if call_type in _CHAT_CALL_TYPES or call_type in _TEXT_COMPLETION_CALL_TYPES:
        return "responses" if _chat_runs_on_responses(call_type, provider, deployment, call_params) else "chat"
    if call_type not in _NATIVE_MESSAGES_CALL_TYPES:
        return "other"
    from litellm.messages.dispatch import (
        _route_target,  # pyright: ignore[reportPrivateUsage]  # the dispatcher's own route choice
    )
    from litellm.rust_bridge.catalog import Target

    model: Final = deployment.litellm_params.model.removeprefix(f"{provider}/")
    sent_stops: Final = call_params.get("stop_sequences")
    stop_sequences: Final = (
        tuple(stop for stop in _OBJECTS_ADAPTER.validate_python(sent_stops) if isinstance(stop, str))
        if isinstance(sent_stops, (list, tuple))
        else ()
    )
    target: Final = _route_target(
        model,
        model,
        provider or None,
        deployment.model_info.model_dump(exclude_none=True),
        deployment.litellm_params.api_base,
        call_params.get("compaction") is not None,
        stop_sequences or None,
    )
    match target:
        case Target.RESPONSES:
            return "responses"
        case Target.CHAT_COMPLETIONS:
            return "chat"
        case _:
            return "other"


def _chat_runs_on_responses(
    call_type: object, provider: str, deployment: Deployment, call_params: Mapping[str, object]
) -> bool:
    """Whether completion sends this chat or text completion to the Responses API, read with the same bridge check from
    the deployment and the request's own tools and reasoning effort."""
    from litellm.litellm_core_utils.model_param_helper import peek_reasoning_summary_aliases
    from litellm.responses.bridge_check import bridge_reasoning_effort, responses_api_bridge_check

    model: Final = deployment.litellm_params.model.removeprefix(f"{provider}/")
    runs_under: Final = (
        text_completion_provider(model, provider) if call_type in _TEXT_COMPLETION_CALL_TYPES else provider
    )
    sent_tools: Final = call_params.get("tools")
    tools: Final = (
        tuple(tool for tool in map(as_str_mapping, _OBJECTS_ADAPTER.validate_python(sent_tools)) if tool is not None)
        if isinstance(sent_tools, (list, tuple))
        else ()
    )
    effort: Final = call_params.get("reasoning_effort")
    model_info, _ = responses_api_bridge_check(
        model=model,
        custom_llm_provider=runs_under,
        tools=tools or None,
        reasoning_effort=bridge_reasoning_effort(
            effort if isinstance(effort, str) else None,
            call_params.get("extra_body"),
            custom_llm_provider=runs_under,
            api_base=deployment.litellm_params.api_base,
        ),
        reasoning_summary=peek_reasoning_summary_aliases(call_params),
        api_base=deployment.litellm_params.api_base,
        deployment_model_info=deployment.model_info.model_dump(exclude_none=True),
        model_is_provider_local=True,
    )
    return model_info.get("mode") == "responses"


def _header_key(name: str, any_case: bool) -> str:
    return name.lower() if any_case else name


def _replaced_header_names(names: frozenset[str], any_case: bool) -> frozenset[str]:
    return frozenset(_header_key(name, any_case) for name in names)


def _blamed(blamed_for: _AnyFailure | _OnlyStatuses, status: int) -> bool:
    match blamed_for:
        case _AnyFailure():
            return True
        case _OnlyStatuses(statuses=statuses):
            return status in statuses


def _configured_value(sources: tuple[Mapping[str, object], ...], field: _CallerField) -> object:
    return next(
        (
            value
            for name in (field.name, *field.configured_as)
            if (value := _first_configured(sources, name)) is not None
        ),
        None,
    )


def _call_credential_values(model_call_details: Mapping[str, object]) -> Mapping[str, object]:
    return _CREDENTIAL_VALUES_ADAPTER.validate_python(model_call_details.get("litellm_params") or {})


def _configured_by_precedence(
    deployment: Deployment, router_defaults: Mapping[str, object]
) -> tuple[Mapping[str, object], ...]:
    """The router defaults, the deployment's params, and the named credential the call uses: the one the router
    defaults name, which replaces the deployment's own at call time, else the deployment's."""
    return (
        router_defaults,
        _CREDENTIAL_VALUES_ADAPTER.validate_python(deployment.litellm_params.model_dump(exclude_none=True)),
        _named_credential_values(_call_credential_name(deployment, router_defaults)),
    )


def _call_credential_name(deployment: Deployment, router_defaults: Mapping[str, object]) -> str | None:
    default_credential_name: Final = router_defaults.get("litellm_credential_name")
    return (
        default_credential_name
        if isinstance(default_credential_name, str)
        else deployment.litellm_params.litellm_credential_name
    )


def _named_credential_values(credential_name: str | None) -> Mapping[str, object]:
    return _CREDENTIAL_VALUES_ADAPTER.validate_python(
        CredentialAccessor.get_credential_values(credential_name) if credential_name is not None else {}
    )


def _first_configured(sources: tuple[Mapping[str, object], ...], key: str) -> object:
    return next((value for source in sources if (value := source.get(key)) is not None), None)


def is_caller_scoped_auth_failure(deployment: Deployment | None, exception_status: str | int) -> bool:
    if cast_exception_status_to_int(exception_status) not in (401, 403) or deployment is None:
        return False

    token_exchange_endpoint: Final = deployment.litellm_params.token_exchange_endpoint
    if isinstance(token_exchange_endpoint, str) and token_exchange_endpoint:
        return True

    credential_name: Final = deployment.litellm_params.litellm_credential_name
    if credential_name is None:
        return False

    credential_values: Final[Mapping[str, object]] = _CREDENTIAL_VALUES_ADAPTER.validate_python(
        CredentialAccessor.get_credential_values(credential_name)
    )
    credential_token_exchange_endpoint: Final = credential_values.get("token_exchange_endpoint")
    return isinstance(credential_token_exchange_endpoint, str) and bool(credential_token_exchange_endpoint)
