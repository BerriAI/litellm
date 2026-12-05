from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Final

from starlette.requests import Request

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import DEPLOYMENT_SELECTOR_SCOPE_KEY
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.model_latest_aliases import expand_model_latest_alias
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    collect_matched_model_access_groups,
    get_model_access_group_budgets_batch,
    model_max_budget_of,
    scope_metadata,
)
from litellm.proxy.auth.auth_utils import (
    _get_deployment_default_limit,  # pyright: ignore[reportPrivateUsage]  # the key's per-model default comes from the router's deployments
    get_key_own_model_rate_limit,
)
from litellm.proxy.auth.candidate_model_access import ambiguous_model_name
from litellm.proxy.hooks.model_max_budget_limiter import resolve_model_budget
from litellm.router_api import RegistryReader
from litellm.types.proxy.auth.user_api_key_auth import DeploymentSelector

if TYPE_CHECKING:
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj, LiteLLM_TeamTable
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import PrismaClient, ProxyLogging
    from litellm.router import Router
    from litellm.types.proxy.policy_engine import PolicyMatchContext

_RATE_LIMIT_KEYS: Final = ("model_rpm_limit", "model_tpm_limit", "model_itpm_limit", "model_otpm_limit")
_NO_MODEL: Final = "\x00no-model"


def request_deployment_selector(request: Request | None) -> DeploymentSelector | None:
    scope: Final = as_str_mapping(getattr(request, "scope", None))
    selector: Final = scope.get(DEPLOYMENT_SELECTOR_SCOPE_KEY) if scope is not None else None
    return selector if isinstance(selector, DeploymentSelector) else None


def record_deployment_selector(request: Request, selector: DeploymentSelector) -> None:
    request.scope[DEPLOYMENT_SELECTOR_SCOPE_KEY] = selector  # rebind-ok: downstream hooks share the ASGI request scope


def with_request_deployment_selector(auth: UserAPIKeyAuth, request: Request | None) -> UserAPIKeyAuth:
    selector: Final = request_deployment_selector(request)
    return auth if selector is None else auth.model_copy(update={"deployment_selector": selector})


def _rate_limited_names(name: str, llm_router: RegistryReader) -> frozenset[str]:
    latest: Final = expand_model_latest_alias(name)
    aliases: Final = llm_router.registry().aliases()
    groups: Final = (resolve_model_group_alias(aliases, candidate) for candidate in latest)
    return frozenset((*latest, *(group for group in groups if group is not None)))


def _model_rate_limits(valid_token: UserAPIKeyAuth) -> Iterator[Mapping[str, object]]:
    if valid_token.customer_hierarchy is not None:
        for scope in valid_token.customer_hierarchy.scopes:
            yield scope.model_rpm_limit or {}
            yield scope.model_tpm_limit or {}
    for bucket in (
        scope_metadata(valid_token),
        valid_token.team_metadata,
        valid_token.organization_metadata,
        valid_token.project_metadata,
    ):
        metadata = as_str_mapping(bucket) or {}
        for key in _RATE_LIMIT_KEYS:
            yield as_str_mapping(metadata.get(key)) or {}
    for limits in (
        get_key_own_model_rate_limit(valid_token, "model_rpm_limit"),
        get_key_own_model_rate_limit(valid_token, "model_tpm_limit"),
        valid_token.rpm_limit_per_model,
        valid_token.tpm_limit_per_model,
        valid_token.end_user_model_rpm_limit,
        valid_token.end_user_model_tpm_limit,
    ):
        yield as_str_mapping(limits) or {}


def _has_dynamic_group_limit(names: frozenset[str], llm_router: RegistryReader) -> bool:
    from litellm.proxy.hooks.dynamic_rate_limiter import PROXY_DynamicRateLimitHandler
    from litellm.proxy.hooks.model_capacity_native import NativeDynamicRateLimiter

    enabled: Final = any(
        callback in ("dynamic_rate_limiter", "dynamic_rate_limiter_v3")
        or isinstance(callback, (PROXY_DynamicRateLimitHandler, NativeDynamicRateLimiter))
        for callback in litellm.callbacks
    )
    if not enabled:
        return False
    groups: Final = (llm_router.registry().group(name) for name in names)
    return any(group is not None and (group.rpm is not None or group.tpm is not None) for group in groups)


def _has_model_rate_limit(valid_token: UserAPIKeyAuth, name: str, llm_router: RegistryReader) -> bool:
    from litellm.proxy.hooks.parallel_request_limiter_v3 import (
        _resolve_ptu_team_ceiling_via_proxy_router,  # pyright: ignore[reportPrivateUsage]  # the limiter's own PTU ceiling lookup
    )

    names: Final = _rate_limited_names(name, llm_router)
    return (
        any(not names.isdisjoint(limits) for limits in _model_rate_limits(valid_token))
        or _has_dynamic_group_limit(names, llm_router)
        or any(_get_deployment_default_limit(limited, "default_api_key_rpm_limit") is not None for limited in names)
        or any(_get_deployment_default_limit(limited, "default_api_key_tpm_limit") is not None for limited in names)
        or (
            valid_token.team_id is not None
            and any(_resolve_ptu_team_ceiling_via_proxy_router(valid_token.team_id, limited) for limited in names)
        )
    )


def _budgets_a_name(budget: object, names: Sequence[str], team_id: str | None) -> bool:
    typed: Final = as_str_mapping(budget)
    if not typed:
        return False
    return any(resolve_model_budget(model=name, model_max_budget=typed, team_id=team_id) is not None for name in names)


def _has_model_budget(valid_token: UserAPIKeyAuth, name: str) -> bool:
    budgets: Final = (
        model_max_budget_of(valid_token),
        valid_token.user_model_max_budget,
        valid_token.team_model_max_budget,
        valid_token.team_member_model_max_budget,
        valid_token.end_user_model_max_budget,
        *(valid_token.organization_model_max_budgets or {}).values(),
        *(valid_token.project_model_max_budgets or {}).values(),
        *(valid_token.tag_model_max_budgets or {}).values(),
    )
    names: Final = expand_model_latest_alias(name)
    return any(_budgets_a_name(budget, names, valid_token.team_id) for budget in budgets)


def _has_model_guardrails(name: str, team_id: str | None, llm_router: RegistryReader) -> bool:
    deployments: Final = llm_router.registry().deployments(model_name=name, team_id=team_id) or ()
    return any((as_str_mapping(deployment["litellm_params"]) or {}).get("guardrails") for deployment in deployments)


def _policy_protections(context: "PolicyMatchContext", model: str) -> tuple[object, object]:
    from litellm.proxy.policy_engine.policy_resolver import PolicyResolver

    named: Final = context.model_copy(update={"model": model})
    return (
        frozenset(PolicyResolver.resolve_guardrails_for_context(named)),
        PolicyResolver.resolve_pipelines_for_context(named),
    )


def _has_model_policy(context: "PolicyMatchContext", name: str) -> bool:
    from litellm.proxy.policy_engine.policy_registry import get_policy_registry

    if not get_policy_registry().is_initialized():
        return False
    return _policy_protections(context, name) != _policy_protections(context, _NO_MODEL)


def refuse_ambiguous_model_policy(selector: DeploymentSelector | None, context: "PolicyMatchContext") -> None:
    if selector is None or len(selector.public_names) < 2:
        return
    if any(_has_model_policy(context, name) for name in selector.public_names):
        raise ambiguous_model_name(selector.litellm_model)


def has_name_dependent_protection(
    name: str, valid_token: UserAPIKeyAuth, llm_router: RegistryReader, tags: Sequence[str] | None = None
) -> bool:
    from litellm.types.proxy.policy_engine import PolicyMatchContext

    context: Final = PolicyMatchContext(
        team_alias=valid_token.team_alias if isinstance(valid_token.team_alias, str) else None,
        key_alias=valid_token.key_alias if isinstance(valid_token.key_alias, str) else None,
        model=name,
        tags=list(tags) if tags else None,
    )
    return (
        _has_model_guardrails(name, valid_token.team_id, llm_router)
        or _has_model_budget(valid_token, name)
        or _has_model_rate_limit(valid_token, name, llm_router)
        or _has_model_policy(context, name)
    )


async def budgeted_access_groups_of(
    names: Sequence[str],
    valid_token: UserAPIKeyAuth,
    team_object: "LiteLLM_TeamTable | None",
    project_object: "LiteLLM_ProjectTableCachedObj | None",
    llm_router: "Router",
    prisma_client: "PrismaClient | None",
    user_api_key_cache: "UserApiKeyCache",
    proxy_logging_obj: "ProxyLogging",
) -> tuple[str, ...]:
    matched: Final = await collect_matched_model_access_groups(
        require_complete=True,
        model=tuple(names),
        valid_token=valid_token,
        team_object=team_object,
        project_object=project_object,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    budgets: Final = await get_model_access_group_budgets_batch(
        access_group_names=matched,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        require_complete=True,
    )
    return tuple(
        group
        for group, budget in budgets.items()
        if (budget.max_budget is not None and budget.max_budget > 0) or budget.soft_budget is not None
    )


async def refuse_ambiguous_protected_selector(
    selector: DeploymentSelector | None,
    valid_token: UserAPIKeyAuth,
    llm_router: RegistryReader,
    tags: Sequence[str] | None,
    budgeted_access_groups: Callable[[Sequence[str]], Awaitable[Sequence[str]]],
) -> None:
    if selector is None or len(selector.public_names) < 2:
        return
    if any(has_name_dependent_protection(name, valid_token, llm_router, tags) for name in selector.public_names):
        raise ambiguous_model_name(selector.litellm_model)
    try:
        budgeted: Final = await budgeted_access_groups(selector.public_names)
    except Exception as e:  # noqa: BLE001  # fail closed: an unreadable budget must not be read as no budget
        verbose_proxy_logger.warning(
            "Refusing model=%s: access group budget lookup failed: %s", selector.litellm_model, e
        )
        raise ambiguous_model_name(selector.litellm_model) from e
    if budgeted:
        raise ambiguous_model_name(selector.litellm_model)
