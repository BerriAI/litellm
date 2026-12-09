import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from fastapi import status
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.constants import SVG_AUTHOR_BUDGET_MODELS_METADATA_KEY, SVG_AUTHOR_DEPLOYMENT_METADATA_KEY
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.clientside_credential_handler import (
    get_dynamic_litellm_params,  # pyright: ignore[reportUnknownVariableType]  # its litellm_params is an untyped dict
    is_clientside_credential,
)
from litellm.litellm_core_utils.llm_response_utils.get_api_base import get_api_base
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.llms.openai.common_utils import get_openai_credentials
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.auth_checks import (
    _unpriced_models_block_message,  # pyright: ignore[reportPrivateUsage]  # the svg author shares chat's unpriced-model rule
    _unpriced_models_in_request,  # pyright: ignore[reportPrivateUsage]  # the svg author shares chat's unpriced-model rule
    can_agent_call_model,
    can_key_call_resolved_model,
    can_user_call_model,
    dashboard_uses_personal_key_team_access,
    get_user_object,
    key_model_aliases_for_auth_check,
)
from litellm.proxy.hooks.model_max_budget_limiter import model_over_budget
from litellm.proxy.litellm_pre_call_utils import customer_request_auth, request_served_model
from litellm.types.images.main import ImageSVGAuthorBudget, ImageSVGAuthorDeployment
from litellm.types.proxy.auth.auth_checks import UserNotFoundError

if TYPE_CHECKING:
    from litellm.router import Router

_SVG_FIELD: Final = "svg"
_SVG_FORM_MODEL_FIELD: Final = "svg[model]"
_EXTRA_BODY_FIELD: Final = "extra_body"
_ROUTER_SETTINGS_FIELD: Final = "router_settings_override"
_SVG_MODEL_PARAM: Final = "svg.model"
_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_KEY_VALUE_PAIRS: Final = TypeAdapter(list[tuple[str, object]])


class _DeploymentParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    model: str
    custom_llm_provider: str | None = None
    api_base: str | None = None
    api_key: str | None = None
    organization: str | None = None
    litellm_credential_name: str | None = None


class _DeploymentInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str | None = None


class _Deployment(BaseModel):
    model_config = ConfigDict(frozen=True)

    litellm_params: _DeploymentParams
    model_info: _DeploymentInfo = _DeploymentInfo()


def _as_object(value: object) -> Mapping[str, object] | None:
    try:
        return _JSON_OBJECT.validate_json(value) if isinstance(value, str) else _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return None


def _author_of(svg: object) -> str | None:
    model: Final = (_as_object(svg) or {}).get("model")
    return model if isinstance(model, str) and model else None


def _as_extra_body(value: object) -> Mapping[str, object] | None:
    parsed: Final = _as_object(value)
    if parsed is not None or isinstance(value, str):
        return parsed
    try:
        return dict(_KEY_VALUE_PAIRS.validate_python(value))
    except ValidationError:
        return None


def _containers(body: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    yield body
    yield _as_extra_body(body.get(_EXTRA_BODY_FIELD)) or {}


_NOT_A_MODEL_NAME: Final = object()


def _author_values_in(container: Mapping[str, object]) -> Iterator[object]:
    svg: Final = _as_object(container.get(_SVG_FIELD))
    if svg is not None and "model" in svg:
        yield svg["model"]
    yield from (
        value if key == _SVG_FORM_MODEL_FIELD else _NOT_A_MODEL_NAME
        for key, value in container.items()
        if key.startswith(_SVG_FORM_MODEL_FIELD)
    )


def _invalid_svg_model(message: str) -> ProxyException:
    return ProxyException(
        message=message,
        type="invalid_request_error",
        param=_SVG_MODEL_PARAM,
        code=status.HTTP_400_BAD_REQUEST,
    )


def _svg_author_models(body: Mapping[str, object]) -> tuple[str, ...]:
    named: Final = tuple(
        name
        for name in chain.from_iterable(_author_values_in(container) for container in _containers(body))
        if name is not None
    )
    if not all(isinstance(name, str) and name for name in named):
        raise _invalid_svg_model("svg.model must be a single model name string")
    return tuple(dict.fromkeys(name for name in named if isinstance(name, str)))


def _encoded_like(original: object, value: Mapping[str, object]) -> object:
    return json.dumps(value) if isinstance(original, str) else dict(value)


def _with_author(svg: object, sent_as: Mapping[str, str]) -> object:
    parsed: Final = _as_object(svg)
    author: Final = None if parsed is None else _author_of(parsed)
    if parsed is None or author is None or author not in sent_as:
        return svg
    return _encoded_like(svg, {**parsed, "model": sent_as[author]})


def _rewritten_svg_fields(container: Mapping[str, object], sent_as: Mapping[str, str]) -> Mapping[str, object]:
    form_author: Final = container.get(_SVG_FORM_MODEL_FIELD)
    return {
        **({_SVG_FIELD: _with_author(container[_SVG_FIELD], sent_as)} if _SVG_FIELD in container else {}),
        **(
            {_SVG_FORM_MODEL_FIELD: sent_as[form_author]}
            if isinstance(form_author, str) and form_author in sent_as
            else {}
        ),
    }


def _rewritten_body_fields(body: Mapping[str, object], sent_as: Mapping[str, str]) -> Mapping[str, object]:
    extra_body: Final = body.get(_EXTRA_BODY_FIELD)
    parsed_extra_body: Final = _as_extra_body(extra_body)
    extra_body_fields: Final[Mapping[str, object]] = (
        {} if parsed_extra_body is None else _rewritten_svg_fields(parsed_extra_body, sent_as)
    )
    return {
        **_rewritten_svg_fields(body, sent_as),
        **(
            {_EXTRA_BODY_FIELD: _encoded_like(extra_body, {**(parsed_extra_body or {}), **extra_body_fields})}
            if extra_body_fields
            else {}
        ),
    }


def _deployments(model_group: str, team_id: str | None, llm_router: "Router | None") -> tuple[_Deployment, ...]:
    deployments: Final[Sequence[object]] = (
        (llm_router.registry().deployments(model_group, team_id=team_id) or ()) if llm_router else ()
    )
    return tuple(_Deployment.model_validate(deployment) for deployment in deployments)


def _provider_and_model(params: _DeploymentParams) -> tuple[str | None, str]:
    try:
        model, provider, _, _ = litellm.get_llm_provider(
            model=params.model, custom_llm_provider=params.custom_llm_provider
        )
    except litellm.BadRequestError:
        return params.custom_llm_provider, params.model
    return provider, model


def _upstream_endpoint(api_base: str | None, provider: str | None, model: str) -> tuple[str, str] | None:
    """The host and path an api_base reaches, with a trailing api version dropped so a provider's default base and
    the same base spelled out with ``/v1`` compare equal, while gateways that pick an account by path stay apart."""
    base: Final = api_base or get_api_base(
        model=model if provider is None else f"{provider}/{model}", optional_params={}
    )
    if not base:
        return None
    parts: Final = urlsplit(base)
    return parts.netloc.lower(), parts.path.rstrip("/").removesuffix("/v1")


def _with_provider_defaults(params: _DeploymentParams, provider: str | None) -> _DeploymentParams:
    if provider != "openai":
        return params
    credentials: Final = get_openai_credentials(
        api_base=params.api_base, api_key=params.api_key, organization=params.organization
    )
    return params.model_copy(
        update={
            "api_base": credentials.api_base,
            "api_key": credentials.api_key,
            "organization": credentials.organization,
        }
    )


def _upstream_account(params: _DeploymentParams) -> tuple[object, ...]:
    provider, model = _provider_and_model(params)
    resolved: Final = _with_provider_defaults(params, provider)
    return (
        provider,
        _upstream_endpoint(resolved.api_base, provider, model),
        resolved.api_key,
        resolved.organization,
        resolved.litellm_credential_name,
    )


def _params_for_request(params: _DeploymentParams, body: Mapping[str, object]) -> _DeploymentParams | None:
    if not is_clientside_credential(body):
        return params
    try:
        dynamic: Final = get_dynamic_litellm_params(litellm_params=params.model_dump(), request_kwargs=body)
        return _DeploymentParams.model_validate(
            {**dynamic, "api_base": dynamic.get("api_base") or dynamic.get("base_url")}
        )
    except (BadRequestError, ValidationError):
        return None


def _image_deployments_billed_like(
    author: _Deployment, body: Mapping[str, object], team_id: str | None, llm_router: "Router | None"
) -> tuple[str, ...]:
    """Image deployments whose call, with any credentials the request brings, runs on the author's account."""
    image_group: Final = body.get("model")
    if not isinstance(image_group, str):
        return ()
    author_account: Final = _upstream_account(author.litellm_params)
    return tuple(
        deployment.model_info.id
        for deployment in _deployments(image_group, team_id, llm_router)
        if deployment.model_info.id is not None
        and (serving := _params_for_request(deployment.litellm_params, body)) is not None
        and _upstream_account(serving) == author_account
    )


def _runnable_by_the_image_provider(
    authors: tuple[_Deployment, ...], body: Mapping[str, object], team_id: str | None, llm_router: "Router | None"
) -> tuple[_Deployment, ...]:
    """The author deployments on the one provider every image deployment uses, since whichever image deployment
    serves the call writes the SVG. An image group spread over several providers, or whose provider is unknown, gets
    none, so the author name goes out as the client sent it."""
    image_group: Final = body.get("model")
    if not isinstance(image_group, str):
        return authors
    image_deployments: Final = _deployments(image_group, team_id, llm_router)
    image_providers: Final = (
        frozenset(_provider_and_model(deployment.litellm_params)[0] for deployment in image_deployments)
        if image_deployments
        else frozenset({_provider_and_model(_DeploymentParams(model=image_group))[0]})
    )
    return tuple(
        author for author in authors if frozenset({_provider_and_model(author.litellm_params)[0]}) == image_providers
    )


def _author_price_stamps(
    authors: tuple[_Deployment, ...],
    provider_model: str,
    body: Mapping[str, object],
    team_id: str | None,
    llm_router: "Router | None",
) -> tuple[ImageSVGAuthorDeployment, ...]:
    """One stamp per author deployment that serves ``provider_model``, naming the image deployments on its account."""
    return tuple(
        ImageSVGAuthorDeployment(
            deployment_id=author.model_info.id, provider_model=provider_model, image_deployment_ids=billed_like
        )
        for author in authors
        if author.model_info.id is not None
        and _provider_and_model(author.litellm_params)[1] == provider_model
        and (billed_like := _image_deployments_billed_like(author, body, team_id, llm_router))
    )


async def _check_key_owner_access(model: str, user_api_key_dict: UserAPIKeyAuth, llm_router: "Router | None") -> None:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    await can_agent_call_model(
        model=model,
        valid_token=user_api_key_dict,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    if user_api_key_dict.team_id is not None or user_api_key_dict.user_id is None:
        return
    if prisma_client is None or dashboard_uses_personal_key_team_access(user_api_key_dict):
        return
    try:
        user_object: Final = await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except UserNotFoundError:
        return
    await can_user_call_model(
        model=model,
        llm_router=llm_router,
        user_object=user_object,
        key_model_aliases=key_model_aliases_for_auth_check(user_api_key_dict),
    )


async def _check_author_access(model: str, valid_token: UserAPIKeyAuth, llm_router: "Router | None") -> None:
    try:
        await can_key_call_resolved_model(
            model=model,
            llm_model_list=llm_router.registry().all() if llm_router else None,
            valid_token=valid_token,
            llm_router=llm_router,
        )
        await _check_key_owner_access(model, valid_token, llm_router)
    except ProxyException as denied:
        raise ProxyException(
            message=denied.message,
            type=denied.type,
            param=_SVG_MODEL_PARAM,
            code=denied.code,
            headers=denied.headers,
        ) from denied


async def _scopes_within_model_budget(model: str, caller: UserAPIKeyAuth) -> bool:
    from litellm.proxy.proxy_server import model_max_budget_limiter

    try:
        for organization_id, organization_budget in (caller.organization_model_max_budgets or {}).items():
            await model_max_budget_limiter.is_organization_within_model_budget(
                organization_id=organization_id,
                organization_model_max_budget=organization_budget,
                model=model,
                team_id=caller.team_id,
            )
        for project_id, project_budget in (caller.project_model_max_budgets or {}).items():
            await model_max_budget_limiter.is_project_within_model_budget(
                project_id=project_id, project_model_max_budget=project_budget, model=model, team_id=caller.team_id
            )
        for tag, tag_budget in (caller.tag_model_max_budgets or {}).items():
            await model_max_budget_limiter.is_tag_within_model_budget(
                tag=tag, tag_model_max_budget=tag_budget, model=model, team_id=caller.team_id
            )
    except litellm.BudgetExceededError:
        return False
    return True


async def _author_scope_over_budget(budget_models: tuple[str, ...], caller: UserAPIKeyAuth) -> str | None:
    for model in budget_models:
        if not await _scopes_within_model_budget(model, caller):
            return model
    return None


async def _refuse_an_author_over_its_budget(budget_models: tuple[str, ...], caller: UserAPIKeyAuth) -> None:
    budgeted: Final = await model_over_budget(budget_models, caller) or await _author_scope_over_budget(
        budget_models, caller
    )
    if budgeted is not None:
        raise ProxyException(
            message=f"Budget exceeded for model={budgeted}, so svg.model cannot use it",
            type=ProxyErrorTypes.budget_exceeded,
            param=_SVG_MODEL_PARAM,
            code=400,
        )


def _refuse_an_unpriced_author(served_author: str, llm_router: "Router | None") -> None:
    if not litellm.block_requests_for_models_without_pricing:
        return
    unpriced: Final = _unpriced_models_in_request(model=served_author, llm_router=llm_router)
    if unpriced:
        raise ProxyException(
            message=_unpriced_models_block_message(unpriced),
            type=ProxyErrorTypes.model_cost_map_missing,
            param=_SVG_MODEL_PARAM,
            code=status.HTTP_403_FORBIDDEN,
        )


def _metadata_with_author_guardrails(
    body: Mapping[str, object], served_author: str, llm_router: "Router | None"
) -> Mapping[str, object] | None:
    """The request metadata with the author deployment's guardrails added, or None when it has none to add."""
    from litellm.proxy.utils import (
        check_and_merge_model_level_guardrails,  # pyright: ignore[reportUnknownVariableType]  # takes and returns the untyped request dict
    )

    metadata: Final = _as_object(body.get("metadata")) or {}
    merged: Final = _as_object(
        check_and_merge_model_level_guardrails(  # pyright: ignore[reportUnknownArgumentType]  # returns the untyped request dict
            data={**body, "metadata": dict(metadata)},
            llm_router=llm_router,
            trust_client_model_info=False,
            model_alias=served_author,
        )
    )
    merged_metadata: Final = _as_object((merged or {}).get("metadata")) or {}
    return None if merged_metadata.get("guardrails") == metadata.get("guardrails") else merged_metadata


def _metadata_with_authors_guardrails(
    body: Mapping[str, object], served_authors: tuple[str, ...], llm_router: "Router | None"
) -> Mapping[str, object] | None:
    original: Final = _as_object(body.get("metadata")) or {}
    merged: Final = reduce(
        lambda metadata, served: (
            _metadata_with_author_guardrails({**body, "metadata": dict(metadata)}, served, llm_router) or metadata
        ),
        served_authors,
        original,
    )
    return None if merged is original else merged


@dataclass(frozen=True, slots=True)
class _AuthorPlan:
    author: str
    served_author: str
    provider_model: str | None
    budget: ImageSVGAuthorBudget
    price_stamps: tuple[ImageSVGAuthorDeployment, ...]


async def svg_author_model_updates(
    body: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router | None",
    metadata_variable_name: str,
) -> Mapping[str, object]:
    """The request fields to replace so every ``svg.model`` the request names is authorized, sent by its provider name,
    and billed by its deployment."""
    authors: Final = _svg_author_models(body)
    if not authors:
        return {}
    plans: Final = tuple([await _authorized_author(author, body, user_api_key_dict, llm_router) for author in authors])
    sent_as: Final = {plan.author: plan.provider_model for plan in plans if plan.provider_model is not None}
    price_stamps: Final = tuple(chain.from_iterable(plan.price_stamps for plan in plans))
    guarded_metadata: Final = _metadata_with_authors_guardrails(
        body, tuple(plan.served_author for plan in plans if plan.provider_model is not None), llm_router
    )
    metadata: Final = (
        guarded_metadata
        if guarded_metadata is not None and metadata_variable_name == "metadata"
        else _as_object(body.get(metadata_variable_name)) or {}
    )
    return {
        **(_rewritten_body_fields(body, sent_as) if sent_as else {}),
        **({"metadata": guarded_metadata} if guarded_metadata is not None else {}),
        metadata_variable_name: {
            **metadata,
            SVG_AUTHOR_BUDGET_MODELS_METADATA_KEY: [plan.budget.model_dump() for plan in plans],
            **(
                {SVG_AUTHOR_DEPLOYMENT_METADATA_KEY: [stamp.model_dump() for stamp in price_stamps]}
                if price_stamps
                else {}
            ),
        },
    }


async def _authorized_author(
    author: str,
    body: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router | None",
) -> _AuthorPlan:
    model_group_alias: Final = (_as_object(body.get(_ROUTER_SETTINGS_FIELD)) or {}).get("model_group_alias")
    grouped_author: Final = resolve_model_group_alias(model_group_alias, author) or author
    served_author: Final = request_served_model(grouped_author, user_api_key_dict, None, llm_router)
    served_without_key_aliases: Final = request_served_model(
        grouped_author, user_api_key_dict.model_copy(update={"aliases": {}}), None, llm_router
    )
    auth: Final[UserAPIKeyAuth] = customer_request_auth(body) or user_api_key_dict
    without_key_aliases: Final = auth.model_copy(update={"aliases": {}})
    author_deployments: Final = _runnable_by_the_image_provider(
        _deployments(served_author, user_api_key_dict.team_id, llm_router), body, user_api_key_dict.team_id, llm_router
    )
    deployment: Final = next(iter(author_deployments), None)
    key_aliased_author: Final = (
        ((served_author, without_key_aliases),) if served_author != served_without_key_aliases else ()
    )
    sent_unchanged_author: Final = () if deployment is not None else ((author, without_key_aliases),)
    checks: Final = ((grouped_author, auth), *key_aliased_author, *sent_unchanged_author)
    for name, valid_token in checks:
        await _check_author_access(name, valid_token, llm_router)
    _refuse_an_unpriced_author(served_author, llm_router)
    budget_models: Final = tuple(dict.fromkeys((*(name for name, _ in checks), served_author)))
    await _refuse_an_author_over_its_budget(budget_models, user_api_key_dict)
    provider_model: Final = None if deployment is None else _provider_and_model(deployment.litellm_params)[1]
    return _AuthorPlan(
        author=author,
        served_author=served_author,
        provider_model=provider_model,
        budget=ImageSVGAuthorBudget(sent_as=provider_model or author, budget_models=budget_models),
        price_stamps=()
        if provider_model is None
        else _author_price_stamps(author_deployments, provider_model, body, user_api_key_dict.team_id, llm_router),
    )
