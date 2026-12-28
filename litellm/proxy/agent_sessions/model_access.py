"""Which models a session may call: those it asked for that its agent and its team were both given by name."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import ProxyException, SpecialModelNames
from litellm.proxy.agent_endpoints.auth.agent_access_groups import resolve_agent_access_group_ceiling
from litellm.proxy.agent_sessions.errors import SessionRefusal, session_exception
from litellm.proxy.agent_sessions.gate import AdmittedSession
from litellm.proxy.agent_sessions.routes import stored_video_id
from litellm.proxy.auth.auth_checks import (
    can_object_call_model,
    get_models_from_access_groups,
    get_team_object,
    get_user_object,
)
from litellm.proxy.auth.auth_utils import request_fallback_model_names, video_access_group
from litellm.types.videos.utils import decode_video_id_with_provider

if TYPE_CHECKING:
    from litellm.router import Router

_MODEL_CALLS: Final = frozenset(("model", "video"))


class _PersonModels(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    models: tuple[str, ...]


class CallsModel(Protocol):
    def __call__(self, model: str, models: Sequence[str], /) -> bool:
        """Whether ``models`` names ``model``, with LiteLLM's wildcards and model groups."""
        ...


async def check_session_models(session: AdmittedSession | None, route: str, body: Mapping[str, object]) -> None:
    from litellm.proxy.proxy_server import llm_router

    if session is None or session.route not in _MODEL_CALLS:
        return
    refuses: Final = await _model_rule(session)
    refusal: Final = refuses(
        {**body, "model": _video_model(route, body, llm_router)} if session.route == "video" else body
    )
    if refusal is not None:
        raise session_exception(refusal)


async def callable_session_models(session: AdmittedSession, names: Sequence[str]) -> frozenset[str]:
    """The ``names`` a model call of this session would be let in with."""
    refuses: Final = await _model_rule(replace(session, route="model"))
    return frozenset(name for name in names if refuses({"model": name}) is None)


async def _model_rule(session: AdmittedSession) -> Callable[[Mapping[str, object]], SessionRefusal | None]:
    from litellm.proxy.proxy_server import llm_router, prisma_client, proxy_logging_obj, user_api_key_cache

    grant: Final = session.grant
    ceiling: Final = await resolve_agent_access_group_ceiling(grant.agent_id)
    team: Final = await get_team_object(
        team_id=grant.team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    person: Final = await get_user_object(
        user_id=grant.user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        user_id_upsert=False,
        proxy_logging_obj=proxy_logging_obj,
    )
    team_group_models: Final = await get_models_from_access_groups(
        access_group_ids=team.access_group_ids or (),
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    return partial(
        session_model_refusal,
        session,
        team_models=(*team.models, *team_group_models),
        person_models=_person_limit(_PersonModels.model_validate(person).models if person is not None else ()),
        agent_group_models=tuple(ceiling.models) if ceiling is not None else None,
        calls=session_model_calls(llm_router, grant.team_id),
    )


def _video_model(route: str, body: Mapping[str, object], llm_router: "Router | None") -> object:
    """The model that made the video a call names. Only an uploaded video leaves the choice to the request."""
    from litellm.proxy.video_endpoints.utils import video_reference_to_id

    video_id: Final = stored_video_id(route) or video_reference_to_id(body.get("video"))
    if not video_id:
        return body.get("model")
    return video_access_group(decode_video_id_with_provider(video_id), llm_router)


def _person_limit(models: Sequence[str]) -> tuple[str, ...]:
    """``no-default-models`` means "only what the team gives", which is all a session ever has."""
    return tuple(name for name in models if name != SpecialModelNames.no_default_models.value)


def session_model_refusal(
    session: AdmittedSession,
    body: Mapping[str, object],
    *,
    team_models: Sequence[str],
    person_models: Sequence[str],
    agent_group_models: Sequence[str] | None,
    calls: CallsModel,
) -> SessionRefusal | None:
    """Every model a call could reach must be asked for, and be allowed to the agent and the team by name.

    A person's own list only narrows, because an empty one is how LiteLLM stores "no limit of their own".
    """
    if session.route not in _MODEL_CALLS:
        return None
    agent_lists: Final = tuple(
        models for models in (session.standing.agent_models or None, agent_group_models) if models is not None
    )
    if not agent_lists:
        return SessionRefusal("model_not_allowed", "This agent has no models. An admin has to allow each one")
    if not team_models:
        return SessionRefusal("model_not_allowed", "This team has no models. An admin has to allow each one")
    needed: Final = (session.grant.models, team_models, *agent_lists, *((person_models,) if person_models else ()))
    model: Final = body.get("model")
    if session.route == "video" and model is None:
        return SessionRefusal("model_not_allowed", "LiteLLM can't tell which model made this video")
    if not isinstance(model, str) or not model:
        return SessionRefusal("request_not_allowed", "An agent session has to name one model")
    for name in (model, *request_fallback_model_names(body)):
        if name.startswith("a2a/") or not all(models and calls(name, models) for models in needed):
            return SessionRefusal("model_not_allowed", f"This agent session can't use the model {name}")
    return None


def session_model_calls(llm_router: object, team_id: str) -> CallsModel:
    def calls(model: str, models: Sequence[str]) -> bool:
        try:
            can_object_call_model(
                model=model,
                llm_router=llm_router,  # pyright: ignore[reportArgumentType]  # the proxy global is untyped here
                models=list(models),
                team_id=team_id,
                object_type="key",
            )
        except ProxyException:
            return False
        return True

    return calls
