from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Final, TypeAlias

import litellm
from litellm.litellm_core_utils.core_helpers import as_str_mapping, without
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.vertex_ai.common_utils import get_vertex_interaction_id_from_url
from litellm.llms.vertex_ai.interactions_passthrough.id_codec import InteractionIdCodec, InvalidInteractionId
from litellm.types.passthrough_endpoints.vertex_ai import VertexDeploymentMetadata, VertexPassThroughCredentials
from litellm.types.router import RouterRateLimitError

if TYPE_CHECKING:
    from litellm.router import Router

InteractionBody: TypeAlias = Mapping[str, object]


def _with_vertex_output_cap(body: InteractionBody) -> InteractionBody:
    cap: Final = body.get("max_tokens")
    if type(cap) is not int:
        return body
    config: Final = as_str_mapping(body.get("generation_config", {}))
    if config is None:
        return body
    requested: Final = config.get("max_output_tokens", cap)
    if type(requested) is not int:
        return body
    return {**without(body, "max_tokens"), "generation_config": {**config, "max_output_tokens": min(requested, cap)}}


@dataclass(frozen=True, slots=True)
class InteractionRoute:
    endpoint: str
    project: str | None
    location: str | None
    body: InteractionBody | None = None
    pinned: bool = False
    credentials: VertexPassThroughCredentials | None = field(default=None, repr=False)
    deployment: VertexDeploymentMetadata | None = field(default=None, repr=False)
    upstream_model: str | None = None

    def accepts_credentials(self, project: str | None, location: str | None) -> bool:
        return not self.pinned or (project in (None, self.project) and location in (None, self.location))

    def upstream_body(self, body: InteractionBody | None) -> InteractionBody | None:
        if self.body is None or body is None:
            return body
        payload: Final = _with_vertex_output_cap(body) if "max_tokens" not in self.body else body
        if self.upstream_model is None or body.get("model") != self.body.get("model"):
            return payload
        return {**payload, "model": self.upstream_model}


@dataclass(frozen=True, slots=True)
class _Deployment:
    model: str
    credentials: VertexPassThroughCredentials = field(repr=False)
    metadata: VertexDeploymentMetadata | None = field(repr=False)


def _vertex_deployment(row: Mapping[str, object]) -> _Deployment | None:
    params: Final = as_str_mapping(row.get("litellm_params")) or {}
    model: Final = params.get("model")
    if params.get("use_in_pass_through") is not True or not isinstance(model, str):
        return None
    override: Final = params.get("custom_llm_provider")
    try:
        upstream, provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=override if isinstance(override, str) else None
        )
    except litellm.BadRequestError:
        return None
    if provider != "vertex_ai":
        return None
    name: Final = params.get("litellm_credential_name")
    named: Final = CredentialAccessor.get_credential_values(name) if isinstance(name, str) else {}
    credentials: Final = VertexPassThroughCredentials.model_validate(
        {key: named.get(key) or params.get(key) for key in ("vertex_project", "vertex_location", "vertex_credentials")}
    )
    if not credentials.vertex_project or not credentials.vertex_location:
        return None
    return _Deployment(upstream, credentials, VertexDeploymentMetadata.from_row(row))


def _deployment_id(row: Mapping[str, object]) -> str | None:
    info: Final = as_str_mapping(row.get("model_info")) or {}
    value: Final = info.get("id")
    return value if isinstance(value, str) else None


async def _select_deployment(
    route: InteractionRoute, model: str, router: Router, call_id: str, team_id: str | None
) -> _Deployment | RouterRateLimitError | litellm.RateLimitError | None:
    registry: Final = router.registry()
    request: Final = {"litellm_call_id": call_id, "metadata": {"user_api_key_team_id": team_id}}
    deployments: Final = registry.deployments(model, source="routable", request=request, call_type="pass_through")
    candidates: Final = {
        _deployment_id(row): target
        for row in deployments
        if registry.includes(row, team_id=team_id) and (target := _vertex_deployment(row)) is not None
    }
    eligible: Final = {
        key: target
        for key, target in candidates.items()
        if route.accepts_credentials(target.credentials.vertex_project, target.credentials.vertex_location)
    }
    if not eligible:
        return next(iter(candidates.values())) if len({target.model for target in candidates.values()}) == 1 else None
    excluded: Final = tuple(
        key for row in deployments if (key := _deployment_id(row)) is not None and key not in eligible
    )
    try:
        selected: Final = await router.select(model, request, kind="pass_through", pass_through_excluded_ids=excluded)
    except (RouterRateLimitError, litellm.RateLimitError) as error:
        return error
    row: Final = as_str_mapping(selected)
    return eligible.get(_deployment_id(row)) if row else None


async def resolve_interaction_route(
    endpoint: str,
    url_project: str | None,
    url_location: str | None,
    body: InteractionBody | None,
    llm_router: Router | None,
    call_id: str,
    codec: InteractionIdCodec,
    team_id: str | None = None,
) -> InteractionRoute | InvalidInteractionId | RouterRateLimitError | litellm.RateLimitError:
    item: Final = get_vertex_interaction_id_from_url(endpoint)
    previous: Final = body.get("previous_interaction_id") if body is not None else None
    value: Final = item if item is not None else previous
    decoded: Final = codec.decode(value) if isinstance(value, str) else None
    if isinstance(decoded, InvalidInteractionId):
        return decoded
    if item is not None:
        if decoded is None:
            return InteractionRoute(endpoint, url_project, url_location, body)
        target: Final = endpoint.replace(f"interactions/{item}", f"interactions/{decoded.raw_id}", 1)
        return InteractionRoute(target, decoded.project, decoded.location, body, pinned=True)

    if body is None:
        return InteractionRoute(endpoint, url_project, url_location)
    explicit_origin: Final = bool(url_project and url_location)
    pinned: Final = decoded is not None or (explicit_origin and isinstance(previous, str) and bool(previous))
    forwarded: Final = {**body, "previous_interaction_id": decoded.raw_id} if decoded is not None else body
    route: Final = InteractionRoute(
        endpoint,
        decoded.project if decoded else url_project,
        decoded.location if decoded else url_location,
        forwarded,
        pinned=pinned,
    )
    model: Final = forwarded.get("model")
    if not isinstance(model, str) or not model or llm_router is None:
        return route
    deployment: Final = await _select_deployment(route, model, llm_router, call_id, team_id)
    if isinstance(deployment, (RouterRateLimitError, litellm.RateLimitError)):
        return deployment
    if deployment is None:
        return route
    credentials: Final = deployment.credentials
    if not route.accepts_credentials(credentials.vertex_project, credentials.vertex_location):
        return replace(route, upstream_model=deployment.model)
    return replace(
        route,
        upstream_model=deployment.model,
        project=credentials.vertex_project,
        location=credentials.vertex_location,
        credentials=credentials,
        deployment=deployment.metadata,
    )


def encode_interaction_response_id(
    response_body: InteractionBody,
    project: str | None,
    location: str | None,
    codec: InteractionIdCodec,
) -> InteractionBody:
    if not project or not location:
        return response_body
    references: Final = {
        key: codec.encode(project, location, raw_id)
        for key in ("id", "previous_interaction_id")
        if isinstance(raw_id := response_body.get(key), str) and raw_id
    }
    return {**response_body, **references} if references else response_body
