from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.llms.vertex_ai.common_utils import get_vertex_interaction_id_from_url
from litellm.llms.vertex_ai.interactions_passthrough.id_codec import InteractionIdCodec, InvalidInteractionId

if TYPE_CHECKING:
    from litellm.router import Router

InteractionBody: TypeAlias = Mapping[str, object]


@dataclass(frozen=True, slots=True)
class InteractionRoute:
    endpoint: str
    project: str | None
    location: str | None
    body: InteractionBody | None = None
    pinned: bool = False

    def accepts_credentials(self, project: str | None, location: str | None) -> bool:
        return not self.pinned or (project in (None, self.project) and location in (None, self.location))


async def _deployment_project_location(model: str, router: Router, call_id: str) -> tuple[str | None, str | None]:
    try:
        deployment: Final = await router.select(model, {"litellm_call_id": call_id}, kind="pass_through")
    except Exception as error:  # noqa: BLE001  # a model outside the router can still use the URL credentials
        verbose_proxy_logger.debug(
            "Vertex interactions deployment lookup failed for %s: %s", model, type(error).__name__
        )
        return None, None
    if not isinstance(deployment, Mapping):
        return None, None
    params: Final = as_str_mapping(deployment.get("litellm_params"))
    if not params:
        return None, None
    name: Final = params.get("litellm_credential_name")
    named: Final = CredentialAccessor.get_credential_values(name) if isinstance(name, str) else {}
    project: Final = named.get("vertex_project") or params.get("vertex_project")
    location: Final = named.get("vertex_location") or params.get("vertex_location")
    return (str(project) if project else None, str(location) if location else None)


async def resolve_interaction_route(
    endpoint: str,
    url_project: str | None,
    url_location: str | None,
    body: InteractionBody | None,
    llm_router: Router | None,
    call_id: str,
    codec: InteractionIdCodec,
) -> InteractionRoute | InvalidInteractionId:
    item: Final = get_vertex_interaction_id_from_url(endpoint)
    previous: Final = body.get("previous_interaction_id") if body is not None else None
    value: Final = item if item is not None else previous
    decoded: Final = codec.decode(value) if isinstance(value, str) else None
    if isinstance(decoded, InvalidInteractionId):
        return decoded
    if decoded is not None:
        target: Final = (
            endpoint.replace(f"interactions/{item}", f"interactions/{decoded.raw_id}", 1) if item else endpoint
        )
        forwarded: Final = (
            {**body, "previous_interaction_id": decoded.raw_id} if item is None and body is not None else body
        )
        return InteractionRoute(target, decoded.project, decoded.location, forwarded, pinned=True)

    model: Final = body.get("model") if body is not None and item is None else None
    if isinstance(model, str) and model and llm_router is not None:
        project, location = await _deployment_project_location(model, llm_router, call_id)
        return InteractionRoute(endpoint, project or url_project, location or url_location, body)
    return InteractionRoute(endpoint, url_project, url_location, body)


def encode_interaction_response_id(
    response_body: InteractionBody,
    project: str | None,
    location: str | None,
    codec: InteractionIdCodec,
) -> InteractionBody:
    if not project or not location:
        return response_body
    raw_id: Final = response_body.get("id")
    if not isinstance(raw_id, str) or not raw_id:
        return response_body
    return {**response_body, "id": codec.encode(project, location, raw_id)}
