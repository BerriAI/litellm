from typing import Final
from urllib.parse import quote

from pydantic import TypeAdapter

from litellm.constants import FLEET_MODEL_OWNERSHIP_FIELD
from litellm.proxy.control_plane.common.fanout import Failure, parse_reply
from litellm.proxy.control_plane.dataplanes.client import (
    DataplaneClient,
    DataplaneReply,
)
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import SERVICE_CALLER, regional_failure
from litellm.proxy.control_plane.fleet.kind import Inventoried
from litellm.proxy.control_plane.store.fleet_models import ModelTarget
from litellm.types.llms.base_model import LiteLLMFrozenBaseModel
from litellm.types.proxy.control_plane.fleet_models import FleetModelConfig, ModelComparison, model_public_name

_COMPARISON: Final = TypeAdapter(ModelComparison)


class _Info(LiteLLMFrozenBaseModel, frozen=True):
    id: str | None = None
    team_id: str | None = None
    team_public_model_name: str | None = None


class _Entry(LiteLLMFrozenBaseModel, frozen=True):
    model_name: str
    model_info: _Info

    @property
    def public_name(self) -> str:
        return model_public_name(self.model_name, self.model_info.team_id, self.model_info.team_public_model_name)


class _Page(LiteLLMFrozenBaseModel, frozen=True):
    data: tuple[_Entry, ...]


_PAGE: Final = TypeAdapter(_Page)


async def list_models(client: DataplaneClient, dataplane: Dataplane) -> tuple[_Entry, ...] | Failure:
    result: Final = await client.get(dataplane, "/model/info", SERVICE_CALLER)
    if not isinstance(result, DataplaneReply) or not 200 <= result.status < 300:
        return regional_failure(result)
    page: Final = parse_reply(result, _PAGE)
    return page if isinstance(page, Failure) else page.data


async def inventory_models(client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure:
    entries: Final = await list_models(client, dataplane)
    if isinstance(entries, Failure):
        return entries
    return tuple(
        Inventoried(entry.model_info.id, entry.public_name) for entry in entries if entry.model_info.id is not None
    )


async def lookup_model(client: DataplaneClient, dataplane: Dataplane, name: str) -> ModelTarget | Failure:
    entries: Final = await list_models(client, dataplane)
    if isinstance(entries, Failure):
        return entries
    matches: Final = tuple(entry for entry in entries if entry.public_name == name)
    if len(matches) != 1 or matches[0].model_info.id is None:
        return Failure("Exactly one deployment must match the exact model name.")
    model_id: Final = matches[0].model_info.id
    comparison: Final = await compare(client, dataplane, model_id, None)
    if isinstance(comparison, Failure):
        return comparison
    if not comparison.exists:
        return Failure("Only database-backed deployments can be adopted.")
    return ModelTarget(dataplane_id=dataplane.id, dataplane_url=dataplane.url, model_id=model_id, adopted=True)


async def compare(
    client: DataplaneClient,
    dataplane: Dataplane,
    model_id: str,
    desired: FleetModelConfig | None,
    *,
    ownership_marker: str | None = None,
) -> ModelComparison | Failure:
    result: Final = await client.post(
        dataplane,
        f"/model/{quote(model_id, safe='')}/fleet/compare",
        SERVICE_CALLER,
        {
            "desired": desired.model_dump(mode="json", exclude_unset=True) if desired is not None else None,
            **({"ownership_marker": ownership_marker} if ownership_marker is not None else {}),
        },
    )
    if not isinstance(result, DataplaneReply) or not 200 <= result.status < 300:
        return regional_failure(result)
    return parse_reply(result, _COMPARISON)


async def apply_model(
    client: DataplaneClient,
    dataplane: Dataplane,
    target: ModelTarget,
    desired: FleetModelConfig,
    actual: ModelComparison,
) -> Failure | None:
    params: Final = desired.managed_params()
    if not actual.exists:
        if target.adopted:
            return Failure("The adopted deployment no longer exists.")
        created: Final = await client.post(
            dataplane,
            "/model/new",
            SERVICE_CALLER,
            {
                "model_name": desired.model_name,
                "litellm_params": {key: value for key, value in params.items() if value is not None},
                "model_info": {
                    "id": target.model_id,
                    **(
                        {FLEET_MODEL_OWNERSHIP_FIELD: target.ownership_marker}
                        if target.ownership_marker is not None
                        else {}
                    ),
                },
            },
        )
        return (
            None if isinstance(created, DataplaneReply) and 200 <= created.status < 300 else regional_failure(created)
        )
    rename_info: Final = actual.team_model_info
    if actual.name_differs and actual.team_id is not None and rename_info is None:
        return Failure("Dataplane did not return team model information required for rename.")
    changes: Final = {key: params[key] for key in actual.differing_params if key in params}
    updated: Final = await client.request(
        "PATCH",
        dataplane,
        f"/model/{quote(target.model_id, safe='')}/update",
        SERVICE_CALLER,
        json={
            **({"model_name": desired.model_name} if actual.name_differs else {}),
            **(
                {"model_info": {"team_id": actual.team_id, **rename_info.model_dump()}}
                if actual.name_differs and rename_info is not None
                else {}
            ),
            **(
                {"litellm_params": {key: value for key, value in changes.items() if value is not None}}
                if any(value is not None for value in changes.values())
                else {}
            ),
            "litellm_params_to_remove": tuple(key for key, value in changes.items() if value is None),
        },
    )
    return None if isinstance(updated, DataplaneReply) and 200 <= updated.status < 300 else regional_failure(updated)


async def delete_model(
    client: DataplaneClient, dataplane: Dataplane, model_id: str, ownership_marker: str | None
) -> Failure | None:
    comparison: Final = await compare(client, dataplane, model_id, None, ownership_marker=ownership_marker)
    if isinstance(comparison, Failure):
        return comparison
    if not comparison.exists:
        return None
    if ownership_marker is not None and not comparison.ownership_matches:
        return Failure("The generated deployment ID is in use by another deployment.")
    deleted: Final = await client.post(dataplane, "/model/delete", SERVICE_CALLER, {"id": model_id})
    return None if isinstance(deleted, DataplaneReply) and 200 <= deleted.status < 300 else regional_failure(deleted)
