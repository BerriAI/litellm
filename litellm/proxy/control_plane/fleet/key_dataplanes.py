from collections.abc import Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.proxy.control_plane.common.fanout import Failure, parse_reply
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, DataplaneReply
from litellm.proxy.control_plane.dataplanes.registry import Dataplane
from litellm.proxy.control_plane.fleet.access import SERVICE_CALLER, regional_failure
from litellm.proxy.control_plane.fleet.kind import Inventoried
from litellm.types.proxy.control_plane.fleet_keys import FleetKeyLimits, RegionalFleetKey, RegionalFleetKeyPage

_KEY: Final = TypeAdapter(RegionalFleetKey)
_PAGE: Final = TypeAdapter(RegionalFleetKeyPage)


async def read_key(
    client: DataplaneClient, dataplane: Dataplane, selector: tuple[str, str]
) -> RegionalFleetKey | Failure:
    result: Final = await client.get(dataplane, "/key/fleet/info", SERVICE_CALLER, (selector,))
    if isinstance(result, DataplaneReply):
        if result.status == 404:
            return Failure("No matching regional key.")
        if result.status == 409:
            return Failure("The alias is ambiguous or the regional key has no stable ID.")
        if result.status == 200:
            return parse_reply(result, _KEY)
    return regional_failure(result)


async def list_keys(client: DataplaneClient, dataplane: Dataplane) -> tuple[Inventoried, ...] | Failure:
    found: Final[list[Inventoried]] = []  # mutable-ok: collect keys across pages
    after: str | None = None  # rebind-ok: pagination cursor advances per page
    while True:
        result = await client.get(
            dataplane, "/key/fleet/list", SERVICE_CALLER, (() if after is None else (("after", after),))
        )
        if not isinstance(result, DataplaneReply) or result.status != 200:
            return regional_failure(result)
        page = parse_reply(result, _PAGE)
        if isinstance(page, Failure):
            return page
        found.extend(Inventoried(key.key_id, key.key_alias) for key in page.keys)
        if page.next_after is None:
            return tuple(found)
        after = page.next_after


def differences(desired: FleetKeyLimits, actual: RegionalFleetKey) -> Mapping[str, object]:
    current: Final = actual.model_dump(mode="json")
    return {
        key: value
        for key, value in desired.model_dump(mode="json", exclude_unset=True).items()
        if current[key] != value
    }


async def write_key(
    client: DataplaneClient, dataplane: Dataplane, key_id: str, changes: Mapping[str, object]
) -> Failure | None:
    result: Final = await client.post(dataplane, "/key/update", SERVICE_CALLER, {**changes, "fleet_key_id": key_id})
    return None if isinstance(result, DataplaneReply) and result.status == 204 else regional_failure(result)


async def delete_key(client: DataplaneClient, dataplane: Dataplane, key_id: str) -> Failure | None:
    result: Final = await client.post(dataplane, "/key/fleet/delete", SERVICE_CALLER, {"key_id": key_id})
    return None if isinstance(result, DataplaneReply) and result.status == 204 else regional_failure(result)
