"""Reads secrets from 1Password through a 1Password Connect server."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

_TIMEOUT_SECONDS: Final = 10.0


class _Vault(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str


class _Item(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    title: str


class _Field(BaseModel):
    model_config = ConfigDict(frozen=True)

    label: str = ""
    value: str | None = Field(default=None, repr=False)


class _FullItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    fields: tuple[_Field, ...] = ()


_VAULTS: Final = TypeAdapter(tuple[_Vault, ...])
_ITEMS: Final = TypeAdapter(tuple[_Item, ...])
_FULL_ITEM: Final = TypeAdapter(_FullItem)

NamedT = TypeVar("NamedT")


@dataclass(frozen=True, slots=True)
class OnePasswordConnect:
    url: str
    token: str = field(repr=False)
    client: Callable[[], httpx.AsyncClient]

    async def read_secret(self, name: str) -> str | None:
        """The field ``name`` points at, written ``vault/item/field``, or ``None`` when there isn't exactly one.

        Raises when 1Password can't be asked, so a caller can tell an outage from a missing secret.
        """
        parts: Final = name.split("/")
        if len(parts) != 3 or '"' in name:
            return None
        vault_name, item_name, field_name = parts
        vaults: Final = _VAULTS.validate_json(await self._get("/v1/vaults", {"filter": f'name eq "{vault_name}"'}))
        vault: Final = _only(tuple(vault for vault in vaults if vault.name == vault_name))
        if vault is None:
            return None
        items_path: Final = f"/v1/vaults/{vault.id}/items"
        items: Final = _ITEMS.validate_json(await self._get(items_path, {"filter": f'title eq "{item_name}"'}))
        item: Final = _only(tuple(item for item in items if item.title == item_name))
        if item is None:
            return None
        full: Final = _FULL_ITEM.validate_json(await self._get(f"{items_path}/{item.id}", {}))
        found: Final = _only(tuple(field for field in full.fields if field.label == field_name))
        return found.value if found is not None else None

    async def _get(self, path: str, query: Mapping[str, str]) -> bytes:
        answer: Final = await self.client().get(
            f"{self.url.rstrip('/')}{path}",
            params=query,
            headers={"Authorization": f"Bearer {self.token}"},
            timeout=_TIMEOUT_SECONDS,
            follow_redirects=False,
        )
        if answer.status_code != 200:
            raise ConnectionError(f"1Password Connect answered {answer.status_code}")
        return answer.content


def _only(found: tuple[NamedT, ...]) -> NamedT | None:
    """1Password allows two things with one name, and neither can be told to be the one an admin meant."""
    return found[0] if len(found) == 1 else None
