import asyncio
from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import Final, Literal

from pydantic import BaseModel

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_config_models
from litellm.repositories import rows as database_rows
from litellm.router_api import RegistryReader

_ROWS_NAMED_PER_TABLE: Final = 100
_DEPLOYMENT_LIMITS: Final = ("rpm", "tpm", "itpm", "otpm", "max_budget")


class _AliasRow(BaseModel, frozen=True):
    models: tuple[str, ...]
    key_alias: str | None = None
    key_name: str | None = None
    team_alias: str | None = None
    team_id: str | None = None


def _deployment_limits(deployment: Mapping[str, object]) -> tuple[str, ...]:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    return tuple(
        name for name in _DEPLOYMENT_LIMITS if params.get(name) is not None or deployment.get(name) is not None
    )


def _limits_set_on(name: str, llm_router: RegistryReader) -> tuple[str, ...]:
    deployments: Final = llm_router.registry().deployments(name) or ()
    return tuple(dict.fromkeys(chain.from_iterable(map(_deployment_limits, deployments))))


def _config_warnings(llm_router: RegistryReader, served_as: Mapping[str, Sequence[str]]) -> Iterable[str]:
    return (
        f"model_list entry {name} sets {', '.join(limits)}, which no longer apply. Requests for {name} "
        f"are served and counted as {', '.join(targets)}."
        for name, targets in served_as.items()
        if (limits := _limits_set_on(name, llm_router))
    )


def _row_name(row: _AliasRow, id_fields: Sequence[str]) -> str:
    return next((str(value) for field in id_fields if (value := attribute_or_none(row, field))), "unnamed")


def _row_warnings(
    row: _AliasRow, label: str, id_fields: Sequence[str], served_as: Mapping[str, Sequence[str]]
) -> Iterable[str]:
    return (
        f"{label} {_row_name(row, id_fields)} lists {name} in its models, which no longer grants access. Requests "
        f"for {name} are authorized as {', '.join(served_as[name])}."
        for name in row.models
        if name in served_as
    )


async def _table_warnings(
    db: object, label: Literal["Key", "Team"], id_fields: Sequence[str], served_as: Mapping[str, Sequence[str]]
) -> tuple[str, ...]:
    matches: Final = (
        await database_rows.KeyLookupRowsRepository(db).model_alias_warnings(tuple(served_as), _ROWS_NAMED_PER_TABLE)
        if label == "Key"
        else await database_rows.TeamRowsRepository(db).model_alias_warnings(tuple(served_as), _ROWS_NAMED_PER_TABLE)
    )
    rows: Final = (_AliasRow.model_validate(match) for match in matches)
    return tuple(chain.from_iterable(_row_warnings(row, label, id_fields, served_as) for row in rows))


async def _stored_warnings(db: object, served_as: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    read: Final = await asyncio.gather(
        _table_warnings(db, "Key", ("key_alias", "key_name"), served_as),
        _table_warnings(db, "Team", ("team_alias", "team_id"), served_as),
        return_exceptions=True,
    )
    return tuple(
        chain.from_iterable(
            (f"could not check keys and teams for settings on a latest alias: {result}",)
            if isinstance(result, BaseException)
            else result
            for result in read
        )
    )


async def warn_of_settings_on_latest_aliases(llm_router: RegistryReader | None, db: object | None) -> None:
    """Name each config entry, key and team that still attaches access or a limit to a latest alias that is now
    served as its versioned model"""
    if llm_router is None:
        return
    served_as: Final = latest_alias_config_models(llm_router)
    if not served_as:
        return
    stored: Final = () if db is None else await _stored_warnings(db, served_as)
    for warning in (*_config_warnings(llm_router, served_as), *stored):
        verbose_proxy_logger.warning("Latest alias: %s", warning)
