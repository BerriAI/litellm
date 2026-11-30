from collections.abc import Iterable, Mapping, Sequence
from typing import Final, Protocol

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_config_models
from litellm.router_api import RegistryReader

_ROWS_NAMED_PER_TABLE: Final = 100
_DEPLOYMENT_LIMITS: Final = ("rpm", "tpm", "itpm", "otpm", "max_budget")


class _HasModels(Protocol):
    models: Sequence[str]


class _ModelsTable(Protocol):
    async def find_many(self, *, where: Mapping[str, object], take: int) -> Sequence[_HasModels]: ...


class _Database(Protocol):
    @property
    def litellm_verificationtoken(self) -> _ModelsTable: ...

    @property
    def litellm_teamtable(self) -> _ModelsTable: ...


def _deployment_limits(deployment: Mapping[str, object]) -> tuple[str, ...]:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    return tuple(name for name in _DEPLOYMENT_LIMITS if params.get(name) is not None or deployment.get(name) is not None)


def _config_warnings(llm_router: RegistryReader, served_as: Mapping[str, Sequence[str]]) -> Iterable[str]:
    registry: Final = llm_router.registry()
    for name, targets in served_as.items():
        limits = tuple(
            dict.fromkeys(
                limit for deployment in registry.deployments(name) or () for limit in _deployment_limits(deployment)
            )
        )
        if limits:
            yield (
                f"model_list entry {name} sets {', '.join(limits)}, which no longer apply. Requests for {name} "
                f"are served and counted as {', '.join(targets)}."
            )


async def _table_warnings(
    table: _ModelsTable, label: str, id_field: str, served_as: Mapping[str, Sequence[str]]
) -> tuple[str, ...]:
    rows: Final = await table.find_many(where={"models": {"hasSome": list(served_as)}}, take=_ROWS_NAMED_PER_TABLE)
    return tuple(
        f"{label} {getattr(row, id_field, None)} lists {name} in its models, which no longer grants access. Requests "
        f"for {name} are authorized as {', '.join(served_as[name])}."
        for row in rows
        for name in row.models
        if name in served_as
    )


async def warn_of_settings_on_latest_aliases(llm_router: RegistryReader | None, db: _Database | None) -> None:
    """Name each config entry, key and team that still attaches access or a limit to a latest alias that is now
    served as its versioned model"""
    if llm_router is None:
        return
    served_as: Final = latest_alias_config_models(llm_router)
    if not served_as:
        return
    stored: Final = (
        ()
        if db is None
        else (
            *await _table_warnings(db.litellm_verificationtoken, "Key", "key_alias", served_as),
            *await _table_warnings(db.litellm_teamtable, "Team", "team_id", served_as),
        )
    )
    for warning in (*_config_warnings(llm_router, served_as), *stored):
        verbose_proxy_logger.warning("Latest alias: %s", warning)
