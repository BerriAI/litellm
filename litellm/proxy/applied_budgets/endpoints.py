"""The admin switch for ``use_applied_budgets``, and how far the migration job has come."""

from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict

from litellm.proxy._types import CommonProxyErrors, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.applied_budgets.limits import OverlappingKey, overlapping_keys
from litellm.proxy.applied_budgets.state import MigrationState, Mode, Phase, TransitionRefused, request_mode
from litellm.proxy.applied_budgets.store import StateDatabase, load_state, save_state, worker_counts
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

router: Final = APIRouter()


class AppliedBudgetsMigration(BaseModel):
    model_config = ConfigDict(frozen=True)

    use_applied_budgets: Mode
    phase: Phase
    live_workers: int
    workers_not_caught_up: int


class AppliedBudgetsMigrationRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    use_applied_budgets: Mode


class OverlappingKeys(BaseModel):
    model_config = ConfigDict(frozen=True)

    keys: tuple[OverlappingKey, ...]
    next_after: str | None


def _admin_database(user_api_key_dict: UserAPIKeyAuth) -> StateDatabase:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=400, detail={"error": CommonProxyErrors.db_not_connected_error.value})
    if user_api_key_dict.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(
            status_code=403,
            detail={"error": f"{CommonProxyErrors.not_allowed_access.value}, your role={user_api_key_dict.user_role}"},
        )
    return prisma_client.db  # pyright: ignore[reportReturnType]  # the Prisma client's raw calls are untyped


async def _migration(database: StateDatabase, state: MigrationState) -> AppliedBudgetsMigration:
    counts: Final = await worker_counts(database, state)
    return AppliedBudgetsMigration(
        use_applied_budgets=state.mode,
        phase=state.phase,
        live_workers=counts.live,
        workers_not_caught_up=counts.behind,
    )


@router.get("/budget/applied/migration", tags=["budget management"], dependencies=[Depends(user_api_key_auth)])
async def applied_budgets_migration(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AppliedBudgetsMigration:
    """Whether budgets are read from applied budgets, and what the migration job is doing. Proxy admins only."""
    database: Final = _admin_database(user_api_key_dict)
    return await _migration(database, await load_state(database))


@router.post("/budget/applied/migration", tags=["budget management"], dependencies=[Depends(user_api_key_auth)])
async def set_applied_budgets_migration(
    data: AppliedBudgetsMigrationRequest,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> AppliedBudgetsMigration:
    """Turns applied budgets on, rolls them back, or turns them off after a finished rollback. Proxy admins only.

    The switch is stored at once and a background job does the copying, which `phase` reports until it is `done`.
    """
    database: Final = _admin_database(user_api_key_dict)
    stored: Final = await load_state(database)
    requested: Final = request_mode(stored, data.use_applied_budgets)
    if isinstance(requested, TransitionRefused):
        raise HTTPException(status_code=400, detail={"error": requested.reason})
    if requested != stored and not await save_state(database, expected=stored, new=requested):
        raise HTTPException(
            status_code=409, detail={"error": "The migration state changed while this request ran. Try again."}
        )
    return await _migration(database, requested)


@router.get("/budget/applied/overlapping_keys", tags=["budget management"], dependencies=[Depends(user_api_key_auth)])
async def applied_budgets_overlapping_keys(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    after: Annotated[str, Query(description="The `next_after` of the previous page. Leave empty for the first.")] = "",
    limit: Annotated[int, Query(ge=1, le=1000, description="The most keys to return.")] = 100,
) -> OverlappingKeys:
    """Keys that hold a limit of their own and also name a shared budget. Proxy admins only.

    With applied budgets on, each of these keys is charged on a budget only it uses, which holds the key's own
    values and the shared budget's values for the fields the key leaves empty. `token` is the hashed key.
    `next_after` is null on the last page.
    """
    keys: Final = await overlapping_keys(_admin_database(user_api_key_dict), after, limit)
    return OverlappingKeys(keys=keys, next_after=keys[-1].token if len(keys) == limit else None)
