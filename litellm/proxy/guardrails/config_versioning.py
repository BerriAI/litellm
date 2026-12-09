from collections.abc import AsyncGenerator, Mapping
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Protocol

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter

from litellm.proxy.common_utils.config_sync_pubsub import publish_config_change_for_object_type
from litellm.proxy.config_versions import ConfigChange, ConfigVersionDetail, VersionDatabase, rollback_snapshot
from litellm.types.guardrails import Guardrail

if TYPE_CHECKING:
    from prisma.models import LiteLLM_GuardrailsTable

    from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
    from litellm.proxy.utils import PrismaClient
    from litellm.repositories.prisma_protocols import TableActions


class GuardrailDatabaseOwner(Protocol):
    @property
    def db(self) -> object: ...


_GUARDRAIL: Final = TypeAdapter(Guardrail)
_PARAMS: Final = TypeAdapter(dict[str, object])
_VISIBLE_PARAMS: Final = ("guardrail", "mode", "default_on")
ACTIVE_GUARDRAIL_STATUS: Final = "active"


def guardrail_version_response(saved: ConfigVersionDetail) -> ConfigVersionDetail:
    params: Final = _PARAMS.validate_python(saved.snapshot["litellm_params"])
    return saved.model_copy(
        update={
            "snapshot": {
                "guardrail_name": saved.snapshot["guardrail_name"],
                "litellm_params": {key: params[key] for key in _VISIBLE_PARAMS if key in params},
            }
        }
    )


def guardrail_rollback_payload(saved: ConfigVersionDetail) -> Guardrail:
    return _GUARDRAIL.validate_python(rollback_snapshot(saved))


def _snapshot(guardrail: Mapping[str, object]) -> Mapping[str, object]:
    params: Final = guardrail["litellm_params"]
    return {
        "guardrail_name": guardrail["guardrail_name"],
        "litellm_params": params.model_dump() if isinstance(params, BaseModel) else params,
        "guardrail_info": guardrail.get("guardrail_info"),
    }


@dataclass(frozen=True, slots=True)
class GuardrailConfigWrite:
    db: VersionDatabase
    change: ConfigChange
    table: "TableActions[LiteLLM_GuardrailsTable]"
    undo_runtime: ExitStack
    is_active: bool

    def preserve_runtime(self, handler: "InMemoryGuardrailHandler", guardrail_id: str) -> None:
        self.undo_runtime.callback(handler.runtime_restore(guardrail_id))

    async def record(
        self, guardrail_id: str, guardrail: Mapping[str, object], *, before: Mapping[str, object] | None = None
    ) -> None:
        if not self.is_active:
            return
        if before is not None:
            await self.change.record(self.db, guardrail_id, _snapshot(before), baseline=True)
        await self.change.record(self.db, guardrail_id, _snapshot(guardrail))


@asynccontextmanager
async def guardrail_config_write(
    prisma_client: "PrismaClient", change: ConfigChange, guardrail_id: str | None = None
) -> AsyncGenerator[GuardrailConfigWrite]:
    from litellm.proxy.guardrails.guardrail_registry import GUARDRAIL_RECONCILE_LOCK

    async with GUARDRAIL_RECONCILE_LOCK:
        with ExitStack() as undo_runtime:
            async with prisma_client.tx() as tx:
                rows: Final = (
                    await tx.query_raw(
                        'SELECT status FROM "LiteLLM_GuardrailsTable" WHERE guardrail_id = $1 FOR UPDATE', guardrail_id
                    )
                    if guardrail_id is not None
                    else ()
                )
                is_active: Final = (
                    _PARAMS.validate_python(rows[0]).get("status") == ACTIVE_GUARDRAIL_STATUS
                    if rows
                    else guardrail_id is None
                )
                if change.change_type == "rollback" and rows and not is_active:
                    raise HTTPException(status_code=409, detail="Only active guardrails can be rolled back")
                yield GuardrailConfigWrite(tx, change, tx.litellm_guardrailstable, undo_runtime, is_active)
            undo_runtime.pop_all()
    await publish_config_change_for_object_type("litellm_guardrailstable")
