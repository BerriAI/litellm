from __future__ import annotations

import copy
import json
import uuid
from collections.abc import Awaitable, Callable, Mapping
from datetime import timedelta
from typing import TYPE_CHECKING, Final, NamedTuple, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel
from pydantic import TypeAdapter as _TA

import litellm.proxy.agent_endpoints.agent_revision as rev
from litellm._logging import verbose_proxy_logger as _log
from litellm.proxy.agent_endpoints.agent_registry import AgentRegistry, AgentWriteEffects, global_agent_registry
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler as _DBH
from litellm.proxy.utils import PrismaClient
from litellm.repositories.base_repository import is_unique_violation
from litellm.types.agents import AgentConfig, AgentResponse, PatchAgentRequest

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaTransaction as _Tx

PostCommitCallback: TypeAlias = Callable[[], Awaitable[None] | None]
StoreCommand: TypeAlias = "AdminCreate | AdminPut | AdminPatch | AdminDelete"
STORE_LOCK_TIMEOUT_MS: Final[int] = 3000
STORE_STATEMENT_TIMEOUT_MS: Final[int] = 10000
_OBJ: Final = _TA(dict[str, object])
_INC: Final[Mapping[str, object]] = {"object_permission": True, "identity": True}
_LH: Final = ("40p01", "55p03", "deadlock", "lock timeout")
_CAS: Final = 'UPDATE "LiteLLM_AgentsTable" SET version=version+1 WHERE agent_id=$1 AND version=$2 RETURNING version'
_VER: Final = 'SELECT version FROM "LiteLLM_AgentsTable" WHERE agent_id=$1'
_V0: Final = "SELECT config FROM \"LiteLLM_AgentRevision\" WHERE resource_type='agent' AND resource_id=$1 AND version=0"
_TOK: Final = 'SELECT token FROM "LiteLLM_VerificationToken" WHERE agent_id=$1 ORDER BY token COLLATE "C" FOR UPDATE'
_INS: Final = "INSERT INTO \"LiteLLM_AgentRevision\" (id,resource_type,resource_id,kind,made_from,version,status,created_by,created_at,decided_by,decided_at,config) VALUES ($1,'agent',$2,$3,$4,$5,'deployed',$6,NOW(),$6,NOW(),$7) RETURNING id"
_USED: Final = 'SELECT 1 FROM "LiteLLM_AgentRevision" WHERE resource_type=\'agent\' AND resource_id=$1 AND version IS NOT NULL UNION ALL SELECT 1 FROM "LiteLLM_RetiredAgent" WHERE original_agent_id=$1 LIMIT 1'


class AdminCreate(NamedTuple):
    agent: AgentConfig
    created_by: str
    agent_id: str | None = None
    expected_snapshot: rev.ManagedAgentSnapshot | None = None


class AdminPut(NamedTuple):
    agent_id: str
    agent: AgentConfig
    updated_by: str
    expected_version: int | None = None
    expected_snapshot: rev.ManagedAgentSnapshot | None = None


class AdminPatch(NamedTuple):
    agent_id: str
    raw_request: PatchAgentRequest
    updated_by: str
    expected_version: int | None = None
    prepare_patch: Callable[[AgentResponse, PatchAgentRequest], PatchAgentRequest] | None = None
    expected_snapshot: rev.ManagedAgentSnapshot | None = None


class AdminDelete(NamedTuple):
    agent_id: str
    deleted_by: str
    expected_version: int | None = None


class PostCommitEffects(NamedTuple):
    write_effects: AgentWriteEffects
    team_cache_keys: tuple[str, ...] = ()
    on_commit: tuple[PostCommitCallback, ...] = ()


class Committed(NamedTuple):
    agent_id: str
    version: int
    revision_id: str
    effects: PostCommitEffects
    agent: AgentResponse | None = None
    deleted: Mapping[str, object] | None = None


def project_agent_snapshot(row: object) -> rev.ManagedAgentSnapshot:
    def jm(v: object) -> Mapping[str, object] | None:
        x: Final[object] = json.loads(v) if isinstance(v, str) else v.model_dump() if isinstance(v, BaseModel) else v
        return None if v is None else _OBJ.validate_python(x)

    d: Final = _OBJ.validate_python(row.model_dump() if isinstance(row, BaseModel) else row)
    m: Final[Mapping[str, object]] = {
        **{k: d.get(k) for k in ("agent_name", "tpm_limit", "rpm_limit", "session_tpm_limit", "session_rpm_limit")},
        **{k: jm(d.get(k)) for k in ("agent_card_params", "litellm_params", "static_headers", "kill_switch")},
        "extra_headers": None if (e := d.get("extra_headers")) is None else tuple(_TA(list[str]).validate_python(e)),
        "enabled": True if d.get("enabled") is None else d.get("enabled"),
        "execution_mode": d.get("execution_mode") or "autonomous",
    }
    return rev.ManagedAgentSnapshot.from_mapping(m)


async def run_post_commit(effects: PostCommitEffects) -> tuple[str, ...]:
    async def _run(step: PostCommitCallback) -> str | None:
        try:
            if isinstance(res := step(), Awaitable):
                await res
        except Exception as exc:  # noqa: BLE001  # isolate post-commit effect failures
            _log.warning("versioned_agent_store post-commit failed: %s", type(exc).__name__)
            return type(exc).__name__
        return None

    s0: Final = (lambda: effects.write_effects.run_after_commit(team_cache_keys=effects.team_cache_keys),)
    return tuple([e for s in (*s0, *effects.on_commit) if (e := await _run(s)) is not None])


class _StoreTx(NamedTuple):
    cmd: StoreCommand
    reg: AgentRegistry
    key: str | None
    on_commit: tuple[PostCommitCallback, ...]
    hook: Callable[[str, int], Awaitable[None]] | None

    class _Abort(Exception):
        def __init__(self, refusal: rev.Refused) -> None:
            self.refusal: Final = refusal

    def actor(self) -> str:
        if isinstance(self.cmd, AdminCreate):
            return self.cmd.created_by
        return self.cmd.deleted_by if isinstance(self.cmd, AdminDelete) else self.cmd.updated_by

    @staticmethod
    def _ver(row: Mapping[str, object] | None, aid: str, cv: int | None = None) -> int:
        if row is None:
            c: Final = "stale_version" if cv is not None else "not_found"
            raise _StoreTx._Abort(rev.Refused(409 if cv is not None else 404, c, aid, current_version=cv))
        if isinstance(v := row.get("version"), int) and not isinstance(v, bool):
            return v
        raise ValueError("Expected integer version.")

    @staticmethod
    def _err(exc: Exception) -> rev.Refused:
        if isinstance(exc, (rev.HistoryKeyUnavailable, rev.UnreadableRevision)):
            k: Final = isinstance(exc, rev.HistoryKeyUnavailable)
            return rev.Refused(500 if k else 409, "history_key_unavailable" if k else "unreadable_version", str(exc))
        if isinstance(exc, HTTPException):
            s: Final = exc.status_code
            fb: Final = "invalid_request" if s < 500 else "store_unavailable"
            return rev.Refused(s, {409: "name_conflict", 404: "not_found"}.get(s, fb), str(exc.detail))
        h: Final = f"{getattr(exc, 'sqlstate', '')} {getattr(exc, 'pgcode', '')} {exc}".lower()
        if _DBH.is_deadlock_error(exc) or _DBH.is_lock_timeout_error(exc) or any(p in h for p in _LH):
            return rev.Refused(409, "retry_transaction", "Database lock contention.")
        if is_unique_violation(exc):
            return rev.Refused(409, "name_conflict", "Agent unique constraint conflict.")
        _log.warning("versioned_agent_store tx failed: %s", type(exc).__name__)
        return rev.Refused(503, "store_unavailable", "Versioned agent store unavailable.")

    async def _ins(self, tx: _Tx, aid: str, k: str, mf: int | None, v: int, cfg: str | None, att: int) -> str:
        if self.hook and k != "baseline":
            await self.hook("before_revision_insert", att)
        row: Final = next(iter(await tx.query_raw(_INS, str(uuid.uuid4()), aid, k, mf, v, self.actor(), cfg)), None)
        if not row or not isinstance(rid := row.get("id"), str):
            raise self._Abort(rev.Refused(503, "store_unavailable", "Revision write failed."))
        return rid

    async def _v0(self, tx: _Tx, aid: str, pre: BaseModel, att: int) -> None:
        snap, cb = project_agent_snapshot(pre), rev.canonical_json_bytes
        if (v0 := next(iter(await tx.query_raw(_V0, aid)), None)) is None:
            await self._ins(tx, aid, "baseline", None, 0, rev.encrypt_snapshot(snap, signing_key=self.key), att)
        elif not isinstance(cfg := v0.get("config"), str) or not cfg.strip():
            raise self._Abort(rev.Refused(409, "unreadable_version", "Existing v0 baseline unreadable."))
        elif cb(rev.decrypt_snapshot(cfg, signing_key=self.key)) != cb(snap):
            raise self._Abort(rev.Refused(409, "review_required", "Existing v0 baseline differs from live agent."))

    async def _fin(self, tx: _Tx, aid: str, k: str, mf: int | None, v: int, fx: AgentWriteEffects, n: int) -> Committed:
        if (row := await tx.litellm_agentstable.find_unique(where={"agent_id": aid}, include=_INC)) is None:
            raise self._Abort(rev.Refused(503, "store_unavailable", "Persisted agent readback failed."))
        snap: Final = project_agent_snapshot(row)
        exp: Final = None if isinstance(self.cmd, AdminDelete) else self.cmd.expected_snapshot
        if exp is not None and rev.canonical_json_bytes(snap) != rev.canonical_json_bytes(exp):
            raise self._Abort(rev.Refused(409, "review_required", "Persisted projection differs from snapshot."))
        rid: Final = await self._ins(tx, aid, k, mf, v, rev.encrypt_snapshot(snap, signing_key=self.key), n)
        out: Final = AgentResponse.model_validate(row.model_dump())
        return Committed(aid, v, rid, PostCommitEffects(fx, (), self.on_commit), out)

    async def _a(self, tx: _Tx, c: AdminCreate, att: int) -> Committed:
        if c.agent_id is not None and await tx.query_raw(_USED, c.agent_id):
            raise self._Abort(rev.Refused(409, "name_conflict", "Agent ID already used or retired."))
        w, fx = await self.reg.add_agent_in_transaction(copy.deepcopy(c.agent), tx, self.actor(), c.agent_id)
        self._ver(next(iter(await tx.query_raw(_CAS, w.agent_id, 0)), None), w.agent_id, 0)
        return await self._fin(tx, w.agent_id, "admin_create", None, 1, fx, att)

    async def _u(self, tx: _Tx, cmd: AdminPut | AdminPatch | AdminDelete, att: int) -> Committed:
        aid: Final = cmd.agent_id
        if isinstance(cmd, AdminDelete):
            await tx.query_raw(_TOK, aid)
        auto: Final = isinstance(cmd, AdminPatch) and cmd.expected_version is None
        uv: Final = self._ver(next(iter(await tx.query_raw(_VER, aid)), None), aid) if auto else None
        if isinstance(cmd, AdminPatch) and self.hook:
            await self.hook("before_lock", att)
        lv: Final = self._ver(next(iter(await tx.query_raw(f"{_VER} FOR UPDATE", aid)), None), aid)
        tgt: Final = uv if uv is not None else (lv if cmd.expected_version is None else cmd.expected_version)
        if (pre := await tx.litellm_agentstable.find_unique(where={"agent_id": aid}, include=_INC)) is None:
            raise self._Abort(rev.Refused(404, "not_found", f"Agent {aid} not found."))
        ver: Final = self._ver(next(iter(await tx.query_raw(_CAS, aid, tgt)), None), aid, lv)
        if lv == 0:
            await self._v0(tx, aid, pre, att)
        if isinstance(cmd, AdminDelete):
            deleted, dfx = await self.reg.delete_agent_in_transaction(aid, tx)
            drid: Final = await self._ins(tx, aid, "delete", lv, ver, None, att)
            return Committed(aid, ver, drid, PostCommitEffects(dfx, (), self.on_commit), deleted=deleted)
        if isinstance(cmd, AdminPut):
            _, pfx = await self.reg.update_agent_in_transaction(aid, copy.deepcopy(cmd.agent), tx, self.actor())
            return await self._fin(tx, aid, "admin_edit", lv, ver, pfx, att)
        p, raw = AgentResponse.model_validate(pre.model_dump()), copy.deepcopy(cmd.raw_request)
        req: Final = cmd.prepare_patch(p, raw) if cmd.prepare_patch else raw
        _, mfx = await self.reg.patch_agent_in_transaction(aid, req, tx, self.actor())
        return await self._fin(tx, aid, "admin_edit", lv, ver, mfx, att)

    async def run(self, prisma_client: PrismaClient, n: int) -> Committed | rev.Refused:
        try:
            async with prisma_client.db.tx(timeout=timedelta(seconds=15)) as tx:
                await tx.execute_raw(f"SET LOCAL lock_timeout = '{STORE_LOCK_TIMEOUT_MS}ms'")
                await tx.execute_raw(f"SET LOCAL statement_timeout = '{STORE_STATEMENT_TIMEOUT_MS}ms'")
                out: Final = await (self._a(tx, c, n) if isinstance(c := self.cmd, AdminCreate) else self._u(tx, c, n))
        except self._Abort as exc:
            return exc.refusal
        except Exception as exc:  # noqa: BLE001  # map any DB/driver error to typed Refused
            return self._err(exc)
        await run_post_commit(out.effects)
        return out


async def commit(
    cmd: StoreCommand,
    *,
    prisma_client: PrismaClient,
    registry: AgentRegistry = global_agent_registry,
    signing_key: str | None = None,
    on_commit: tuple[PostCommitCallback, ...] = (),
    tx_hook: Callable[[str, int], Awaitable[None]] | None = None,
) -> Committed | rev.Refused:
    runner: Final = _StoreTx(cmd, registry, signing_key, on_commit, tx_hook)
    if not runner.actor().strip() or (cmd.agent_id is not None and not cmd.agent_id.strip()):
        return rev.Refused(400, "invalid_request", "Actor and agent ID required.")
    if not isinstance(cmd, AdminCreate) and (e := cmd.expected_version) is not None and any((type(e) is bool, e < 0)):
        return rev.Refused(400, "invalid_request", "expected_version must be >= 0.", field="expected_version")
    res: Final = await runner.run(prisma_client, 0)
    if isinstance(cmd, AdminPatch) and cmd.expected_version is None and isinstance(res, rev.Refused):
        return await runner.run(prisma_client, 1) if res.code == "stale_version" else res
    return res
