"""/v1/memory content operations shared by REST and the native MCP tools."""

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

import litellm
from litellm._uuid import uuid
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import Embedder, router_embedder
from litellm.proxy.db.db_span import db_span
from litellm.proxy.memory.search import embed, pg_vector, s3, space_tag
from litellm.types.memory_management import LiteLLM_MemoryRow, MemoryDeleteResponse

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.router import Router

Scope: TypeAlias = Literal["personal", "team", "org", "agent"]


class EditMemory(BaseModel, frozen=True, extra="forbid"):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class SaveMemory(EditMemory, frozen=True):
    scope: Scope | None = None
    scope_id: str | None = Field(None, min_length=1, max_length=256)


class SearchMemory(BaseModel, frozen=True, extra="forbid"):
    query: str = Field("", max_length=300)
    scope: Scope | None = None
    scope_id: str | None = Field(None, min_length=1, max_length=256)
    page: int = Field(1, ge=1)
    page_size: int = Field(20, ge=1, le=500)


class MemorySpace(BaseModel, frozen=True):
    scope: Scope
    scope_id: str
    name: str


class MemoryFact(LiteLLM_MemoryRow):
    model_config = ConfigDict(frozen=True)
    scope: Scope
    scope_id: str
    can_edit: bool


class MemorySearchResponse(BaseModel, frozen=True):
    memories: tuple[MemoryFact, ...]
    total: int
    spaces: tuple[MemorySpace, ...]


_SPACE_LIST: Final = TypeAdapter(tuple[MemorySpace, ...])

# Check membership in the statement that reads or modifies the row, even for cached keys and JWTs.
_SPACES: Final = """
WITH caller AS (
    SELECT $1::text AS user_id, $2::text AS agent_id, $3::text AS team_id
    WHERE $2::text IS NULL OR $5::boolean OR EXISTS (
        SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=$2 AND enabled
    )
), teams AS (
    SELECT t.team_id, t.team_alias, t.organization_id,
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id,'role','admin')) AS admin
    FROM caller c JOIN "LiteLLM_UserTable" u USING(user_id)
    JOIN "LiteLLM_TeamTable" t ON t.team_id=ANY(u.teams)
    WHERE (c.agent_id IS NULL OR t.team_id=c.team_id) AND NOT t.blocked
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id))
), spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM caller JOIN "LiteLLM_UserTable" USING(user_id)
    WHERE agent_id IS NULL
    UNION ALL
    SELECT 'agent', agent_id, 'Agent', true FROM caller
    WHERE agent_id IS NOT NULL AND (team_id IS NULL OR EXISTS (SELECT 1 FROM teams))
    UNION ALL
    SELECT 'agent', g.key, coalesce(g.value, a.agent_name), true
    FROM caller c CROSS JOIN jsonb_each_text($4::text::jsonb) g
    LEFT JOIN "LiteLLM_AgentsTable" a ON a.agent_id=g.key AND a.enabled AND NOT a.identity_managed
    WHERE c.agent_id IS NULL AND (g.value IS NOT NULL OR a.agent_id IS NOT NULL)
      AND (c.team_id IS NULL OR EXISTS (SELECT 1 FROM teams WHERE team_id=c.team_id))
    UNION ALL
    SELECT 'team', team_id, coalesce(team_alias,team_id), admin FROM teams
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, coalesce(m.user_role='org_admin',false)
    FROM caller c JOIN "LiteLLM_OrganizationMembership" m USING(user_id)
    JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
    WHERE c.agent_id IS NULL OR m.organization_id IN (SELECT organization_id FROM teams)
)
"""
_VISIBLE: Final = (
    _SPACES
    + """
, visible AS NOT MATERIALIZED (
    SELECT m.*, s.admin OR coalesce(m.created_by=$1,false) AS can_edit
    FROM "LiteLLM_MemoryTable" m JOIN spaces s USING(scope,scope_id) WHERE m.scope IS NOT NULL
)
"""
)
_FIELDS: Final = "memory_id, key, value, scope, scope_id, updated_at, can_edit"


_SEARCH: Final = (
    _VISIBLE
    + """
, candidates AS NOT MATERIALIZED (
    SELECT * FROM visible WHERE ($6::text IS NULL OR scope=$6) AND ($7::text IS NULL OR scope_id=$7)
), query AS MATERIALIZED (
    SELECT $9::text::float8[] AS vector
), words AS (
    SELECT memory_id, ts_rank_cd(to_tsvector('english',value),q) AS score
    FROM candidates, plainto_tsquery('english',$8) q
    WHERE $8<>'' AND to_tsvector('english',value) @@ q
    ORDER BY score DESC, memory_id LIMIT 20
), nearest AS (
    SELECT memory_id, (SELECT sum(x*y) FROM unnest(embedding,query.vector) AS pair(x,y)) AS score
    FROM candidates, query WHERE embedding_model=$10 AND cardinality(embedding)=cardinality(query.vector)
    UNION ALL
    SELECT c.memory_id, -hit.value::float8 FROM jsonb_each_text($11::text::jsonb) hit JOIN candidates c ON c.vector_key=hit.key
    ORDER BY score DESC, memory_id LIMIT 20
), ranks AS (
    SELECT memory_id, rank() OVER (ORDER BY score DESC) AS position FROM words
    UNION ALL SELECT memory_id, rank() OVER (ORDER BY score DESC) FROM nearest
    UNION ALL SELECT memory_id, 1 FROM candidates WHERE $8=''
), scores AS (
    SELECT memory_id, sum(1.0/(60+position)) AS score FROM ranks GROUP BY memory_id
), page AS (
    SELECT """
    + _FIELDS
    + """, score FROM candidates JOIN scores USING(memory_id)
    ORDER BY score DESC, updated_at DESC, memory_id LIMIT $12 OFFSET $13
)
SELECT page.*, totals.total, totals.spaces FROM (
    SELECT count(*) AS total,
           (SELECT jsonb_agg(jsonb_build_object('scope', scope, 'scope_id', scope_id, 'name', name)
                             ORDER BY scope,name) FROM spaces) AS spaces
    FROM scores
) totals
LEFT JOIN page ON true ORDER BY score DESC, updated_at DESC, memory_id
"""
)


_INSERT: Final = (
    _SPACES
    + """
INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding, vector_key)
SELECT $6, 'fact/' || $6, $7, scope, scope_id, coalesce($1,$2), coalesce($1,$2), NOW() AT TIME ZONE 'UTC', $10, $11::text::float8[], $12
FROM spaces WHERE scope=$8 AND scope_id=$9
  AND CASE scope
    WHEN 'personal' THEN EXISTS (SELECT 1 FROM "LiteLLM_UserTable" WHERE user_id=$9 FOR KEY SHARE)
    WHEN 'team' THEN EXISTS (SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id=$9 FOR KEY SHARE)
    WHEN 'org' THEN EXISTS (SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id=$9 FOR KEY SHARE)
    ELSE true
  END
RETURNING NULL::text AS old_vector
"""
)
_UPDATE: Final = (
    _VISIBLE
    + """
UPDATE "LiteLLM_MemoryTable" m SET value=$7, updated_by=coalesce($1,$2), updated_at=NOW() AT TIME ZONE 'UTC',
    embedding_model=$10, embedding=$11::text::float8[], vector_key=$12
FROM visible v WHERE m.memory_id=v.memory_id AND v.memory_id=$6 AND v.scope=$8 AND v.scope_id=$9 AND v.can_edit
  AND m.vector_key IS NOT DISTINCT FROM v.vector_key
RETURNING v.vector_key AS old_vector
"""
)
_DELETE: Final = (
    _VISIBLE
    + """
DELETE FROM "LiteLLM_MemoryTable" m USING visible v
WHERE m.memory_id=v.memory_id AND v.key=$6 AND v.can_edit RETURNING m.vector_key
"""
)


def has_identity(auth: UserAPIKeyAuth) -> bool:
    if auth.agent_id is None:
        return bool(auth.authenticated_user_id)
    if auth.managed_agent_policy is not None:
        return auth.managed_agent_policy.agent_id == auth.agent_id
    return bool(auth.authenticated_user_id and auth.jwt_agent_id == auth.agent_id)


async def _agent_grants(auth: UserAPIKeyAuth) -> frozenset[str]:
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import (
        AgentRequestHandler,
        RestrictedAgentAccess,
        agent_access_default_deny,
        verified_human_agent_grants,
    )

    if auth.via_virtual_key:
        from litellm.proxy.mcp_server.auth.user_api_key_auth_mcp import MCPRequestHandler

        fresh: Final = await MCPRequestHandler.refresh_catalog_authority(
            auth.model_copy(update={"requires_fresh_policy": True})
        )
        if not fresh or fresh.catalog_key_agent_changed:
            return frozenset()
        if fresh.user_id != auth.authenticated_user_id or fresh.team_id != auth.team_id:
            return frozenset()
        # A key can narrow its owner's grants, never create them.
        access: Final = await AgentRequestHandler.resolve_key_team_agent_access(fresh, strict=True)
        if (
            not isinstance(access, RestrictedAgentAccess)
            and agent_access_default_deny()
            and fresh.user_role != LitellmUserRoles.PROXY_ADMIN
        ):
            return frozenset()
        grants: Final = await verified_human_agent_grants(fresh.user_id, fresh.team_id)
        return grants & access.agent_ids if isinstance(access, RestrictedAgentAccess) else grants
    if auth.jwt_claims and auth.token is None:
        return await verified_human_agent_grants(auth.authenticated_user_id, auth.team_id)
    return frozenset()


async def _check_agent(auth: UserAPIKeyAuth, configured: bool) -> None:
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry
    from litellm.proxy.agent_endpoints.auth.agent_permission_handler import verified_human_agent_grants

    if not auth.agent_id or auth.managed_agent_policy is not None:
        return
    if auth.agent_id not in await verified_human_agent_grants(auth.authenticated_user_id, auth.team_id):
        raise HTTPException(403, "The user does not have access to this agent.")
    if configured:
        agent: Final = global_agent_registry.get_agent_by_id(auth.agent_id)
        if agent is None or not agent.enabled:
            raise HTTPException(403, "Agent memory is unavailable.")


async def store_for(auth: UserAPIKeyAuth, headers: Mapping[str, str] | None = None) -> "MemoryStore":
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    if not litellm.beta_memory_features_enabled or not has_identity(auth):
        raise HTTPException(403, "Content search requires a gateway user or an authenticated agent.")
    if proxy_server.prisma_client is None:
        raise HTTPException(503, "Memory requires a database.")
    configured: Final = bool(auth.jwt_agent_id and global_agent_registry.is_config_agent(auth.jwt_agent_id))
    await _check_agent(auth, configured)
    caller: Final = auth.model_copy(update={"user_id": auth.authenticated_user_id})
    model: Final = litellm.memory_embedding_model
    router: Final = proxy_server.llm_router
    return MemoryStore(
        db=proxy_server.prisma_client.writer_db,
        auth=caller,
        config_agent=configured,
        encode=router_embedder(
            router,
            model,
            caller,
            proxy_server.proxy_logging_obj,
            check_model=_embedding_check(caller, router, model, headers or {}),
            request_headers=headers,
        )
        if model and router
        else None,
    )


def _embedding_check(
    auth: UserAPIKeyAuth, router: "Router", configured: str, headers: Mapping[str, str]
) -> Callable[[str], Awaitable[None]]:
    """Memory routes skip the inference checks, so run them for the paid embedding call they make."""
    from litellm.llms.anthropic.messages.caller_model_checks import (
        caller_can_call_model,
        caller_within_model_budget,
        caller_within_model_rate_limit,
    )
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_checks import TeamNotFoundError, required_customer_header_names
    from litellm.proxy.hooks.parallel_request_limiter_v3 import ParallelRequestLimiterHook, replacement_model_allowed

    embedding_caller: Final = auth.model_copy(update={"request_route": "/v1/embeddings"})

    async def required_headers() -> tuple[str, ...]:
        try:
            return await required_customer_header_names(
                embedding_caller, proxy_server.prisma_client, proxy_server.user_api_key_cache
            )
        except TeamNotFoundError:
            # Custom auth can name a team LiteLLM has no row for. Such a team requires no headers of its own.
            return await required_customer_header_names(
                embedding_caller.model_copy(update={"team_id": None}),
                proxy_server.prisma_client,
                proxy_server.user_api_key_cache,
            )

    async def memory_request() -> Mapping[str, object]:
        # The embeddings route requires customer headers and a user field, so the memory request supplies those
        # and nothing else: its other headers (tags, a customer id, a trace id) are not part of the embedding call.
        # Memory routes are not held to a trace requirement, so the embedding they make gets its own trace.
        required: Final = frozenset(name.lower() for name in await required_headers())
        sent: Final = tuple((name.lower(), value) for name, value in headers.items() if value.strip())
        return {
            "headers": {
                **{name: value for name, value in reversed(sent) if name in required},
                "x-litellm-trace-id": str(uuid.uuid4()),
            },
            "user_api_key_end_user_id": auth.end_user_id or "",
        }

    async def allowed(model: str) -> bool:
        if await caller_can_call_model(embedding_caller, model, router, await memory_request()) != "allowed":
            return False
        if await caller_within_model_budget(embedding_caller, model) != "allowed":
            return False
        if model == configured:
            return await caller_within_model_rate_limit(embedding_caller, model) == "allowed"
        limiter: Final = proxy_server.proxy_logging_obj.get_proxy_hook("parallel_request_limiter")
        return not isinstance(limiter, ParallelRequestLimiterHook) or await replacement_model_allowed(
            limiter, embedding_caller, model
        )

    async def check(model: str) -> None:
        if not await allowed(model):
            raise HTTPException(403, "The memory embedding model is unavailable to this caller.")

    return check


@dataclass(frozen=True, slots=True)
class MemoryStore:
    db: "PrismaWrapper"
    auth: UserAPIKeyAuth = field(repr=False)
    config_agent: bool
    encode: Embedder | None

    async def _caller(self, *, include_agents: bool) -> tuple[str | bool | None, ...]:
        from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

        # Resolve grants at each query, including after embedding calls and MCP output checks.
        auth: Final = self.auth
        await _check_agent(auth, self.config_agent)
        grants: Final[frozenset[str]] = (
            await _agent_grants(auth) if include_agents and not auth.agent_id else frozenset()
        )
        # Config agents have no DB row. SQL checks the other grants against live agents.
        granted: Final = {
            agent_id: agent.agent_name
            if global_agent_registry.is_config_agent(agent_id)
            and (agent := global_agent_registry.get_agent_by_id(agent_id))
            and agent.enabled
            else None
            for agent_id in grants
        }
        return auth.authenticated_user_id, auth.agent_id, auth.team_id, json.dumps(granted), self.config_agent

    async def spaces(self, *, include_agents: bool) -> tuple[MemorySpace, ...]:
        rows: Final = await self.db.query_raw(
            _SPACES + "SELECT * FROM spaces ORDER BY scope,name", *await self._caller(include_agents=include_agents)
        )
        return tuple(MemorySpace.model_validate(row) for row in rows)

    @property
    def _view_only(self) -> bool:
        return self.auth.user_role in (LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    def _fact(self, row: object) -> MemoryFact:
        fact: Final = MemoryFact.model_validate(row)
        return fact.model_copy(update={"can_edit": False}) if self._view_only else fact

    async def _caller_for_key(self, key: str) -> tuple[str | bool | None, ...]:
        async with db_span("find_unique", "LiteLLM_MemoryTable"):
            agent: Final = await self.db.query_first(
                """SELECT 1 FROM "LiteLLM_MemoryTable" WHERE key=$1 AND scope='agent'""", key
            )
        return await self._caller(include_agents=agent is not None)

    async def get(self, key: str) -> MemoryFact | None:
        if not key.startswith("fact/"):
            return None
        async with db_span("find_unique", "LiteLLM_MemoryTable"):
            row: Final = await self.db.query_first(
                _VISIBLE + "SELECT " + _FIELDS + " FROM visible WHERE key=$6", *await self._caller_for_key(key), key
            )
        return self._fact(row) if row else None

    # Reciprocal rank fusion gives keyword and cosine rankings equal weight without comparing their raw scores.
    async def search(self, request: SearchMemory) -> MemorySearchResponse:
        if "\x00" in request.query:
            raise HTTPException(400, "Memory queries cannot contain a null character.")
        query: Final = request.query.strip()
        vector: Final = await embed(query, self.encode)
        remote: Final = bool(vector and litellm.memory_s3_vector_index)
        allowed: Final = await self.spaces(include_agents=request.scope == "agent") if remote else ()
        tags: Final = [
            space_tag(s.scope, s.scope_id)
            for s in allowed
            if request.scope in (None, s.scope) and request.scope_id in (None, s.scope_id)
        ]
        hits: Final = (
            await s3(
                "QueryVectors",
                {
                    "queryVector": {"float32": vector},
                    "filter": {"space": {"$in": tags}},
                    "topK": 20,
                    "returnDistance": True,
                },
            )
            if remote and tags
            else None
        )
        async with db_span("find_many", "LiteLLM_MemoryTable"):
            rows: Final = await self.db.query_raw(
                _SEARCH,
                *await self._caller(include_agents=request.scope == "agent"),
                request.scope,
                request.scope_id,
                query,
                pg_vector(vector if not remote else ()),
                litellm.memory_embedding_model if vector and not remote else None,
                json.dumps({h.key: h.distance for h in hits.vectors} if hits else {}),
                request.page_size,
                (request.page - 1) * request.page_size,
            )
        return MemorySearchResponse(
            memories=tuple(self._fact(r) for r in rows if r["memory_id"]),
            total=int(str(rows[0]["total"])),
            spaces=_SPACE_LIST.validate_python(rows[0]["spaces"] or ()),
        )

    async def _destination(self, request: EditMemory, memory_id: str) -> MemorySpace | MemoryFact:
        if isinstance(request, SaveMemory):
            scope: Final = request.scope or ("agent" if self.auth.agent_id else "personal")
            options: Final = [
                s
                for s in await self.spaces(include_agents=scope == "agent")
                if s.scope == scope and request.scope_id in (None, s.scope_id)
            ]
            if len(options) != 1:
                raise HTTPException(403, "Choose one scope_id from the spaces returned by search.")
            return options[0]
        previous: Final = await self.get("fact/" + memory_id)
        if not previous or not previous.can_edit:
            raise HTTPException(404, "Memory not found or not editable.")
        return previous

    def _require_writer(self) -> None:
        if self._view_only:
            raise HTTPException(403, "View-only users cannot change memory.")

    async def save(self, request: EditMemory, memory_id: str) -> MemoryFact:
        self._require_writer()
        if "\x00" in request.content:
            raise HTTPException(400, "Memory content cannot contain a null character.")
        destination: Final = await self._destination(request, memory_id)
        scope, scope_id = destination.scope, destination.scope_id
        vector: Final = await embed(request.content, self.encode)
        remote: Final = bool(vector and litellm.memory_s3_vector_index)
        key: Final = str(uuid.uuid4()) if remote else None
        indexed: Final = (
            await s3(
                "PutVectors",
                {
                    "vectors": [
                        {"key": key, "data": {"float32": vector}, "metadata": {"space": space_tag(scope, scope_id)}}
                    ]
                },
            )
            if key
            else None
        )
        try:
            async with db_span(
                "upsert", "LiteLLM_MemoryTable", "insert" if isinstance(request, SaveMemory) else "update"
            ):
                result: Final = await self.db.query_first(
                    _INSERT if isinstance(request, SaveMemory) else _UPDATE,
                    *await self._caller(include_agents=scope == "agent"),
                    memory_id,
                    request.content,
                    scope,
                    scope_id,
                    litellm.memory_embedding_model if vector and (not remote or indexed) else None,
                    pg_vector(vector if not remote else ()),
                    key if indexed else None,
                )
            if not result:
                raise HTTPException(409, "Memory or membership changed. Refresh and retry.")
        except Exception:
            if indexed:
                await s3("DeleteVectors", {"keys": [key]})
            raise
        if result.get("old_vector"):
            await s3("DeleteVectors", {"keys": [result["old_vector"]]})
        return MemoryFact(
            memory_id=memory_id,
            key="fact/" + memory_id,
            value=request.content,
            scope=scope,
            scope_id=scope_id,
            can_edit=True,
        )

    async def delete(self, key: str) -> MemoryDeleteResponse:
        self._require_writer()
        async with db_span("delete", "LiteLLM_MemoryTable"):
            row: Final = await self.db.query_first(_DELETE, *await self._caller_for_key(key), key)
        if not row:
            raise HTTPException(404, "Memory not found or not editable.")
        if row.get("vector_key"):
            await s3("DeleteVectors", {"keys": [row["vector_key"]]})
        return MemoryDeleteResponse(key=key, deleted=True)
