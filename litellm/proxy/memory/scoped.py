import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from litellm._uuid import uuid
from litellm.exceptions import BudgetExceededError
from litellm.proxy.common_utils.semantic_text_index import Embedder

Scope: TypeAlias = Literal["personal", "team", "org"]
Content: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Identifier: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]


class Database(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Remember(Request):
    content: Content
    scope: Scope = "personal"
    scope_id: Identifier | None = Field(
        default=None, description="Required for multiple teams or organizations. Use search to list destinations."
    )


class Search(Request):
    query: str = Field(default="", max_length=300)
    scope: Literal["all", "personal", "team", "org"] = Field(
        default="all", description="Use all unless the user explicitly limits the search."
    )
    semantic: bool = Field(default=True, description="Include related meanings when embeddings are configured.")
    scope_id: Identifier | None = None
    offset: int = Field(default=0, ge=0, le=2147483647)
    limit: int = Field(default=20, ge=1, le=100)


class Forget(Request):
    id: Identifier


class Update(Forget):
    content: Content


class Space(BaseModel, frozen=True):
    scope: Scope
    scope_id: str
    name: str


class Fact(Space, frozen=True):
    id: str
    content: str
    updated_at: datetime
    can_edit: bool


class Page(BaseModel, frozen=True):
    spaces: tuple[Space, ...]
    entries: tuple[Fact, ...]
    next_offset: int | None


class Refused(BaseModel, frozen=True):
    error: str


# Legacy rows have no scope. Keep legacy user_id/team_id empty on scoped writes so
# older workers cannot apply their user OR team visibility rule during rollout.
_SPACES: Final = """
WITH caller AS (
    SELECT user_id, teams FROM "LiteLLM_UserTable" WHERE user_id = $1
), spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM caller
    UNION ALL
    SELECT 'team', t.team_id, COALESCE(t.team_alias,t.team_id),
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',c.user_id,'role','admin'))
    FROM caller c JOIN "LiteLLM_TeamTable" t ON t.team_id = ANY(c.teams)
    WHERE NOT t.blocked AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',c.user_id))
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, COALESCE(m.user_role='org_admin',false)
    FROM caller c JOIN "LiteLLM_OrganizationMembership" m USING(user_id)
    JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
)
"""

_SEARCH: Final = (
    _SPACES
    + """
, scored AS MATERIALIZED (
    SELECT m.memory_id AS id, m.value AS content, s.scope, s.scope_id, s.name,
           m.updated_at AT TIME ZONE 'UTC' AS updated_at, s.admin OR m.created_by=$1 AS can_edit,
           strpos(lower(m.value), lower($4)) > 0 AS phrase,
           (SELECT count(DISTINCT word) FROM unnest(string_to_array(lower($4), ' ')) word
             WHERE strpos(lower(m.value), word) > 0) AS matches,
           CASE WHEN m.embedding_model=$7 AND cardinality(m.embedding)=cardinality($8::text::float8[])
                THEN (SELECT sum(x*y) FROM unnest(m.embedding, $8::text::float8[]) AS pair(x,y))
           END AS similarity
    FROM spaces s JOIN "LiteLLM_MemoryTable" m USING(scope, scope_id)
    WHERE ($2='all' OR s.scope=$2) AND ($3::text IS NULL OR s.scope_id=$3)
), ranked AS (
    SELECT *,
      CASE WHEN matches > 0 THEN 1.0 / (60 + rank() OVER (ORDER BY phrase DESC, matches DESC)) ELSE 0 END AS lexical,
      CASE WHEN similarity >= 0.3 THEN 1.0 / (60 + rank() OVER (ORDER BY similarity DESC NULLS LAST)) ELSE 0 END AS semantic
    FROM scored
)
SELECT id, content, scope, scope_id, name, updated_at, can_edit FROM ranked
WHERE $4 = '' OR lexical + semantic > 0
ORDER BY phrase DESC, lexical + semantic DESC, updated_at DESC, id
LIMIT $5 OFFSET $6
"""
)

_INSERT: Final = (
    _SPACES
    + """
INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding)
SELECT $2, 'fact/' || $2, $3, scope, scope_id, $1, $1, NOW() AT TIME ZONE 'UTC', $6, $7::text::float8[]
FROM spaces WHERE scope=$4 AND scope_id=$5 RETURNING memory_id
"""
)
_EDITABLE: Final = """
 WHERE m.memory_id=$2 AND m.scope=s.scope AND m.scope_id=s.scope_id AND (m.created_by=$1 OR s.admin)
 RETURNING memory_id
"""
_UPDATE: Final = (
    _SPACES
    + """
UPDATE "LiteLLM_MemoryTable" m SET value=$3, updated_by=$1, updated_at=NOW() AT TIME ZONE 'UTC',
       embedding_model=$4, embedding=$5::text::float8[]
FROM spaces s
"""
    + _EDITABLE
)
_DELETE: Final = _SPACES + 'DELETE FROM "LiteLLM_MemoryTable" m USING spaces s' + _EDITABLE


def destination(request: Remember, spaces: tuple[Space, ...]) -> Space | Refused:
    options: Final = tuple(
        s for s in spaces if s.scope == request.scope and (request.scope_id is None or s.scope_id == request.scope_id)
    )
    if len(options) == 1:
        return options[0]
    if not options:
        return Refused(error="No matching membership. Search memory for available scopes.")
    return Refused(error="Multiple memberships. Search memory for spaces and ask the user which one to use.")


@dataclass(frozen=True, slots=True)
class SemanticSearch:
    model: str
    embed: Embedder

    async def vector(self, text: str) -> tuple[str | None, str]:
        try:
            (values,) = await asyncio.wait_for(self.embed((text,)), timeout=4)
            norm: Final = math.hypot(*values)
            if norm and math.isfinite(norm):
                return self.model, "{" + ",".join(str(x / norm) for x in values) + "}"
        except (TimeoutError, HTTPException, OpenAIError, BudgetExceededError, ValueError, OSError):
            # A failed optional embedding must neither lose a save nor retain a stale vector on edit.
            return None, "{}"
        return None, "{}"


class Memories:
    def __init__(self, db: Database, user_id: str, semantic: SemanticSearch | None = None) -> None:
        self.semantic = semantic
        self.db = db
        self.user_id = user_id

    async def spaces(self) -> tuple[Space, ...]:
        rows: Final = await self.db.query_raw(
            _SPACES + "SELECT * FROM spaces ORDER BY scope, name, scope_id", self.user_id
        )
        return tuple(Space.model_validate(row) for row in rows)

    async def search(self, request: Search) -> Page:
        query: Final = " ".join(request.query.split())
        vector: Final = (
            await self.semantic.vector(query) if self.semantic and query and request.semantic else (None, "{}")
        )
        spaces: Final = await self.spaces()
        rows: Final = await self.db.query_raw(
            _SEARCH,
            self.user_id,
            request.scope,
            request.scope_id,
            query,
            request.limit + 1,
            request.offset,
            *vector,
        )
        return Page(
            spaces=spaces,
            entries=tuple(Fact.model_validate(row) for row in rows[: request.limit]),
            next_offset=request.offset + request.limit if len(rows) > request.limit else None,
        )

    async def prepare(self, request: Remember | Update | Forget) -> "Change | Refused":
        if isinstance(request, Remember):
            space: Final = destination(request, await self.spaces())
            if isinstance(space, Refused):
                return space
            return Change(id=str(uuid.uuid4()), action="remembered", space=space)
        return Change(id=request.id, action="updated" if isinstance(request, Update) else "forgotten")

    async def commit(self, request: Remember | Update | Forget, change: "Change") -> bool:
        if not isinstance(request, (Remember, Update)):
            return bool(await self.db.query_raw(_DELETE, self.user_id, request.id))
        vector: Final = await self.semantic.vector(request.content) if self.semantic else (None, "{}")
        if isinstance(request, Remember):
            return change.space is not None and bool(
                await self.db.query_raw(
                    _INSERT,
                    self.user_id,
                    change.id,
                    request.content,
                    change.space.scope,
                    change.space.scope_id,
                    *vector,
                )
            )
        return bool(await self.db.query_raw(_UPDATE, self.user_id, request.id, request.content, *vector))


class Change(BaseModel, frozen=True):
    id: str
    action: Literal["remembered", "updated", "forgotten"]
    space: Space | None = None
