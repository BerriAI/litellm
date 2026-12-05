"""Budget scopes in the database, through the Rust budget scope repository."""

from collections.abc import Sequence
from datetime import date
from typing import Final, Protocol

from typing_extensions import LiteralString

from litellm.proxy.spend_tracking.budget_scopes import ScopeMatch, ScopePolicy, ToolSpend
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import RustBudgetScopeRepository

DELETE_TEAM_SCOPES_SQL: Final = """DELETE FROM "LiteLLM_BudgetScope" WHERE match->'team_id'->>0 = ANY($1::text[])"""


class Transaction(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...


class TeamNotFound(Exception):
    pass


def _rust() -> RustBudgetScopeRepository:
    return rust_database.required_repository(RustBudgetScopeRepository)


def _scopes(payloads: Sequence[str]) -> tuple[ScopePolicy, ...]:
    return tuple(ScopePolicy.model_validate_json(payload) for payload in payloads)


async def delete_team_scopes(transaction: Transaction, team_ids: Sequence[str]) -> None:
    """Deletes the scopes of ``team_ids`` inside the Prisma transaction that deletes those teams."""
    await transaction.execute_raw(DELETE_TEAM_SCOPES_SQL, list(team_ids))


class BudgetScopeRepository:
    async def find(self, scope_id: str) -> ScopePolicy | None:
        return rust_database.decode(ScopePolicy, await _rust().find(scope_id))

    async def for_team(self, team_id: str, org_id: str | None) -> tuple[ScopePolicy, ...]:
        return _scopes(await _rust().of_team(team_id, org_id))

    async def for_user(self, user_id: str) -> tuple[ScopePolicy, ...]:
        return _scopes(await _rust().of_user(user_id))

    async def for_user_when_connected(self, user_id: str) -> tuple[ScopePolicy, ...] | None:
        """The scopes of a user without a team, or None while no database is open to read them from."""
        return None if rust_database.current() is None else await self.for_user(user_id)

    async def for_team_when_connected(self, team_id: str, org_id: str | None) -> tuple[ScopePolicy, ...] | None:
        """The team's scopes, or None while no database is open to read them from."""
        return None if rust_database.current() is None else await self.for_team(team_id, org_id)

    async def for_budget(self, budget_id: str) -> tuple[ScopePolicy, ...]:
        return _scopes(await _rust().of_budget(budget_id))

    async def filtered(self, team_id: str | None, org_id: str | None) -> tuple[ScopePolicy, ...]:
        return _scopes(await _rust().list(team_id, org_id))

    async def team_organization(self, team_id: str) -> str | None:
        found, organization = await _rust().team_organization(team_id)
        if not found:
            raise TeamNotFound(team_id)
        return organization

    async def create(
        self,
        scope_id: str,
        budget_id: str,
        match: ScopeMatch,
        *,
        per_member: bool,
        actor: str,
        new_budget: tuple[float, str] | None = None,
    ) -> None:
        """Stores the scope. ``new_budget`` is the ``(max_budget, budget_duration)`` of a budget to create under
        ``budget_id`` in the same transaction."""
        await _rust().create(
            scope_id, budget_id, match.model_dump_json(exclude_none=True), per_member, actor, new_budget
        )

    async def replace(
        self,
        scope_id: str,
        *,
        new_scope_id: str,
        budget_id: str,
        match: ScopeMatch,
        per_member: bool,
        actor: str,
        budget_limit: tuple[float, str] | None = None,
    ) -> bool:
        """Replaces the scope and, with ``budget_limit``, sets its budget's limit in the same transaction.
        Answers whether the scope was there."""
        return await _rust().replace(
            scope_id,
            new_scope_id,
            budget_id,
            match.model_dump_json(exclude_none=True),
            per_member,
            actor,
            budget_limit,
        )

    async def delete(self, scope_ids: Sequence[str]) -> tuple[ScopeMatch, ...]:
        return tuple(ScopeMatch.model_validate_json(match) for match in await _rust().delete(list(scope_ids)))

    async def tool_spend(
        self,
        *,
        start: date,
        end: date,
        team_ids: tuple[str, ...] | None = None,
        org_id: str | None = None,
        user_ids: tuple[str, ...] | None = None,
        ai_tools: tuple[str, ...] | None = None,
        excluded_users: tuple[str, ...] = (),
        untagged: bool = False,
    ) -> tuple[ToolSpend, ...]:
        """Daily team spend over ``[start, end)`` per AI tool and member. ``untagged`` keeps spend with no tool."""
        rows: Final = await _rust().spend(
            start.isoformat(),
            end.isoformat(),
            team_ids=None if team_ids is None else list(team_ids),
            org_id=org_id,
            user_ids=None if user_ids is None else list(user_ids),
            ai_tools=None if ai_tools is None else list(ai_tools),
            excluded_users=list(excluded_users),
            untagged=untagged,
        )
        return tuple(ToolSpend.model_validate_json(row) for row in rows)

    async def personal_spend(
        self, *, start: date, end: date, user_id: str, ai_tools: tuple[str, ...] | None
    ) -> tuple[ToolSpend, ...]:
        """Daily spend over ``[start, end)`` per AI tool on ``user_id``'s keys with no team and no project."""
        rows: Final = await _rust().personal_spend(
            start.isoformat(),
            end.isoformat(),
            user_id,
            ai_tools=None if ai_tools is None else list(ai_tools),
            untagged=ai_tools is None,
        )
        return tuple(ToolSpend.model_validate_json(row) for row in rows)

    async def scope_spend(
        self,
        policy: ScopePolicy,
        *,
        start: date,
        end: date,
        user_id: str | None = None,
        excluded_users: tuple[str, ...] = (),
    ) -> tuple[ToolSpend, ...]:
        if policy.match.team_id is None and policy.match.user_id:
            return await self.personal_spend(
                start=start,
                end=end,
                user_id=policy.match.user_id[0],
                ai_tools=policy.match.ai_tool,
            )
        return await self.tool_spend(
            start=start,
            end=end,
            team_ids=policy.match.team_id,
            org_id=policy.match.org_id[0] if policy.match.org_id else None,
            user_ids=(user_id,) if user_id is not None else policy.match.user_id,
            ai_tools=policy.match.ai_tool,
            excluded_users=excluded_users,
            untagged=policy.match.ai_tool is None,
        )
