"""In-memory stand-ins for the Rust repositories (the auth objects and the spend log window sums), patched in
through ``rust_database.repository``.

Each fake keeps separate reader and writer rows (a writer read sees ``writer`` when it is set, else ``rows``),
logs every lookup, and raises a row that is an exception. Threads porting more auth objects add their fake as
another field of ``RustAuthStores``.
"""

import inspect
import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Final, Literal

import pytest
from pydantic import BaseModel
from pydantic_core import to_json

from litellm.models.budget_window_spend import BudgetWindowSpend
from litellm.proxy._types import (
    LiteLLM_OrganizationTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_VerificationToken,
    LiteLLM_VerificationTokenView,
    UserAPIKeyAuth,
)
from litellm.repositories import rust_database
from litellm.repositories.customer_hierarchy_repository import CustomerMemberRow, CustomerOrgRow, CustomerPolicy
from litellm.rust_bridge._rust import (
    RustAccessGroupRepository,
    RustAgentIdentityRepository,
    RustAuditLogRepository,
    RustBudgetRepository,
    RustBudgetWindowSpendRepository,
    RustCredentialRepository,
    RustCustomerHierarchyRepository,
    RustDatabaseFailure,
    RustEndUserRepository,
    RustJwtKeyMappingRepository,
    RustKeyLookupRepository,
    RustKeyOwnersRepository,
    RustKeyRepository,
    RustModelAccessGroupRepository,
    RustObjectPermissionRepository,
    RustOrganizationRepository,
    RustProjectRepository,
    RustProxyModelRepository,
    RustRecordNotFound,
    RustSpendLogRepository,
    RustTagRepository,
    RustTeamMembershipRepository,
    RustTeamRepository,
    RustUniqueViolation,
    RustUserRepository,
)


def native_database_failure(kind: Literal["unreachable", "capacity", "other", "not_found"]) -> RustDatabaseFailure:
    variant: Final = RustRecordNotFound if kind == "not_found" else RustDatabaseFailure
    failure: Final = variant(f"database query failed: {kind}")
    failure.kind = "other" if kind == "not_found" else kind
    failure.unavailable = kind in ("unreachable", "capacity")
    failure.sqlstate = None
    failure.constraint = None
    failure.transaction_expired = False
    failure.statement_timed_out = False
    failure.tls_rejected = False
    failure.requeue_safe = False
    return failure


def _key_view_json(view: LiteLLM_VerificationTokenView) -> str:
    """Timestamps end in ``+00:00`` like the Rust key repository writes them, which Python 3.10 can read back."""
    timestamps: Final = {
        name: (value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc))
        .astimezone(timezone.utc)
        .isoformat()
        for name, value in view
        if isinstance(value, datetime)
    }
    return json.dumps({**view.model_dump(mode="json"), **timestamps})


@dataclass
class FakeKeyStore:
    """``combined_view`` rows by hash, written the way the Prisma row was, shaped through the view model."""

    rows: dict[str, Mapping[str, object] | Exception] = field(default_factory=dict)
    writer: dict[str, Mapping[str, object] | Exception] | None = None
    lookups: list[tuple[str, bool]] = field(default_factory=list)

    async def find(self, token: str, *, use_writer: bool = False) -> str | None:
        self.lookups.append((token, use_writer))
        source = self.writer if use_writer and self.writer is not None else self.rows
        row = source.get(token)
        if isinstance(row, Exception):
            raise row
        return None if row is None else _key_view_json(LiteLLM_VerificationTokenView(**row))


@dataclass(frozen=True)
class JwtMapping:
    jwt_claim_name: str
    jwt_claim_value: str
    token: str
    jwt_issuer: str = ""
    is_active: bool = True
    written_by: str | None = None


@dataclass
class FakeJwtKeyMappingStore:
    mappings: list[JwtMapping] = field(default_factory=list)
    error: Exception | None = None
    lookups: list[tuple[str, str, str | None]] = field(default_factory=list)

    async def mapped_token(
        self, jwt_claim_name: str, jwt_claim_value: str, jwt_issuer: str | None = None
    ) -> str | None:
        self.lookups.append((jwt_claim_name, jwt_claim_value, jwt_issuer))
        if self.error is not None:
            raise self.error
        return next(
            (
                m.token
                for m in self.mappings
                if m.is_active
                and (m.jwt_claim_name, m.jwt_claim_value, m.jwt_issuer)
                == (jwt_claim_name, jwt_claim_value, jwt_issuer or "")
            ),
            None,
        )

    async def mapped_claims(self, tokens: Sequence[str]) -> list[tuple[str, str, str]]:
        if self.error is not None:
            raise self.error
        return [(m.jwt_issuer, m.jwt_claim_name, m.jwt_claim_value) for m in self.mappings if m.token in tokens]

    async def insert(
        self, jwt_claim_name: str, jwt_claim_value: str, token: str, *, jwt_issuer: str | None = None, written_by: str
    ) -> tuple[bool, str | None]:
        if self.error is not None:
            raise self.error
        scope: Final = (jwt_claim_name, jwt_claim_value, jwt_issuer or "")
        holder: Final = next(
            (m for m in self.mappings if (m.jwt_claim_name, m.jwt_claim_value, m.jwt_issuer) == scope), None
        )
        if holder is not None:
            return False, holder.token if holder.is_active else None
        self.mappings.append(JwtMapping(*scope[:2], token=token, jwt_issuer=scope[2], written_by=written_by))
        return True, token


AuditLogRow = tuple[str, int, str | None, str | None, str, str, str, str | None, str | None]
_AUDIT_LOG_COLUMNS: Final = (
    "id",
    "updated_at",
    "changed_by",
    "changed_by_api_key",
    "action",
    "table_name",
    "object_id",
    "before_value",
    "updated_values",
)
_EPOCH: Final = datetime(1970, 1, 1, tzinfo=timezone.utc)


def audit_log_data(row: AuditLogRow) -> Mapping[str, object]:
    """One row the audit log repository was handed, as the mapping Prisma's ``create`` took: columns that are None
    left out, the time as an aware UTC datetime, and the two values as JSON text."""
    values: Final = (row[0], _EPOCH + timedelta(microseconds=row[1]), *row[2:])
    return {column: value for column, value in zip(_AUDIT_LOG_COLUMNS, values) if value is not None}


@dataclass
class FakeAuditLogStore:
    """Audit log rows in the order they were inserted, each as ``audit_log_data`` shapes it.

    A test that hands the proxy a Prisma double with an audit log table also sees each insert there, as a
    ``create`` or a ``create_many`` with the same mapping, so that double's side effects (an error, a stall) still
    decide how the write ends."""

    rows: list[Mapping[str, object]] = field(default_factory=list)
    error: Exception | None = None
    next_errors: list[Exception] = field(default_factory=list)
    attempts: int = 0
    during_attempt: Callable[[], Awaitable[None]] | None = None

    @staticmethod
    def _prisma_table() -> object | None:
        from litellm.proxy import proxy_server

        client: Final = proxy_server.prisma_client
        return None if client is None else client.db.litellm_auditlog

    async def _fail_if_scripted(self) -> None:
        self.attempts += 1
        if self.during_attempt is not None:
            await self.during_attempt()
        if self.next_errors:
            raise self.next_errors.pop(0)
        if self.error is not None:
            raise self.error

    async def insert(self, row: AuditLogRow) -> None:
        await self._fail_if_scripted()
        data: Final = audit_log_data(row)
        self.rows.append(data)
        table: Final = self._prisma_table()
        if table is not None:
            await table.create(data=data)

    async def insert_many(self, rows: Sequence[AuditLogRow]) -> None:
        await self._fail_if_scripted()
        data: Final = tuple(audit_log_data(row) for row in rows)
        self.rows.extend(data)
        table: Final = self._prisma_table()
        if table is not None:
            await table.create_many(data=data)


@dataclass
class FakeAgentIdentityStore:
    """``(agent_id, revision)`` of each identity that is active on an enabled, identity managed agent."""

    current: set[tuple[str, str]] = field(default_factory=set)
    error: Exception | None = None
    recorded: list[tuple[str, str]] = field(default_factory=list)

    async def record_authentication(self, agent_id: str, revision: str) -> bool:
        if self.error is not None:
            raise self.error
        if (agent_id, revision) not in self.current:
            return False
        self.recorded.append((agent_id, revision))
        return True


@dataclass(frozen=True)
class GroupBudget:
    spend: float = 0.0
    max_budget: float | None = None
    soft_budget: float | None = None
    has_budget_windows: bool = False


@dataclass
class FakeModelAccessGroupStore:
    groups: dict[str, GroupBudget] = field(default_factory=dict)
    error: Exception | None = None
    budget_lookups: list[tuple[str, ...]] = field(default_factory=list)

    async def find_names(self, limit: int) -> list[str]:
        if self.error is not None:
            raise self.error
        return list(self.groups)[:limit]

    async def find_budgets(self, names: Sequence[str]) -> list[tuple[str, float, float | None, float | None, bool]]:
        self.budget_lookups.append(tuple(names))
        if self.error is not None:
            raise self.error
        return [
            (name, group.spend, group.max_budget, group.soft_budget, group.has_budget_windows)
            for name, group in self.groups.items()
            if name in names
        ]


def _json(row: Mapping[str, object] | Exception | None) -> str | None:
    if isinstance(row, Exception):
        raise row
    return None if row is None else to_json(row).decode()


@dataclass
class FakeBudgetStore:
    """``LiteLLM_BudgetTable`` rows by ``budget_id``."""

    rows: dict[str, Mapping[str, object] | Exception] = field(default_factory=dict)
    writer: dict[str, Mapping[str, object] | Exception] | None = None
    lookups: list[str] = field(default_factory=list)

    async def find_end_user_default_budget(self, budget_id: str) -> str | None:
        self.lookups.append(budget_id)
        return _json(self.rows.get(budget_id))

    async def find_team_member_default_budget(self, budget_id: str, *, use_writer: bool = False) -> str | None:
        if use_writer and self.writer is not None:
            self.lookups.append(budget_id)
            return _json(self.writer.get(budget_id))
        return await self.find_end_user_default_budget(budget_id)


@dataclass
class FakeCredentialStore:
    """``LiteLLM_CredentialsTable`` rows. A read that prefers the writer sees ``writer`` when it is set, and logs
    its name with True."""

    rows: list[Mapping[str, object]] = field(default_factory=list)
    writer: list[Mapping[str, object]] | None = None
    lookups: list[tuple[str, bool]] = field(default_factory=list)

    def _side(self, prefer_writer: bool) -> list[Mapping[str, object]]:
        return self.writer if prefer_writer and self.writer is not None else self.rows

    async def find_all(self) -> list[str]:
        return [to_json(row).decode() for row in self._side(True)]

    async def find_by_name(
        self, credential_name: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> str | None:
        self.lookups.append((credential_name, prefer_writer or use_writer))
        return _json(
            next(
                (row for row in self._side(prefer_writer or use_writer) if row["credential_name"] == credential_name),
                None,
            )
        )

    async def insert(
        self,
        *,
        credential_name: str,
        display_name: str | None,
        credential_values: str,
        credential_info: str,
        written_by: str,
    ) -> None:
        stored: Final = self._side(True)
        if any(row["credential_name"] == credential_name for row in stored):
            raise RustUniqueViolation("Credential name is taken")
        stored.append(
            {
                "credential_name": credential_name,
                "display_name": display_name,
                "credential_values": json.loads(credential_values),
                "credential_info": json.loads(credential_info),
                "written_by": written_by,
            }
        )

    async def update(
        self,
        *,
        credential_name: str,
        display_name: str | None,
        credential_values: str,
        credential_info: str,
        written_by: str,
    ) -> bool:
        if not await self.delete(credential_name):
            return False
        await self.insert(
            credential_name=credential_name,
            display_name=display_name,
            credential_values=credential_values,
            credential_info=credential_info,
            written_by=written_by,
        )
        return True

    async def delete(self, credential_name: str) -> bool:
        stored: Final = self._side(True)
        kept: Final = [row for row in stored if row["credential_name"] != credential_name]
        removed: Final = len(kept) < len(stored)
        stored[:] = kept
        return removed


_END_USER_RESTRICTIONS: Sequence[str] = (
    "budget_id",
    "allowed_model_region",
    "default_model",
    "object_permission_id",
)


@dataclass
class FakeProxyModelStore:
    """``LiteLLM_ProxyModelTable`` rows. A read that does not prefer the writer sees ``replica`` when it is set.
    ``error`` is raised by the next read.

    A test that hands the proxy a Prisma double with a model table also sees each write there, as a ``create`` or an
    ``update`` with the same columns, so that double's side effects still decide how the write ends."""

    rows: list[Mapping[str, object]] = field(default_factory=list)
    replica: list[Mapping[str, object]] | None = None
    error: Exception | None = None

    def _read(self, prefer_writer: bool) -> Sequence[Mapping[str, object]]:
        error, self.error = self.error, None
        if error is not None:
            raise error
        return self.replica if self.replica is not None and not prefer_writer else self.rows

    async def find_all(self, *, prefer_writer: bool = False) -> list[str]:
        return [to_json(row).decode() for row in self._read(prefer_writer)]

    async def record_by_model_id(
        self, model_id: str, *, prefer_writer: bool = False, use_writer: bool = False
    ) -> str | None:
        source: Final = self._read(prefer_writer or use_writer)
        row: Final = next((item for item in source if item["model_id"] == model_id), None)
        if row is None:
            return None
        return _json(
            {
                **row,
                "litellm_params": json.dumps(row["litellm_params"]),
                "model_info": json.dumps(row["model_info"]) if row.get("model_info") is not None else None,
            }
        )

    @staticmethod
    async def _write_to_prisma_double(action: str, **arguments: object) -> None:
        from litellm.proxy import proxy_server

        table: Final = getattr(getattr(proxy_server.prisma_client, "db", None), "litellm_proxymodeltable", None)
        outcome: Final = getattr(table, action, lambda **_: None)(**arguments)
        if inspect.isawaitable(outcome):
            await outcome

    async def insert(
        self,
        *,
        model_id: str,
        model_name: str,
        litellm_params: str,
        model_info: str,
        blocked: bool,
        written_by: str,
    ) -> str:
        columns: Final = {"model_id": model_id, "model_name": model_name, "blocked": blocked}
        await self._write_to_prisma_double(
            "create",
            data={
                **columns,
                "litellm_params": litellm_params,
                "model_info": model_info,
                "created_by": written_by,
                "updated_by": written_by,
            },
        )
        if any(row["model_id"] == model_id for row in self.rows):
            raise RustUniqueViolation("Model ID is taken")
        row: Final = {
            **proxy_model_row(model_id, created_by=written_by),
            **columns,
            "litellm_params": json.loads(litellm_params),
            "model_info": json.loads(model_info),
        }
        self.rows.append(row)
        return to_json(row).decode()

    async def _update(self, model_id: str, data: Mapping[str, object]) -> str | None:
        await self._write_to_prisma_double("update", where={"model_id": model_id}, data=data)
        stored: Final = next((index for index, row in enumerate(self.rows) if row["model_id"] == model_id), None)
        if stored is None:
            return None
        self.rows[stored] = {**self.rows[stored], **data}
        return to_json(self.rows[stored]).decode()

    async def set_blocked(self, model_id: str, *, blocked: bool, written_by: str) -> str | None:
        return await self._update(model_id, {"blocked": blocked, "updated_by": written_by})

    async def set_model_info(self, model_id: str, model_info: str) -> bool:
        return await self._update(model_id, {"model_info": json.loads(model_info)}) is not None


@dataclass
class FakeCustomerHierarchyStore:
    """Customer member rows by ``customer_member_id`` and the organization rows aliases are looked up in."""

    members: dict[str, CustomerMemberRow] = field(default_factory=dict)
    organization_rows: tuple[CustomerOrgRow, ...] = ()

    organization_policies: dict[str, CustomerPolicy] = field(default_factory=dict)
    team_policies: dict[str, CustomerPolicy] = field(default_factory=dict)
    failure: Exception | None = None

    async def organization_policy(self, entity_id: str) -> str | None:
        return _encoded(self.failure or self.organization_policies.get(entity_id))

    async def team_policy(self, entity_id: str) -> str | None:
        return _encoded(self.failure or self.team_policies.get(entity_id))

    async def member(self, customer_member_id: str) -> str | None:
        if self.failure is not None:
            raise self.failure
        found: Final = self.members.get(customer_member_id)
        return None if found is None else found.model_dump_json()

    async def organizations(self, alias: str) -> list[str]:
        if self.failure is not None:
            raise self.failure
        return [row.model_dump_json() for row in self.organization_rows if row.alias == alias][:2]


@dataclass
class FakeEndUserStore:
    """``LiteLLM_EndUserTable`` rows by ``user_id``, with ``litellm_budget_table`` and ``object_permission`` nested."""

    rows: dict[str, Mapping[str, object] | Exception] = field(default_factory=dict)
    error: Exception | None = None
    lookups: list[str] = field(default_factory=list)

    async def find_with_budget_and_object_permission(self, end_user_id: str) -> str | None:
        self.lookups.append(end_user_id)
        if self.error is not None:
            raise self.error
        return _json(self.rows.get(end_user_id))

    async def find_restricted_ids(self, limit: int) -> list[str]:
        if self.error is not None:
            raise self.error
        return [
            end_user_id
            for end_user_id, row in self.rows.items()
            if not isinstance(row, Exception)
            and (
                row.get("blocked")
                or any(row.get(column) is not None for column in _END_USER_RESTRICTIONS)
                or bool(row.get("models"))
            )
        ][:limit]


@dataclass
class FakeUserStore:
    """``LiteLLM_UserTable`` rows by ``user_id``, each answered as stored with its ``organization_memberships``.

    A sign-in resolves to the row of its own id only: the SSO id and email fallbacks and their linking are the Rust
    repository's, tested against Postgres there. A writer read sees ``writer`` when it is set, else ``rows``; a row
    that is an exception is raised. ``sign_ins`` logs each resolve as its arguments and whether it read the writer,
    and ``inserts`` each insert as its arguments. ``lens`` holds the ``opted_out`` and ``excluded`` settings of the
    users that have a row, and ``blocked_lens_owners_answer`` stands in for the lookup of blocked owners when set.
    """

    rows: MutableMapping[str, Mapping[str, object] | Exception] = field(default_factory=dict)
    writer: MutableMapping[str, Mapping[str, object] | Exception] | None = None
    error: Exception | None = None
    sign_ins: list[tuple[Mapping[str, object], bool]] = field(default_factory=list)
    email_checks: list[tuple[str, str]] = field(default_factory=list)
    inserts: list[Mapping[str, object]] = field(default_factory=list)
    lens: dict[str, Mapping[str, bool]] = field(default_factory=dict)
    deactivate_user: Callable[[str], Mapping[str, object] | None] | None = None
    blocked_lens_owners_answer: Callable[[frozenset[str]], Awaitable[Sequence[str]]] | None = None

    def _source(self, writer: bool) -> MutableMapping[str, Mapping[str, object] | Exception]:
        return self.writer if writer and self.writer is not None else self.rows

    async def resolve(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        email_verified: bool | None = None,
        links_any_user: bool,
        use_writer: bool = False,
        read_only: bool = False,
    ) -> str | None:
        self.sign_ins.append(
            (
                {
                    "user_id": user_id,
                    "sso_user_id": sso_user_id,
                    "user_email": user_email,
                    "email_verified": email_verified,
                    "links_any_user": links_any_user,
                    **({"read_only": True} if read_only else {}),
                },
                use_writer,
            )
        )
        if self.error is not None:
            raise self.error
        row: Final = self._source(use_writer).get(user_id)
        if isinstance(row, Exception):
            raise row
        return None if row is None else to_json({"organization_memberships": [], **row}).decode()

    async def deactivate(self, user_id: str) -> str | None:
        assert self.deactivate_user is not None
        metadata: Final = self.deactivate_user(user_id)
        return None if metadata is None else json.dumps(metadata)

    async def lens_privacy(self, user_id: str) -> str | None:
        return None if user_id not in self.lens else json.dumps(self.lens[user_id])

    async def set_lens_privacy(
        self, user_id: str, *, opted_out: bool | None = None, excluded: bool | None = None
    ) -> str | None:
        if user_id in self.lens:
            changes: Final = {"opted_out": opted_out, "excluded": excluded}
            self.lens[user_id] = {
                **self.lens[user_id],
                **{setting: value for setting, value in changes.items() if value is not None},
            }
        return await self.lens_privacy(user_id)

    async def lens_exclusions(self, cursor: str | None, limit: int) -> list[str]:
        excluded: Final = sorted(user for user, privacy in self.lens.items() if privacy["excluded"])
        return [user for user in excluded if cursor is None or user > cursor][:limit]

    async def blocked_lens_owners(self, user_ids: Sequence[str]) -> Sequence[str]:
        if self.blocked_lens_owners_answer is not None:
            return await self.blocked_lens_owners_answer(frozenset(user_ids))
        return [user for user in user_ids if user in self.lens and any(self.lens[user].values())]

    async def email_belongs_to_another_user(self, user_email: str, user_id: str) -> bool:
        self.email_checks.append((user_email, user_id))
        if self.error is not None:
            raise self.error
        return any(
            not isinstance(row, Exception)
            and row.get("user_id") != user_id
            and str(row.get("user_email") or "").lower() == user_email.lower()
            for row in self._source(True).values()
        )

    async def backfill_email(self, user_id: str, user_email: str, *, links_any_user: bool) -> str | None:
        if self.error is not None:
            raise self.error
        if not links_any_user and await self.email_belongs_to_another_user(user_email, user_id):
            return None
        source: Final = self._source(True)
        row: Final = source.get(user_id)
        if isinstance(row, Exception):
            raise row
        if row is None:
            return None
        stored: Final = row.get("user_email") or user_email
        source[user_id] = {**row, "user_email": stored}
        return str(stored)

    async def set_role(self, user_id: str, user_role: str) -> str | None:
        if self.error is not None:
            raise self.error
        source: Final = self._source(True)
        row: Final = source.get(user_id)
        if isinstance(row, Exception):
            raise row
        if row is None:
            return None
        source[user_id] = {**row, "user_role": user_role}
        return to_json({"organization_memberships": [], **row, "user_role": user_role}).decode()

    async def insert(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        links_any_user: bool,
        user_role: str | None = None,
        max_budget: float | None = None,
        budget_duration: str | None = None,
        budget_reset_at: float | None = None,
        models: Sequence[str] | None = None,
        budget_limits: str | None = None,
        tpm_limit: int | None = None,
        rpm_limit: int | None = None,
        max_parallel_requests: int | None = None,
        user_alias: str | None = None,
        team_id: str | None = None,
        organization_id: str | None = None,
        object_permission_id: str | None = None,
        password_reset_required: bool | None = None,
        metadata: str | None = None,
        allowed_cache_controls: Sequence[str] | None = None,
        policies: Sequence[str] | None = None,
        model_max_budget: str | None = None,
    ) -> tuple[bool, str | None]:
        self.inserts.append(
            {
                "user_id": user_id,
                "sso_user_id": sso_user_id,
                "user_email": user_email,
                "links_any_user": links_any_user,
                "user_role": user_role,
                "max_budget": max_budget,
                "budget_duration": budget_duration,
                "budget_reset_at": budget_reset_at,
                "models": models,
                "budget_limits": budget_limits,
                "tpm_limit": tpm_limit,
                "rpm_limit": rpm_limit,
                "max_parallel_requests": max_parallel_requests,
                "user_alias": user_alias,
                "team_id": team_id,
                "organization_id": organization_id,
                "object_permission_id": object_permission_id,
                "password_reset_required": password_reset_required,
                "metadata": metadata,
                "allowed_cache_controls": allowed_cache_controls,
                "policies": policies,
                "model_max_budget": model_max_budget,
            }
        )
        if self.error is not None:
            raise self.error
        source: Final = self._source(True)
        existing: Final = source.get(user_id)
        if isinstance(existing, Exception):
            raise existing
        if existing is not None:
            return False, to_json({"organization_memberships": [], **existing}).decode()
        email_is_free: Final = user_email is not None and (
            links_any_user or not await self.email_belongs_to_another_user(user_email, user_id)
        )
        row: Final[Mapping[str, object]] = {
            "user_id": user_id,
            "sso_user_id": None if links_any_user else sso_user_id,
            "user_email": user_email if email_is_free else None,
            "user_role": user_role,
            "max_budget": max_budget,
            "budget_duration": budget_duration,
            "budget_reset_at": None
            if budget_reset_at is None
            else datetime.fromtimestamp(budget_reset_at, timezone.utc),
            "models": list(models or ()),
            "budget_limits": None if budget_limits is None else json.loads(budget_limits),
            "tpm_limit": tpm_limit,
            "rpm_limit": rpm_limit,
            "max_parallel_requests": max_parallel_requests,
            "user_alias": user_alias,
            "team_id": team_id,
            "organization_id": organization_id,
            "object_permission_id": object_permission_id,
            "password_reset_required": password_reset_required,
            "metadata": {} if metadata is None else json.loads(metadata),
            "allowed_cache_controls": list(allowed_cache_controls or ()),
            "policies": list(policies or ()),
            "model_max_budget": {} if model_max_budget is None else json.loads(model_max_budget),
        }
        source[user_id] = row
        return True, to_json({"organization_memberships": [], **row}).decode()


def _answer(row: Mapping[str, object] | BaseModel | Exception | None, model: type) -> str | None:
    if isinstance(row, Exception):
        raise row
    if isinstance(row, BaseModel):
        row = row.model_dump()
    return None if row is None else model.model_validate(row).model_dump_json()


def _answers_by_alias(
    rows: Mapping[str, Mapping[str, object] | BaseModel | Exception], column: str, alias: str, model: type
) -> list[str]:
    """Up to two rows whose ``column`` is ``alias``, ordered by id, as the alias stores answer."""
    matching: Final[list[str | None]] = []
    for _, row in sorted(rows.items()):
        if isinstance(row, Exception):
            raise row
        fields = row.model_dump() if isinstance(row, BaseModel) else row
        if fields.get(column) == alias:
            matching.append(_answer(row, model))
    return [answer for answer in matching[:2] if answer is not None]


@dataclass
class FakeTeamStore:
    """Team rows by id, shaped through ``LiteLLM_TeamTable``. ``during_writer_read`` runs inside every writer
    read before it answers, standing in for a request the event loop runs while that read is in flight."""

    rows: dict[str, Mapping[str, object] | BaseModel | Exception] = field(default_factory=dict)
    writer: dict[str, Mapping[str, object] | BaseModel | Exception] | None = None
    lookups: list[tuple[str, bool]] = field(default_factory=list)
    during_writer_read: Callable[[], Awaitable[None]] | None = None

    async def find_with_model_aliases(self, team_id: str, *, use_writer: bool = False) -> str | None:
        self.lookups.append((team_id, use_writer))
        if use_writer and self.during_writer_read is not None:
            await self.during_writer_read()
        source = self.writer if use_writer and self.writer is not None else self.rows
        return _answer(source.get(team_id), LiteLLM_TeamTable)

    async def find_up_to_two_by_alias(self, alias: str) -> list[str]:
        return _answers_by_alias(self.rows, "team_alias", alias, LiteLLM_TeamTable)

    async def rosters_of_organization(self, organization_id: str, *, use_writer: bool = False) -> list[str]:
        source: Final = self.writer if use_writer and self.writer is not None else self.rows
        teams: Final = [LiteLLM_TeamTable.model_validate(team) for team in source.values()]
        return [
            team.model_dump_json(include={"team_id", "members_with_roles"})
            for team in teams
            if team.organization_id == organization_id
        ]


@dataclass
class FakeTeamMembershipStore:
    """Membership rows by ``(user_id, team_id)``, shaped through ``LiteLLM_TeamMembership``.

    A member add is logged in ``adds`` as ``(user_id, team_id, budget_id)`` and ends as ``add_outcome``. An added
    member gets a row here and is appended to ``roster_before``, the roster the team holds when the add takes its
    lock, with ``roster_email`` as its email. The budget of its own it came with is kept in ``own_budgets`` as
    ``(allowed_models, budget_duration, budget_reset_at, created_by, updated_by)``."""

    rows: dict[tuple[str, str], Mapping[str, object] | BaseModel | Exception] = field(default_factory=dict)
    writer: dict[tuple[str, str], Mapping[str, object] | BaseModel | Exception] | None = None
    lookups: list[tuple[str, str, bool]] = field(default_factory=list)
    adds: list[tuple[str, str, str | None]] = field(default_factory=list)
    add_outcome: Literal["added", "already_member", "team_missing", "user_missing"] = "added"
    add_error: Exception | None = None
    own_budgets: dict[str, tuple[Sequence[str], str | None, float | None, str, str]] = field(default_factory=dict)
    roster_email: str | None = None
    roster_before: Sequence[Mapping[str, object]] = ()

    async def find_with_budget(self, user_id: str, team_id: str, *, use_writer: bool = False) -> str | None:
        self.lookups.append((user_id, team_id, use_writer))
        source = self.writer if use_writer and self.writer is not None else self.rows
        return _answer(source.get((user_id, team_id)), LiteLLM_TeamMembership)

    async def add_member(
        self,
        user_id: str,
        team_id: str,
        *,
        budget_id: str | None = None,
        own_budget: tuple[Sequence[str], str | None, float | None, str, str] | None = None,
    ) -> tuple[Literal["added", "already_member", "team_missing", "user_missing"], str | None, str | None]:
        self.adds.append((user_id, team_id, budget_id))
        if self.add_error is not None:
            raise self.add_error
        if self.add_outcome != "added":
            return self.add_outcome, None, None
        if own_budget is not None and budget_id is not None:
            self.own_budgets[budget_id] = own_budget
        source: Final = self.writer if self.writer is not None else self.rows
        row: Final = source.setdefault(
            (user_id, team_id), {"user_id": user_id, "team_id": team_id, "budget_id": budget_id}
        )
        stored_roster: Final = (
            *self.roster_before,
            {"user_id": user_id, "user_email": self.roster_email, "role": "user"},
        )
        return "added", _answer(row, LiteLLM_TeamMembership), json.dumps(stored_roster)


@dataclass
class FakeOrganizationStore:
    """Organization rows by id, shaped through ``LiteLLM_OrganizationTable``. The budget is dropped unless
    the lookup asks for it, as the store only joins it on request."""

    rows: dict[str, Mapping[str, object] | BaseModel | Exception] = field(default_factory=dict)
    writer: dict[str, Mapping[str, object] | BaseModel | Exception] | None = None
    lookups: list[tuple[str, bool]] = field(default_factory=list)

    async def find_with_optional_budget(
        self, organization_id: str, *, include_budget_table: bool = False, use_writer: bool = False
    ) -> str | None:
        self.lookups.append((organization_id, include_budget_table))
        source: Final = self.writer if use_writer and self.writer is not None else self.rows
        row = source.get(organization_id)
        if isinstance(row, Mapping) and not include_budget_table:
            row = {**row, "litellm_budget_table": None}
        return _answer(row, LiteLLM_OrganizationTable)

    async def find_up_to_two_by_alias(self, alias: str, *, use_writer: bool = False) -> list[str]:
        source: Final = self.writer if use_writer and self.writer is not None else self.rows
        rows: Final = {
            organization_id: {**row, "litellm_budget_table": None} if isinstance(row, Mapping) else row
            for organization_id, row in source.items()
        }
        return _answers_by_alias(rows, "organization_alias", alias, LiteLLM_OrganizationTable)


Row = BaseModel | BaseException


@dataclass
class RustStoreRows:
    """Rows one fake store serves, with the reader and writer sides apart like the Prisma ``db`` and
    ``writer_db`` clients."""

    reader: MutableMapping[str, Row] = field(default_factory=dict)
    writer: MutableMapping[str, Row] = field(default_factory=dict)
    lookups: list[tuple[str, bool]] = field(default_factory=list)

    def seed(self, key: str, row: Row) -> None:
        """Serve ``row`` for ``key`` on both sides."""
        self.reader[key] = row
        self.writer[key] = row

    def side(self, use_writer: bool) -> MutableMapping[str, Row]:
        return self.writer if use_writer else self.reader


@dataclass
class TagRows(RustStoreRows):
    """Tag rows, which are read from the reader only. ``batches`` logs each ``find_many_with_budgets`` call and
    ``name_listings`` each registry listing's limit; ``names_error`` makes the listing fail."""

    batches: list[tuple[str, ...]] = field(default_factory=list)
    name_listings: list[int] = field(default_factory=list)
    names_error: BaseException | None = None


def _encoded(row: Row | None) -> str | None:
    if isinstance(row, BaseException):
        raise row
    return None if row is None else row.model_dump_json()


class FakeFindStore:
    def __init__(self, rows: RustStoreRows) -> None:
        self._rows: Final = rows

    async def _find(self, key: str, *, use_writer: bool = False) -> str | None:
        self._rows.lookups.append((key, use_writer))
        return _encoded(self._rows.side(use_writer).get(key))


class FakeAccessGroupStore(FakeFindStore):
    async def find_by_access_group_id(self, access_group_id: str, *, use_writer: bool = False) -> str | None:
        return await self._find(access_group_id, use_writer=use_writer)


class FakeObjectPermissionStore(FakeFindStore):
    async def has_app_grants(self, object_permission_id: str) -> bool:
        found: Final = await self._find(object_permission_id, use_writer=False)
        return found is not None and bool(json.loads(found).get("apps"))

    async def find_by_object_permission_id(self, object_permission_id: str, *, use_writer: bool = False) -> str | None:
        found: Final = await self._find(object_permission_id, use_writer=use_writer)
        return None if found is None else json.dumps({"mcp_auth_profiles": None, **json.loads(found)})


class FakeKeyReader:
    """The Rust key repository over the fake key rows: the row shaped into the fields of ``UserAPIKeyAuth`` the way
    the repository shapes it, with no object permission nested. The repository's own shaping is tested in Rust
    against Postgres, and pinned to this one in ``tests/unit/redis/stores/test_auth_cache_key.py``."""

    def __init__(self, keys: FakeKeyStore) -> None:
        self._keys: Final = keys

    async def find(self, token: str, *, use_writer: bool = False) -> object:
        row: Final = await self._keys.find(token, use_writer=use_writer)
        if row is None:
            return None
        return UserAPIKeyAuth.model_validate(
            LiteLLM_VerificationTokenView.model_validate_json(row).model_dump(exclude_none=True)
        ).model_dump(mode="json")


class FakeProjectStore:
    def __init__(self, rows: RustStoreRows) -> None:
        self._rows: Final = rows

    async def find_with_budget(self, project_id: str) -> str | None:
        self._rows.lookups.append((project_id, False))
        return _encoded(self._rows.reader.get(project_id))


class FakeTagStore:
    def __init__(self, rows: TagRows) -> None:
        self._rows: Final = rows

    async def find_many_with_budgets(self, tag_names: Iterable[str]) -> list[str]:
        names: Final = tuple(tag_names)
        self._rows.batches.append(names)
        return [encoded for name in names if (encoded := _encoded(self._rows.reader.get(name))) is not None]

    async def find_names(self, limit: int) -> list[str]:
        self._rows.name_listings.append(limit)
        if self._rows.names_error is not None:
            raise self._rows.names_error
        return list(self._rows.reader)[:limit]


WindowKey = tuple[str, str, str]


@dataclass
class BudgetWindowSpendRows:
    """``LiteLLM_BudgetWindowSpend`` rows by ``(entity_type, entity_id, window_duration)``, reader and writer apart."""

    reader: MutableMapping[WindowKey, Row] = field(default_factory=dict)
    writer: MutableMapping[WindowKey, Row] = field(default_factory=dict)
    lookups: list[tuple[WindowKey, bool]] = field(default_factory=list)
    openings: list[tuple[WindowKey, datetime, datetime | None]] = field(default_factory=list)
    before_read: Callable[[], Awaitable[None]] | None = None
    winner: BudgetWindowSpend | None = None


class FakeBudgetWindowSpendStore:
    def __init__(self, rows: BudgetWindowSpendRows) -> None:
        self._rows: Final = rows

    async def find(
        self, entity_type: str, entity_id: str, window_duration: str, *, use_writer: bool = False
    ) -> str | None:
        key: Final = entity_type, entity_id, window_duration
        self._rows.lookups.append((key, use_writer))
        if self._rows.before_read is not None:
            await self._rows.before_read()
        rows: Final = self._rows.writer if use_writer else self._rows.reader
        return _encoded(rows.get(key))

    async def open(
        self, entity_type: str, entity_id: str, window_duration: str, start: datetime, replaces: datetime | None
    ) -> None:
        key: Final = entity_type, entity_id, window_duration
        self._rows.openings.append((key, start, replaces))
        self._rows.writer[key] = self._rows.winner or BudgetWindowSpend(window_start=start, spend=0.0)


@dataclass
class FakeSpendLogStore:
    """Window sums by (owner, owner_id); every lookup is logged as (owner, owner_id, since)."""

    totals: dict[tuple[str, str], float] = field(default_factory=dict)
    error: Exception | None = None
    lookups: list[tuple[str, str, datetime]] = field(default_factory=list)

    async def _window_spend(self, owner: str, owner_id: str, since: datetime) -> float:
        self.lookups.append((owner, owner_id, since))
        if self.error is not None:
            raise self.error
        return self.totals.get((owner, owner_id), 0.0)

    async def key_window_spend(self, api_key: str, since: datetime) -> float:
        return await self._window_spend("Key", api_key, since)

    async def team_window_spend(self, team_id: str, since: datetime) -> float:
        return await self._window_spend("Team", team_id, since)

    async def user_window_spend(self, user_id: str, since: datetime) -> float:
        return await self._window_spend("User", user_id, since)


@dataclass
class FakeKeyLookupStore:
    """The virtual keys the lookups by alias, user, team and project see, newest first."""

    keys: list[LiteLLM_VerificationToken] = field(default_factory=list)
    error: Exception | None = None

    def _matching(self, **columns: object) -> list[LiteLLM_VerificationToken]:
        if self.error is not None:
            raise self.error
        return [key for key in self.keys if all(getattr(key, name) == value for name, value in columns.items())]

    async def alias_in_use(self, key_alias: str, *, except_token: str | None = None) -> bool:
        return any(key.token != except_token for key in self._matching(key_alias=key_alias))

    async def tokens_of_user(self, user_id: str) -> list[str]:
        return [key.token for key in self._matching(user_id=user_id) if key.token is not None]

    async def count_of_project(self, project_id: str) -> int:
        return len(self._matching(project_id=project_id))

    async def limits_of_team(self, team_id: str) -> list[str]:
        return [
            key.model_dump_json(include={"token", "tpm_limit", "rpm_limit", "metadata"})
            for key in self._matching(team_id=team_id)
        ]

    async def newest_reusable_token(self, user_id: str, team_id: str | None, *, ui_session_team_id: str) -> str | None:
        return next(
            (
                key.token
                for key in self._matching(user_id=user_id, team_id=team_id, expires=None)
                if key.team_id != ui_session_team_id
                and key.blocked is not True
                and key.metadata.get("auto_registered") is not True
            ),
            None,
        )


@dataclass
class FakeKeyOwnersStore:
    """The auth prefetch's one-statement read: answers ``rows`` (a missing key reads as no row) and logs the ids
    each call asked for, in ``(user, team, membership user, organization, project)`` order."""

    rows: Mapping[str, object] = field(default_factory=dict)
    lookups: list[tuple[str | None, ...]] = field(default_factory=list)

    async def find(
        self,
        *,
        user_id: str | None,
        team_id: str | None,
        membership_user_id: str | None,
        organization_id: str | None,
        project_id: str | None,
    ) -> str:
        self.lookups.append((user_id, team_id, membership_user_id, organization_id, project_id))
        return json.dumps(
            {
                kind: self.rows.get(kind)
                for kind in ("user_row", "team_row", "membership_row", "organization_row", "project_row")
            }
        )


def proxy_model_row(
    model_id: str,
    model_name: str = "gpt-4o",
    litellm_params: object = None,
    model_info: object = None,
    created_by: str = "admin",
) -> Mapping[str, object]:
    return {
        "model_id": model_id,
        "model_name": model_name,
        "litellm_params": litellm_params if litellm_params is not None else {"model": "openai/gpt-4o"},
        "model_info": model_info,
        "blocked": False,
        "created_at": "2026-01-01T00:00:00+00:00",
        "created_by": created_by,
        "updated_at": "2026-01-01T00:00:00+00:00",
        "updated_by": created_by,
    }


@dataclass
class RustAuthStores:
    key: FakeKeyStore = field(default_factory=FakeKeyStore)
    key_lookup: FakeKeyLookupStore = field(default_factory=FakeKeyLookupStore)
    key_owners: FakeKeyOwnersStore = field(default_factory=FakeKeyOwnersStore)
    jwt_key_mapping: FakeJwtKeyMappingStore = field(default_factory=FakeJwtKeyMappingStore)
    agent_identity: FakeAgentIdentityStore = field(default_factory=FakeAgentIdentityStore)
    audit_log: FakeAuditLogStore = field(default_factory=FakeAuditLogStore)
    model_access_group: FakeModelAccessGroupStore = field(default_factory=FakeModelAccessGroupStore)
    budget: FakeBudgetStore = field(default_factory=FakeBudgetStore)
    credential: FakeCredentialStore = field(default_factory=FakeCredentialStore)
    end_user: FakeEndUserStore = field(default_factory=FakeEndUserStore)
    customer_hierarchy: FakeCustomerHierarchyStore = field(default_factory=FakeCustomerHierarchyStore)
    user: FakeUserStore = field(default_factory=FakeUserStore)
    team: FakeTeamStore = field(default_factory=FakeTeamStore)
    team_membership: FakeTeamMembershipStore = field(default_factory=FakeTeamMembershipStore)
    organization: FakeOrganizationStore = field(default_factory=FakeOrganizationStore)
    project: RustStoreRows = field(default_factory=RustStoreRows)
    proxy_model: FakeProxyModelStore = field(default_factory=FakeProxyModelStore)
    tag: TagRows = field(default_factory=TagRows)
    access_group: RustStoreRows = field(default_factory=RustStoreRows)
    object_permission: RustStoreRows = field(default_factory=RustStoreRows)
    spend_log: FakeSpendLogStore = field(default_factory=FakeSpendLogStore)
    budget_window_spend: BudgetWindowSpendRows = field(default_factory=BudgetWindowSpendRows)

    def by_kind(self) -> Mapping[Callable[..., object], object]:
        return {
            RustKeyRepository: FakeKeyReader(self.key),
            RustKeyLookupRepository: self.key_lookup,
            RustKeyOwnersRepository: self.key_owners,
            RustJwtKeyMappingRepository: self.jwt_key_mapping,
            RustAgentIdentityRepository: self.agent_identity,
            RustAuditLogRepository: self.audit_log,
            RustModelAccessGroupRepository: self.model_access_group,
            RustBudgetRepository: self.budget,
            RustCredentialRepository: self.credential,
            RustEndUserRepository: self.end_user,
            RustCustomerHierarchyRepository: self.customer_hierarchy,
            RustUserRepository: self.user,
            RustTeamRepository: self.team,
            RustTeamMembershipRepository: self.team_membership,
            RustOrganizationRepository: self.organization,
            RustProjectRepository: FakeProjectStore(self.project),
            RustProxyModelRepository: self.proxy_model,
            RustTagRepository: FakeTagStore(self.tag),
            RustAccessGroupRepository: FakeAccessGroupStore(self.access_group),
            RustObjectPermissionRepository: FakeObjectPermissionStore(self.object_permission),
            RustSpendLogRepository: self.spend_log,
            RustBudgetWindowSpendRepository: FakeBudgetWindowSpendStore(self.budget_window_spend),
        }


def install_rust_auth_stores(monkeypatch: pytest.MonkeyPatch, stores: RustAuthStores | None = None) -> RustAuthStores:
    """Answers `rust_database.repository` with these fakes; a kind with no fake answers None, so "No db connected" still fires."""
    installed = stores or RustAuthStores()
    monkeypatch.setattr(rust_database, "repository", lambda kind: installed.by_kind().get(kind))
    return installed


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


@pytest.fixture(autouse=True)
def audit_log_store(monkeypatch: pytest.MonkeyPatch) -> FakeAuditLogStore:
    """Audit log rows are inserted through the Rust repository, which unit tests have no database for. This store
    takes them in every test, on top of whatever else answers ``rust_database.repository``."""
    store: Final = FakeAuditLogStore()
    answer: Final = rust_database.repository
    monkeypatch.setattr(
        rust_database, "repository", lambda kind: store if kind is RustAuditLogRepository else answer(kind)
    )
    return store
