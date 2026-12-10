"""Decides, once per MCP listing, whether the caller's cached policy still matches the database.

One query on the writer hashes every row the caller's MCP access depends on. While the hash equals the one
recorded after the last completed listing, the cache is trusted, and every cached auth read is vetted against
the payload hash the writer-backed listing wrote. Anything else reads policy from the database.
"""

import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from litellm._logging import verbose_logger
from litellm.models.mcp_policy import PolicySubject, ReachableObjects
from litellm.proxy.common_utils.strict_cache_refill import release_strict_cache_refill, require_strict_cache_refill
from litellm.proxy.common_utils.user_api_key_cache import (
    CacheAudit,
    UserApiKeyCache,
    cache_audit,
    get_management_object_ttl,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.repositories.mcp_policy_repository import MCPPolicyRepository

if TYPE_CHECKING:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import PrismaClient

_MARK_CAPACITY: Final = 4096
_MARK_TTL_FRACTION: Final = 0.5
_EMPTY_HASHES: Final[Mapping[str, bytes]] = MappingProxyType({})
_VOLATILE_CACHE_FIELDS: Final = frozenset(
    {
        "spend",
        "total_spend",
        "model_spend",
        "budget_reset_at",
        "updated_at",
        "last_active",
        "last_rotation_at",
        "last_breach_check_at",
        "password",
        "password_reset_required",
    }
)


def _strip_volatile(payload: object) -> object:
    if not isinstance(payload, Mapping):
        return payload
    entries: Final[Mapping[object, object]] = payload  # pyright: ignore[reportUnknownVariableType]  # isinstance narrows to Mapping[Unknown, Unknown]
    return {key: value for key, value in entries.items() if key not in _VOLATILE_CACHE_FIELDS}


def _payload_digest(payload: object) -> bytes:
    encoded: Final = json.dumps(_strip_volatile(payload), sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).digest()


class _PolicyCacheAudit:
    """Vets cached auth reads against payload hashes written by a writer-backed listing."""

    def __init__(self, expected: Mapping[str, bytes] = _EMPTY_HASHES, *, is_active: Callable[[], bool]) -> None:
        self._expected: Final = expected
        self._is_active: Final = is_active
        self._written: Final[dict[str, bytes]] = {}  # mutable-ok: accumulates hashes written during one listing

    def wrote(self, wire_key: str, payload: object) -> None:
        if not self._is_active():
            return
        self._written[wire_key] = _payload_digest(payload)

    def serves(self, wire_key: str, payload: object) -> bool:
        if not self._is_active():
            return True
        expected: Final = self._written.get(wire_key) if wire_key in self._written else self._expected.get(wire_key)
        return expected is not None and expected == _payload_digest(payload)

    def snapshot(self) -> Mapping[str, bytes]:
        return MappingProxyType(dict(self._written))


def policy_subject_for(auth: "UserAPIKeyAuth", *, keyless_user: bool, virtual_key: bool) -> PolicySubject | None:
    """The subject to validate for this caller, or None when its policy has inputs the hash cannot describe."""
    if any((auth.project_id, auth.agent_id, auth.end_user_id, auth.mcp_toolset_id)):
        return None
    if keyless_user:
        return PolicySubject(user_id=auth.user_id, pinned_team_id=auth.team_id, pinned_org_id=auth.org_id)
    if virtual_key:
        return PolicySubject(key_hash=auth.api_key)
    return None


def cached_policy_keys(subject: PolicySubject, reachable: ReachableObjects) -> tuple[str, ...]:
    """The cache keys auth reads this subject's policy from; a reload refills the rows that still exist and cannot remove the rest."""
    user_id: Final = reachable.user_id or subject.user_id
    return (
        *((AuthObject.virtual_key(subject.key_hash).key,) if subject.key_hash is not None else ()),
        *(
            (AuthObject.user(user_id).key, AuthObject.user_object_permission(user_id).key)
            if user_id is not None
            else ()
        ),
        *(AuthObject.team(team_id).key for team_id in reachable.team_ids),
        *(AuthObject.team_membership(team_id, user_id).key for team_id in reachable.team_ids if user_id is not None),
        *(
            AuthObject.team_membership_reservation(user_id, team_id).key
            for team_id in reachable.team_ids
            if user_id is not None
        ),
        *(AuthObject.org(org_id).key for org_id in reachable.organization_ids),
        *(AuthObject.org_with_budget(org_id).key for org_id in reachable.organization_ids),
        *(AuthObject.org_with_budget_last_known(org_id).key for org_id in reachable.organization_ids),
        *((AuthObject.project(reachable.project_id).key,) if reachable.project_id is not None else ()),
        *(AuthObject.object_permission(permission_id).key for permission_id in reachable.permission_ids),
        *(AuthObject.access_group(group_id).key for group_id in reachable.access_group_ids),
    )


class ValidatedPolicyMarks:
    """Per process, the digest and writer-recorded payload hashes each subject's policy was validated against."""

    def __init__(self, capacity: int = _MARK_CAPACITY, clock: Callable[[], float] = time.monotonic) -> None:
        self._capacity: Final = capacity
        self._clock: Final = clock
        self._marks: Final[  # mutable-ok: bounded LRU
            OrderedDict[str, tuple[str, float, Mapping[str, bytes]]]
        ] = OrderedDict()

    def verified_hashes(self, subject: PolicySubject, digest: str, max_age: float) -> Mapping[str, bytes] | None:
        mark: Final = self._marks.get(subject.mark)
        if mark is None or mark[0] != digest or self._clock() - mark[1] >= max_age:
            return None
        self._marks.move_to_end(subject.mark)
        return mark[2]

    def record(self, subject: PolicySubject, digest: str, payload_hashes: Mapping[str, bytes] = _EMPTY_HASHES) -> None:
        self._marks[subject.mark] = (digest, self._clock(), payload_hashes)
        self._marks.move_to_end(subject.mark)
        while len(self._marks) > self._capacity:
            self._marks.popitem(last=False)


validated_policy_marks: Final = ValidatedPolicyMarks()


@dataclass(slots=True)
class RequestFreshness:
    """One listing: the digest and cache audit active for it. Live only inside ``validated_listing``,
    because a stateful MCP session's handler task inherits its first request's context."""

    staged: tuple[ValidatedPolicyMarks, PolicySubject, str, "PrismaClient", _PolicyCacheAudit] | None = None
    strict_token: Token[bool] | None = None
    audit_token: Token[CacheAudit | None] | None = None
    active: bool = True

    def _activate(self, audit: _PolicyCacheAudit) -> None:
        if self.strict_token is None:
            self.strict_token = require_strict_cache_refill()
        if self.audit_token is not None:
            cache_audit.reset(self.audit_token)
        self.audit_token = cache_audit.set(audit)

    def _is_active(self) -> bool:
        return self.active

    def trust_cache(self, payload_hashes: Mapping[str, bytes]) -> None:
        self._activate(_PolicyCacheAudit(expected=payload_hashes, is_active=self._is_active))

    def record_writes(self) -> _PolicyCacheAudit:
        audit: Final = _PolicyCacheAudit(is_active=self._is_active)
        self._activate(audit)
        return audit

    async def commit(self) -> None:
        """Record the staged digest and payload hashes only if the policy still hashes to the same digest."""
        if self.staged is None:
            return
        marks, subject, digest, prisma_client, audit = self.staged
        self.staged = None
        try:
            confirmed: Final = await MCPPolicyRepository(prisma_client).get_fingerprint(subject)
        except Exception as e:  # noqa: BLE001  # an unconfirmed digest is simply not recorded
            verbose_logger.warning("MCP policy fingerprint could not be confirmed after the listing: %s", e)
            return
        if confirmed.digest == digest:
            marks.record(subject, digest, audit.snapshot())

    def end(self) -> None:
        self.active = False
        if self.audit_token is not None:
            cache_audit.reset(self.audit_token)
            self.audit_token = None
        if self.strict_token is not None:
            release_strict_cache_refill(self.strict_token)
            self.strict_token = None


_current_listing: Final[ContextVar[RequestFreshness | None]] = ContextVar("mcp_current_listing", default=None)


def current_listing() -> RequestFreshness | None:
    listing: Final = _current_listing.get()
    return listing if listing is not None and listing.active else None


def recording_writer_refill() -> bool:
    """True only while the current active listing is recording a writer-backed refill after evicting cache keys."""
    listing: Final = current_listing()
    return listing is not None and listing.staged is not None


@asynccontextmanager
async def validated_listing() -> AsyncGenerator[RequestFreshness]:
    """One listing's scope. The digest it validated is recorded only when the listing completes."""
    listing: Final = RequestFreshness()
    token: Final = _current_listing.set(listing)
    try:
        yield listing
        await listing.commit()
    finally:
        listing.end()
        _current_listing.reset(token)


async def cached_policy_is_current(
    subject: PolicySubject | None,
    *,
    prisma_client: "PrismaClient | None",
    cache: UserApiKeyCache,
    marks: ValidatedPolicyMarks,
) -> bool:
    """True only when the subject's policy hash equals the one recorded by the last completed listing.

    A changed hash evicts the caller's cached entries, records the payload hashes the writer-backed reload
    writes, and stages the digest to record once the listing completes. Every failure answers False, so
    the policy is read from the database as it was before this check.
    """
    listing: Final = current_listing()
    if subject is None or listing is None or prisma_client is None:
        return False
    try:
        fingerprint: Final = await MCPPolicyRepository(prisma_client).get_fingerprint(subject)
    except Exception as e:  # noqa: BLE001  # an unreadable fingerprint must read policy from the database, not fail the request
        verbose_logger.warning("MCP policy fingerprint unavailable, reading policy from the database: %s", e)
        return False
    if fingerprint.uses_toolsets or (subject.key_hash is not None and not fingerprint.key_found):
        return False
    verified: Final = marks.verified_hashes(
        subject, fingerprint.digest, get_management_object_ttl(cache) * _MARK_TTL_FRACTION
    )
    if verified is not None:
        listing.trust_cache(verified)
        return True
    try:
        await cache.async_delete_cache_keys(cached_policy_keys(subject, fingerprint.reachable))
    except Exception as e:  # noqa: BLE001  # the forced reload still refills rows that exist; only deleted rows rely on this eviction
        verbose_logger.warning("MCP cached policy eviction failed: %s", e)
        return False
    audit: Final = listing.record_writes()
    listing.staged = (marks, subject, fingerprint.digest, prisma_client, audit)
    return False
