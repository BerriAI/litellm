import asyncio
import base64
import json
import math
import re
import sys
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from types import MappingProxyType, SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal, Optional
from unittest.mock import AsyncMock, MagicMock, patch

if TYPE_CHECKING:
    from litellm.router import Router


from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from fastapi import Request, status
from prisma.errors import DataError

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.caching.redis_cache import RedisCache
from litellm.constants import (
    DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL,
    END_USER_RESTRICTED_REGISTRY_MAX_SIZE,
    LITELLM_PROXY_MASTER_KEY_ALIAS,
    PROXY_DB_LOOKUP_DEADLINE_SECONDS,
    PROXY_DB_LOOKUP_MAX_CONCURRENCY,
    REGISTRY_ERROR_NEGATIVE_CACHE_TTL,
    TAG_REGISTRY_MAX_SIZE,
)
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.llms.base_llm.managed_resources.utils import encode_unified_id, generate_unified_id_string
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    CallInfo,
    LiteLLM_BudgetTable,
    LiteLLM_EndUserTable,
    Litellm_EntityType,
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TagTable,
    LiteLLM_TeamMembership,
    LiteLLM_TeamTable,
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    LiteLLM_VerificationTokenView,
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
    WebhookEvent,
)
from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling, CeilingResolver
from litellm.types.agents import AgentCaller
from litellm.proxy.auth import auth_checks
from litellm.repositories import rust_database
from litellm.rust_bridge._rust import (
    RustDatabaseFailure,
    RustJwtKeyMappingRepository,
    RustObjectPermissionRepository,
    RustTagRepository,
    RustTeamMembershipRepository,
    RustTeamRepository,
)
from litellm.proxy.auth.auth_checks import (
    LITELLM_SESSION_TOKEN_PREFIX,
    CallerTeamLoader,
    CallerUserLoader,
    ExperimentalUIJWTToken,
    _cache_management_object,
    _can_object_call_vector_stores,
    _check_agent_access_group_model_access,
    _check_agent_caller_model_access,
    _check_team_member_budget,
    _get_team_db_check,
    _log_budget_lookup_failure,
    _tag_max_budget_check,
    agent_model_grants,
    can_object_call_model,
    check_end_user_budget,
    common_checks,
    load_key_object,
    get_key_object,
    get_user_object,
    read_email_verified,
    invalidate_team_member_spend_state,
    personal_key_owner_teams_with_status,
    request_skips_budget_checks,
    route_skips_budget_checks,
    team_max_budget_alert_check,
    team_max_budget_alert_emails_error,
    team_max_budget_check,
    team_member_max_budget_alert_check,
    vector_store_access_check,
    virtual_key_max_budget_alert_check,
    virtual_key_max_budget_check,
    virtual_key_soft_budget_check,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import pass_through_key
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_bearer_token, encrypt_value_helper
from litellm.proxy.common_utils.timezone_utils import get_budget_reset_time
from litellm.proxy.common_utils.user_api_key_cache import (
    END_USER_RESTRICTED_REGISTRY_OVERFLOW_SENTINEL,
    MODEL_ACCESS_GROUP_REGISTRY_OVERFLOW_SENTINEL,
    TAG_REGISTRY_OVERFLOW_SENTINEL,
    UserApiKeyCache,
)
from litellm.redis.stores.auth_cache import AuthObject
from litellm.utils import get_utc_datetime
from litellm.vector_stores.vector_store_registry import VectorStoreRegistry
from litellm.types.proxy.auth.auth_checks import UserNotFoundError
from litellm.types.passthrough_endpoints.pass_through_endpoints import LITELLM_PASS_THROUGH_ENDPOINT_MARKER
from tests._master_key import MASTER_KEY
from tests._support.clock_loops import AutojumpClockLoop
from pydantic import BaseModel
from pydantic_core import to_json
from typing_extensions import ReadOnly, TypedDict

from tests.unit.proxy.auth._user_table import UserTable, prisma_over, user_row
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper
from litellm.proxy.utils import ProxyLogging
from tests.unit.proxy.rust_auth_stores import FakeBudgetStore, FakeEndUserStore, FakeUserStore
from litellm.redis.stores.connection import connect
from litellm.redis.stores.spend_counters import SpendCounterStore
from tests.unit.redis.stores.auth_cache_double import FakeAuthCache, shared_cache
from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters
from tests.unit.proxy.rust_auth_stores import (
    FakeKeyStore,
    FakeModelAccessGroupStore,
    FakeOrganizationStore,
    FakeTeamStore,
    GroupBudget,
    RustAuthStores,
    install_rust_auth_stores,
    native_database_failure,
)


@pytest.fixture
def rust_auth_stores(monkeypatch: pytest.MonkeyPatch) -> RustAuthStores:
    return install_rust_auth_stores(monkeypatch)


def _rendered_log_message(call):
    message = str(call.args[0])
    values = call.args[1:]
    return message % values if values else message


def _prisma_row(row: object) -> Mapping[str, object]:
    return row.model_dump() if isinstance(row, BaseModel) else row.dict()  # pyright: ignore[reportAttributeAccessIssue]


class _PrismaEndUserStore(FakeEndUserStore):
    """The end user store answering from a test's Prisma double, so its call assertions keep holding."""

    def __init__(self, prisma: MagicMock) -> None:
        super().__init__()
        self._prisma: Final = prisma

    async def find_with_budget_and_object_permission(self, end_user_id: str) -> str | None:
        self.lookups.append(end_user_id)
        row: Final = await self._prisma.db.litellm_endusertable.find_unique(where={"user_id": end_user_id})
        return None if row is None else to_json(_prisma_row(row)).decode()

    async def find_restricted_ids(self, limit: int) -> list[str]:
        rows: Final = await self._prisma.db.litellm_endusertable.find_many(take=limit)
        return [row.user_id for row in rows]


class _PrismaBudgetStore(FakeBudgetStore):
    def __init__(self, prisma: MagicMock) -> None:
        super().__init__()
        self._prisma: Final = prisma

    async def find_end_user_default_budget(self, budget_id: str) -> str | None:
        self.lookups.append(budget_id)
        row: Final = await self._prisma.db.litellm_budgettable.find_unique(where={"budget_id": budget_id})
        return None if row is None else to_json(_prisma_row(row)).decode()


class _PrismaUserStore(FakeUserStore):
    """The user store answering from a test's Prisma double: the row by id, the email-in-use probe and the
    null-email backfill, each through the table calls the test configured."""

    def __init__(self, prisma: MagicMock) -> None:
        super().__init__()
        self._prisma: Final = prisma

    def _users(self, writer: bool) -> MagicMock:
        writer_table: Final = self._prisma.writer_db.litellm_usertable
        return (
            writer_table
            if writer and isinstance(writer_table.find_unique, AsyncMock)
            else self._prisma.db.litellm_usertable
        )

    async def resolve(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        email_verified: bool | None = None,
        links_any_user: bool,
        use_writer: bool = False,
    ) -> str | None:
        self.sign_ins.append(({"user_id": user_id, "sso_user_id": sso_user_id, "user_email": user_email}, use_writer))
        row: Final = await self._users(use_writer).find_unique(
            where={"user_id": user_id}, include={"organization_memberships": True}
        )
        return None if row is None else to_json({"organization_memberships": [], **_prisma_row(row)}).decode()

    async def email_belongs_to_another_user(self, user_email: str, user_id: str) -> bool:
        self.email_checks.append((user_email, user_id))
        other: Final = await self._prisma.db.litellm_usertable.find_first(
            where={"user_email": {"equals": user_email, "mode": "insensitive"}, "user_id": {"not": user_id}}
        )
        return other is not None

    async def backfill_email(self, user_id: str, user_email: str, *, links_any_user: bool) -> str | None:
        if not links_any_user and await self.email_belongs_to_another_user(user_email, user_id):
            return None
        users: Final = self._users(True)
        writes: Final = users if isinstance(users.update_many, AsyncMock) else self._prisma.db.litellm_usertable
        await writes.update_many(where={"user_id": user_id, "user_email": None}, data={"user_email": user_email})
        row: Final = await users.find_unique(where={"user_id": user_id})
        return None if row is None else row.user_email


def _rust_stores_over_prisma(stores: RustAuthStores, prisma: MagicMock) -> None:
    stores.end_user = _PrismaEndUserStore(prisma)
    stores.budget = _PrismaBudgetStore(prisma)
    stores.user = _PrismaUserStore(prisma)


@pytest.fixture(autouse=True)
def set_salt_key(monkeypatch):
    """Automatically set LITELLM_SALT_KEY for all tests"""
    monkeypatch.setenv("LITELLM_SALT_KEY", MASTER_KEY)


@pytest.fixture
def valid_sso_user_defined_values():
    return LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
        models=["gpt-3.5-turbo"],
        max_budget=100.0,
    )


@pytest.fixture
def invalid_sso_user_defined_values():
    return LiteLLM_UserTable(
        user_id="test_user",
        user_email="test@example.com",
        user_role=None,  # Missing user role
        models=["gpt-3.5-turbo"],
        max_budget=100.0,
    )


def test_get_experimental_ui_login_jwt_auth_token_valid(valid_sso_user_defined_values):
    """Test generating JWT token with valid user role"""
    token = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(valid_sso_user_defined_values)

    # Decrypt and verify token contents
    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    # Check that decrypted_token is not None before using json.loads
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    assert token_data["user_id"] == "test_user"
    assert token_data["user_role"] == LitellmUserRoles.PROXY_ADMIN.value
    assert token_data["models"] == ["gpt-3.5-turbo"]
    assert token_data["max_budget"] == litellm.max_ui_session_budget

    # Verify expiration time is set and valid (Experimental UI uses fixed 10-min expiry)
    assert "expires" in token_data
    expires = datetime.fromisoformat(token_data["expires"].replace("Z", "+00:00"))
    now = get_utc_datetime()
    # Allow 2 second buffer for test execution timing
    assert expires > now
    assert expires <= now + timedelta(minutes=10, seconds=2)


def test_get_cli_jwt_auth_token_includes_team_alias(valid_sso_user_defined_values):
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        valid_sso_user_defined_values,
        team_id="team-123",
        team_alias="test-team",
    )

    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    assert token_data["team_id"] == "team-123"
    assert token_data["team_alias"] == "test-team"


def test_get_cli_jwt_auth_token_carries_team_grants_not_user_allowlist(
    valid_sso_user_defined_values,
):
    """A team-bound `lite login` session token must snapshot the team's grants.

    Without team_models the /v1/models bail-out (`not key_models and not team_models`)
    treats the session as unrestricted and lists the whole proxy; without
    team_model_aliases a team alias never resolves on /chat/completions. The user's
    personal allowlist must stay out of the key `models` slot, since a team-bound
    credential is governed by the team grant, not by a per-user list.
    """
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        valid_sso_user_defined_values,
        team_id="team-123",
        team_alias="test-team",
        team_models=("claude-sonnet-4-5", "gpt-4.1"),
        team_model_aliases={"team-fast": "gpt-4.1-mini"},
    )

    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    assert token_data["team_id"] == "team-123"
    assert token_data["team_models"] == ["claude-sonnet-4-5", "gpt-4.1"]
    assert token_data["team_model_aliases"] == {"team-fast": "gpt-4.1-mini"}
    assert valid_sso_user_defined_values.models == ["gpt-3.5-turbo"]
    assert token_data["models"] == []


def test_get_cli_jwt_auth_token_keeps_user_allowlist_when_no_team(
    valid_sso_user_defined_values,
):
    """A session token with no team bound still carries the user's own allowlist."""
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values)

    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    assert token_data.get("team_id") is None
    assert token_data["models"] == ["gpt-3.5-turbo"]
    assert token_data["team_models"] == []


def test_get_experimental_ui_login_jwt_auth_token_uses_10_min_expiry(
    valid_sso_user_defined_values,
):
    """Test that Experimental UI token uses fixed 10-minute expiry (does not use LITELLM_UI_SESSION_DURATION)."""
    token = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(valid_sso_user_defined_values)
    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)
    expires = datetime.fromisoformat(token_data["expires"].replace("Z", "+00:00"))
    now = get_utc_datetime()
    # Should expire in ~10 minutes (allow 2 second buffer)
    assert expires > now + timedelta(minutes=9)
    assert expires <= now + timedelta(minutes=10, seconds=2)


def test_experimental_ui_token_ignores_litellm_ui_session_duration(
    valid_sso_user_defined_values,
):
    """Regression test: LITELLM_UI_SESSION_DURATION must NOT affect Experimental UI token expiry.
    Experimental UI intentionally uses fixed 10-min expiry. If this test fails, the constant
    was incorrectly wired to the experimental flow."""
    # Default LITELLM_UI_SESSION_DURATION is "24h" - token must still expire in ~10 min
    token = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(valid_sso_user_defined_values)
    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)
    expires = datetime.fromisoformat(token_data["expires"].replace("Z", "+00:00"))
    now = get_utc_datetime()
    # Must be ~10 min, NOT 24h. If LITELLM_UI_SESSION_DURATION were incorrectly used, this would fail.
    assert expires <= now + timedelta(minutes=11), (
        "Experimental UI must use 10-min expiry, not LITELLM_UI_SESSION_DURATION"
    )


def test_get_experimental_ui_login_jwt_auth_token_invalid(
    invalid_sso_user_defined_values,
):
    """Test generating JWT token with missing user role"""
    with pytest.raises(Exception, match="User role is required for experimental UI login") as exc_info:
        ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(invalid_sso_user_defined_values)

    assert str(exc_info.value) == "User role is required for experimental UI login"


def test_get_key_object_from_ui_hash_key_valid(valid_sso_user_defined_values, monkeypatch):
    """Test getting key object from valid UI hash key"""
    monkeypatch.setenv("EXPERIMENTAL_UI_LOGIN", "True")
    # Generate a valid token
    token = ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(valid_sso_user_defined_values)

    # Get key object
    key_object = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(token)

    assert key_object is not None
    assert key_object.user_id == "test_user"
    assert key_object.user_role == LitellmUserRoles.PROXY_ADMIN
    assert key_object.models == ["gpt-3.5-turbo"]
    assert key_object.max_budget == litellm.max_ui_session_budget


@pytest.mark.parametrize("encryption_algorithm", ["xsalsa20-poly1305", "aes-256-gcm"])
def test_get_key_object_from_ui_hash_key_accepts_only_minted_session_tokens(
    valid_sso_user_defined_values, monkeypatch, encryption_algorithm
):
    monkeypatch.setattr(proxy_server, "general_settings", {"encryption_algorithm": encryption_algorithm})
    session_token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values)
    stored_value = encrypt_value_helper(json.dumps({"user_role": LitellmUserRoles.PROXY_ADMIN.value}))

    key_object = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(session_token)
    assert key_object is not None
    assert key_object.user_role == LitellmUserRoles.PROXY_ADMIN
    reshaped = LITELLM_SESSION_TOKEN_PREFIX + stored_value.removeprefix("v2:gcm:").rstrip("=")
    for candidate in (stored_value, reshaped):
        assert ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(candidate) is None


def test_session_tokens_are_header_safe_and_never_look_like_virtual_keys(valid_sso_user_defined_values):
    for token in (
        ExperimentalUIJWTToken.get_experimental_ui_login_jwt_auth_token(valid_sso_user_defined_values),
        ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values),
    ):
        assert re.fullmatch(r"litellm_login_[A-Za-z0-9_-]+", token), token
        assert ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(token) is not None


def _configured_langfuse_pass_through() -> None:
    return None


setattr(_configured_langfuse_pass_through, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)


@pytest.mark.asyncio
async def test_session_token_survives_langfuse_basic_auth_parsing(valid_sso_user_defined_values):
    session_token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values)
    basic_credentials = base64.b64encode(f"{session_token}:sk-lf-secret".encode()).decode()
    request = MagicMock()
    request.headers = {}
    request.scope = {"type": "http", "endpoint": _configured_langfuse_pass_through}

    api_key = pass_through_key(
        request,
        "/api/public/ingestion",
        [{"path": "/api/public/ingestion", "target": "https://example.com", "custom_auth_parser": "langfuse"}],
        f"Basic {basic_credentials}",
    )

    assert api_key == session_token
    assert ExperimentalUIJWTToken.get_key_object_from_ui_hash_key(session_token) is not None


def test_get_key_object_from_ui_hash_key_invalid():
    """Test getting key object from invalid UI hash key"""
    # Test with invalid token
    key_object = ExperimentalUIJWTToken.get_key_object_from_ui_hash_key("invalid_token")
    assert key_object is None


@pytest.mark.parametrize(
    "object_type,expected_error_type",
    [
        ("key", ProxyErrorTypes.key_model_access_denied),
        ("team", ProxyErrorTypes.team_model_access_denied),
        ("user", ProxyErrorTypes.user_model_access_denied),
        ("org", ProxyErrorTypes.org_model_access_denied),
        ("project", ProxyErrorTypes.project_model_access_denied),
    ],
)
def test_can_object_call_model_denials_return_forbidden(object_type, expected_error_type):
    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="restricted-model",
            llm_router=None,
            models=["allowed-model"],
            object_type=object_type,
        )

    assert exc_info.value.type == expected_error_type
    assert int(exc_info.value.code) == status.HTTP_403_FORBIDDEN


@pytest.mark.asyncio
async def test_can_user_call_model_no_default_models_returns_forbidden():
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_user_call_model

    user_object = LiteLLM_UserTable(
        user_id="test-user",
        models=[SpecialModelNames.no_default_models.value],
    )

    with pytest.raises(ProxyException) as exc_info:
        await can_user_call_model(
            model="restricted-model",
            llm_router=None,
            user_object=user_object,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied
    assert int(exc_info.value.code) == status.HTTP_403_FORBIDDEN


@pytest.mark.asyncio
async def test_can_key_call_model_all_team_models_uses_team_allowlist():
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_key_call_model

    valid_token = UserAPIKeyAuth(
        api_key="sk-team-key",
        team_id="team-123",
        models=[SpecialModelNames.all_team_models.value],
        team_models=["openai/openai/gpt-5.5-batch"],
    )

    assert (
        await can_key_call_model(
            model="openai/openai/gpt-5.5-batch",
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )
        is True
    )

    with pytest.raises(ProxyException) as exc_info:
        await can_key_call_model(
            model="gpt-4o",
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_can_key_call_model_all_team_models_empty_team_models_is_unrestricted():
    """Team-bound key with empty team_models expands to [] -> unrestricted (same as get_key_models)."""
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_key_call_model

    valid_token = UserAPIKeyAuth(
        api_key="sk-team-key",
        team_id="team-123",
        models=[SpecialModelNames.all_team_models.value],
        team_models=[],
    )

    assert (
        await can_key_call_model(
            model="any-model",
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )
        is True
    )


@pytest.mark.asyncio
async def test_can_key_call_model_all_team_models_no_team_id_is_unrestricted():
    """A teamless key with all-team-models inherits the full proxy model list
    (empty resolved list = unrestricted access), the same as leaving the models
    field empty. This test will fail if someone re-introduces a teamless denial."""
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_key_call_model

    valid_token = UserAPIKeyAuth(
        api_key="sk-orphan-key",
        models=[SpecialModelNames.all_team_models.value],
        team_models=[],
    )

    assert (
        await can_key_call_model(
            model="gpt-4o",
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )
        is True
    )


def test_resolve_key_models_teamless_all_team_models_returns_empty():
    """_resolve_key_models_for_auth_check must return [] for a teamless key
    with all-team-models, making it equivalent to an unscoped key (unrestricted
    access). Fails if someone returns the sentinel list for teamless keys."""
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import _resolve_key_models_for_auth_check

    valid_token = UserAPIKeyAuth(
        api_key="sk-orphan",
        models=[SpecialModelNames.all_team_models.value],
        team_models=[],
    )

    result = _resolve_key_models_for_auth_check(valid_token)
    assert result == [], "teamless all-team-models must resolve to [] (unrestricted)"


@pytest.mark.asyncio
async def test_enforce_key_access_teamless_all_team_models_passes():
    """_enforce_key_and_fallback_model_access must not deny a teamless key with
    all-team-models. The inference path skips the key-level model check when
    the sentinel is present, regardless of team_id. Fails if someone adds a
    team_id guard to the pass branch."""
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    valid_token = UserAPIKeyAuth(
        api_key="sk-orphan",
        models=[SpecialModelNames.all_team_models.value],
        team_models=[],
    )

    await enforce_key_and_fallback_model_access(
        valid_token=valid_token,
        request_data={"model": "gpt-4o"},
        route="/chat/completions",
        request=None,
        llm_model_list=None,
        llm_router=None,
    )


@pytest.mark.asyncio
async def test_can_key_call_resolved_model_teamless_all_team_models_passes():
    """can_key_call_resolved_model must skip the key model check for a teamless
    key with all-team-models. Fails if someone adds a team_id guard to the
    skip_key_model_check condition."""
    from unittest.mock import AsyncMock, patch

    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model

    valid_token = UserAPIKeyAuth(
        api_key="sk-orphan",
        models=[SpecialModelNames.all_team_models.value],
        team_models=[],
    )

    with patch("litellm.proxy.auth.auth_checks.can_key_call_model", new_callable=AsyncMock) as mock_call:
        with patch("litellm.proxy.proxy_server.prisma_client", None):
            with patch("litellm.proxy.proxy_server.proxy_logging_obj", None):
                with patch("litellm.proxy.proxy_server.user_api_key_cache", None):
                    await can_key_call_resolved_model(
                        model="gpt-4o",
                        llm_model_list=None,
                        valid_token=valid_token,
                        llm_router=None,
                    )
        mock_call.assert_not_awaited()


_LEGACY_KEY_CONFIG: Final = {"model_list": [{"model_name": "gpt-4o-mini", "litellm_params": {"model": "gpt-4o-mini"}}]}


async def _check_key_model_gate(
    monkeypatch: pytest.MonkeyPatch, gate: str, token: UserAPIKeyAuth, request_data: dict[str, object]
) -> None:
    from litellm import Router
    from litellm.proxy.auth.auth_checks import can_key_call_resolved_model
    from litellm.proxy.auth.user_api_key_auth import enforce_key_and_fallback_model_access

    router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}", "api_key": "test-key"}}
            for name in ("gpt-4o", "gpt-4o-mini")
        ]
    )
    if gate == "resolved model":
        monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", None)
        await can_key_call_resolved_model(
            model=str(request_data["model"]), llm_model_list=None, valid_token=token, llm_router=router
        )
        return
    await enforce_key_and_fallback_model_access(
        valid_token=token,
        request_data=request_data,
        route="/chat/completions",
        request=None,
        llm_model_list=None,
        llm_router=router,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("config", [{}, _LEGACY_KEY_CONFIG], ids=["no config", "legacy config"])
@pytest.mark.parametrize(
    "gate, key_models, request_data, allowed",
    [
        pytest.param("request", ["gpt-4o"], {"model": "gpt-4o"}, True, id="listed model"),
        pytest.param("request", ["gpt-4o"], {"model": "gpt-4o-mini"}, False, id="unlisted model"),
        pytest.param(
            "request", ["gpt-4o"], {"model": "gpt-4o", "fallbacks": ["gpt-4o-mini"]}, False, id="unlisted fallback"
        ),
        pytest.param("request", [], {"model": "gpt-4o-mini"}, True, id="no model list"),
        pytest.param("resolved model", ["gpt-4o"], {"model": "gpt-4o"}, True, id="resolved listed model"),
        pytest.param("resolved model", ["gpt-4o"], {"model": "gpt-4o-mini"}, False, id="resolved unlisted model"),
        pytest.param("resolved model", [], {"model": "gpt-4o-mini"}, True, id="resolved with no model list"),
    ],
)
async def test_key_model_list_is_enforced_whatever_config_the_key_stores(
    monkeypatch: pytest.MonkeyPatch,
    config: dict[str, object],
    gate: str,
    key_models: list[str],
    request_data: dict[str, object],
    allowed: bool,
) -> None:
    token: Final = UserAPIKeyAuth(api_key="test-key", models=key_models, config=config)

    if allowed:
        await _check_key_model_gate(monkeypatch, gate, token, request_data)
        return
    with pytest.raises(ProxyException) as denied:
        await _check_key_model_gate(monkeypatch, gate, token, request_data)
    assert denied.value.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_can_team_access_model_all_team_models_expands_router_models():
    from litellm import Router
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(
        team_id="team-123",
        models=[SpecialModelNames.all_team_models.value],
    )
    router = Router(
        model_list=[
            {
                "model_name": "allowed-model",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "sk-test"},
            }
        ]
    )

    assert (
        await can_team_access_model(
            model="allowed-model",
            team_object=team_object,
            llm_router=router,
        )
        is True
    )
    with pytest.raises(ProxyException) as exc_info:
        await can_team_access_model(
            model="blocked-model",
            team_object=team_object,
            llm_router=router,
        )

    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


@pytest.mark.asyncio
async def test_can_team_access_model_error_lists_direct_and_access_group_models():
    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(
        team_id="team-123",
        models=["direct-model"],
        access_group_ids=["ag-1"],
    )

    with patch(  # test-quality-ok: access-group lookup has no dependency-injection seam
        "litellm.proxy.auth.auth_checks.get_models_from_access_groups",
        new=AsyncMock(return_value=["group-model"]),
    ):
        assert await can_team_access_model("direct-model", team_object, None) is True
        assert await can_team_access_model("group-model", team_object, None) is True

        with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
            await can_team_access_model("blocked-model", team_object, None)

    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied
    assert "direct-model" in exc_info.value.internal_message
    assert "group-model" in exc_info.value.internal_message
    assert "direct-model" not in exc_info.value.message
    assert "group-model" not in exc_info.value.message


@pytest.mark.asyncio
async def test_get_key_object_miss_keeps_the_looked_up_value_out_of_the_401_and_the_log(
    caplog, rust_auth_stores: RustAuthStores
):
    """This 401 reaches unauthenticated callers through the auth pipeline, so its
    message must not name the hash it looked up, the table it looked it up in, or
    the endpoint that mints keys. Failure logging also calls this helper with the raw
    key a caller sent, a provider key included, so a miss must not log that value."""
    from litellm.constants import INVALID_API_KEY_ERROR_MESSAGE

    with caplog.at_level("INFO", logger="LiteLLM Proxy"), pytest.raises(ProxyException) as exc_info:
        await get_key_object(
            hashed_token="a-secret-looking-hash",
            prisma_client=MagicMock(),
            user_api_key_cache=UserApiKeyCache(),
        )

    assert int(exc_info.value.code) == 401
    assert exc_info.value.message == INVALID_API_KEY_ERROR_MESSAGE
    for leaked in ("a-secret-looking-hash", "VerificationToken", "/key/generate"):
        assert leaked not in exc_info.value.message
    assert "a-secret-looking-hash" not in caplog.text
    assert rust_auth_stores.key.lookups == [("a-secret-looking-hash", False)]


@pytest.mark.asyncio
async def test_get_key_object_without_a_rust_database_raises_no_db_connected(monkeypatch: pytest.MonkeyPatch):
    from litellm.repositories import rust_database

    monkeypatch.setattr(rust_database, "repository", lambda kind: None)

    with pytest.raises(Exception, match="No db connected"):
        await get_key_object(
            hashed_token="hashed-token", prisma_client=MagicMock(), user_api_key_cache=UserApiKeyCache()
        )


@dataclass
class _InFlightCountingKeyStore(FakeKeyStore):
    in_flight: int = 0
    max_in_flight: int = 0

    async def find(self, token: str, *, use_writer: bool = False) -> str | None:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        await asyncio.sleep(0.001)
        self.in_flight -= 1
        return LiteLLM_VerificationTokenView(token=token).model_dump_json()


class _StalledKeyStore(FakeKeyStore):
    async def find(self, token: str, *, use_writer: bool = False) -> str | None:
        await _stall_forever()
        return None


@pytest.mark.asyncio
async def test_fetch_key_object_from_db_bounds_in_flight_store_reads(monkeypatch: pytest.MonkeyPatch):
    store: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(key=_InFlightCountingKeyStore())).key
    assert isinstance(store, _InFlightCountingKeyStore)
    burst: Final = PROXY_DB_LOOKUP_MAX_CONCURRENCY * 5

    results: Final = await asyncio.gather(
        *(
            load_key_object(
                hashed_token=f"hashed-token-{i}",
                prisma_client=MagicMock(),
                parent_otel_span=None,
                proxy_logging_obj=None,
                user_api_key_cache=UserApiKeyCache(),
            )
            for i in range(burst)
        )
    )

    assert len(results) == burst
    assert {r.token for r in results if r is not None} == {f"hashed-token-{i}" for i in range(burst)}
    assert store.max_in_flight == PROXY_DB_LOOKUP_MAX_CONCURRENCY


class _SkippableClockLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock a test moves forward, so a deadline passes without anyone waiting for it."""

    def __init__(self) -> None:
        super().__init__()
        self.skipped = 0.0

    def time(self) -> float:
        return super().time() + self.skipped


@dataclass
class _StalledObjectPermissionStore:
    reached: asyncio.Event = field(default_factory=asyncio.Event)

    async def find_by_object_permission_id(self, object_permission_id: str, *, use_writer: bool = False) -> str | None:
        self.reached.set()
        await _stall_forever()
        return None


@pytest.mark.parametrize("check_db_only", [False, True], ids=["cached_read", "writer_read"])
def test_get_key_object_serves_a_key_whose_object_permission_read_outlasts_its_deadline(
    monkeypatch: pytest.MonkeyPatch, _clear_db_lookup_stall: None, check_db_only: bool
):
    """The object permission table does not answer, for twice the database deadline. The key the database did answer
    for is served and cached without the permission, as it was when ``get_object_permission`` had a deadline of its
    own. A writer read, which must see the permission, fails."""
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            key=FakeKeyStore(rows={"hashed-token-db": {"token": "hashed-token-db", "object_permission_id": "perm-1"}})
        ),
    )
    stalled: Final = _StalledObjectPermissionStore()
    answer: Final = rust_database.repository
    monkeypatch.setattr(
        rust_database,
        "repository",
        lambda kind: stalled if kind is RustObjectPermissionRepository else answer(kind),
    )
    cache: Final = UserApiKeyCache()
    loop: Final = _SkippableClockLoop()

    async def read_while_the_permission_table_stalls() -> UserAPIKeyAuth:
        reading: Final = asyncio.ensure_future(
            get_key_object(
                hashed_token="hashed-token-db",
                prisma_client=MagicMock(),
                user_api_key_cache=cache,
                check_db_only=check_db_only,
            )
        )
        await stalled.reached.wait()
        loop.skipped += PROXY_DB_LOOKUP_DEADLINE_SECONDS * 2
        return await reading

    try:
        if check_db_only:
            with pytest.raises(DBLookupDeadlineExceeded):
                loop.run_until_complete(read_while_the_permission_table_stalls())
            return
        key: Final = loop.run_until_complete(read_while_the_permission_table_stalls())
    finally:
        loop.close()

    assert (key.token, key.object_permission) == ("hashed-token-db", None)
    assert cache.get_local(AuthObject.virtual_key("hashed-token-db")) is not None


@pytest.fixture
def _clear_db_lookup_stall() -> Iterator[None]:
    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

    db_lookup_stall_tracker.clear()
    yield
    db_lookup_stall_tracker.clear()


class _StalledPrisma:
    def __init__(self) -> None:
        self.db = MagicMock()
        self.db.litellm_teamtable.update = AsyncMock(side_effect=_answer_slowly)


async def _stall_forever(**kwargs: object) -> None:
    await asyncio.Event().wait()


async def _answer_slowly(**kwargs: object) -> Mapping[str, object]:
    await asyncio.sleep(0.15)
    return {"team_id": "slow-write"}


@pytest.mark.asyncio
async def test_fetch_key_object_from_db_fails_a_stalled_burst_within_the_deadline_and_frees_the_gate(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    """The incident: a stalled database parked every request in the pod with liveness
    and readiness green until it OOMed. Every lookup in a burst larger than the gate,
    the ones queued behind it included, must fail within one deadline and must leave
    every gate slot free for the next burst."""
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    install_rust_auth_stores(monkeypatch, RustAuthStores(key=_StalledKeyStore()))
    burst: Final = PROXY_DB_LOOKUP_MAX_CONCURRENCY * 3
    started: Final = time.monotonic()

    results: Final = await asyncio.gather(
        *(
            load_key_object(
                hashed_token=f"hashed-token-{i}",
                prisma_client=MagicMock(),
                parent_otel_span=None,
                proxy_logging_obj=None,
                user_api_key_cache=UserApiKeyCache(),
                deadline_seconds=0.2,
            )
            for i in range(burst)
        ),
        return_exceptions=True,
    )
    elapsed: Final = time.monotonic() - started

    assert len(results) == burst
    assert all(isinstance(result, DBLookupDeadlineExceeded) for result in results)
    assert all(PrismaDBExceptionHandler.is_database_service_unavailable_error(result) for result in results)
    assert elapsed < 3

    install_rust_auth_stores(monkeypatch, RustAuthStores(key=_InFlightCountingKeyStore()))
    after: Final = await asyncio.wait_for(
        asyncio.gather(
            *(
                load_key_object(
                    hashed_token=f"after-{i}",
                    prisma_client=MagicMock(),
                    parent_otel_span=None,
                    proxy_logging_obj=None,
                    user_api_key_cache=UserApiKeyCache(),
                )
                for i in range(PROXY_DB_LOOKUP_MAX_CONCURRENCY)
            )
        ),
        timeout=5,
    )
    assert {r.token for r in after if r is not None} == {f"after-{i}" for i in range(PROXY_DB_LOOKUP_MAX_CONCURRENCY)}


class _StalledBudgetStore(FakeBudgetStore):
    async def find_end_user_default_budget(self, budget_id: str) -> str | None:
        await asyncio.Event().wait()
        return None


class _StalledRustRepository:
    """Every lookup the access group, object permission and project repositories answer never returns."""

    async def _stall(self, key: str, *, use_writer: bool = False) -> str | None:
        await asyncio.Event().wait()
        return None

    find_by_access_group_id = _stall
    find_by_object_permission_id = _stall
    find_with_budget = _stall


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lookup", "refusal"),
    [
        pytest.param(
            lambda cache: auth_checks.get_access_object("stalled", MagicMock(), cache, check_db_only=True),
            r"Access group policy is unavailable",
            id="access_group",
        ),
        pytest.param(
            lambda cache: auth_checks.get_object_permission("stalled", MagicMock(), cache, check_db_only=True),
            r"object_permission lookup did not answer within 0\.05s",
            id="object_permission",
        ),
        pytest.param(
            lambda cache: auth_checks.get_project_object("stalled", MagicMock(), cache),
            r"project lookup did not answer within 0\.05s",
            id="project",
        ),
    ],
)
async def test_rust_repository_reads_fail_at_the_db_lookup_deadline(
    _clear_db_lookup_stall,
    monkeypatch: pytest.MonkeyPatch,
    lookup: "Callable[[UserApiKeyCache], Awaitable[object]]",
    refusal: str,
):
    from fastapi import HTTPException

    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded, db_lookup_stall_tracker

    monkeypatch.setattr(rust_database, "repository", lambda kind: _StalledRustRepository())
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        with pytest.raises((DBLookupDeadlineExceeded, HTTPException), match=refusal):
            await lookup(UserApiKeyCache())
        assert time.monotonic() - started < 2

    assert db_lookup_stall_tracker.stalled_within(60)


class _StalledTagStore:
    async def find_names(self, limit: int) -> list[str]:
        await asyncio.Event().wait()
        return []

    async def find_many_with_budgets(self, tag_names: Sequence[str]) -> list[str]:
        await asyncio.Event().wait()
        return []


@pytest.mark.asyncio
async def test_stalled_tag_reads_degrade_at_the_db_lookup_deadline(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    """A stalled tag registry falls back to per-tag fetches, and a stalled tag fetch comes back as the deadline error
    instead of parking the request, marking the stall for readiness either way."""
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded, db_lookup_stall_tracker

    monkeypatch.setattr(rust_database, "repository", lambda kind: _StalledTagStore())
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        read: Final = await auth_checks.read_tag_objects_batch(["stalled-tag"], MagicMock(), UserApiKeyCache())
        assert time.monotonic() - started < 2

    assert isinstance(read, DBLookupDeadlineExceeded)
    assert read.lookup == "tag"
    assert db_lookup_stall_tracker.stalled_within(60)


class _StalledEndUserStore(FakeEndUserStore):
    async def find_with_budget_and_object_permission(self, end_user_id: str) -> str | None:
        self.lookups.append(end_user_id)
        await asyncio.Event().wait()
        return None


class _StalledUserStore(FakeUserStore):
    async def resolve(
        self,
        user_id: str,
        *,
        sso_user_id: str | None = None,
        user_email: str | None = None,
        email_verified: bool | None = None,
        links_any_user: bool,
        use_writer: bool = False,
    ) -> str | None:
        await asyncio.Event().wait()
        return None

    async def email_belongs_to_another_user(self, user_email: str, user_id: str) -> bool:
        await asyncio.Event().wait()
        return False


async def _stalled_budget_read() -> object:
    from litellm.proxy.auth.auth_checks import get_team_member_default_budget

    return await get_team_member_default_budget(
        budget_id="stalled-budget",
        prisma_client=MagicMock(),
        user_api_key_cache=UserApiKeyCache(),
        raise_on_lookup_error=True,
    )


async def _stalled_user_read() -> object:
    return await get_user_object(
        user_id="stalled-user",
        prisma_client=MagicMock(),
        user_api_key_cache=UserApiKeyCache(),
        user_id_upsert=False,
        check_db_only=True,
    )


async def _stalled_email_read() -> object:
    from litellm.proxy.auth.auth_checks import email_belongs_to_another_user

    return await email_belongs_to_another_user(MagicMock(), "stalled@example.com", "stalled-user")


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(_stalled_budget_read, id="budget"),
        pytest.param(_stalled_user_read, id="user"),
        pytest.param(_stalled_email_read, id="email-owner"),
    ],
)
@pytest.mark.asyncio
async def test_a_stalled_rust_repository_read_fails_at_the_db_lookup_deadline(
    read: Callable[[], Awaitable[object]], _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(budget=_StalledBudgetStore(), end_user=_StalledEndUserStore(), user=_StalledUserStore()),
    )
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        with pytest.raises(DBLookupDeadlineExceeded):
            await read()
        assert time.monotonic() - started < 2


class _StalledTeamStore:
    async def find_with_model_aliases(self, team_id: str, *, use_writer: bool = False) -> str | None:
        await asyncio.Event().wait()
        return None


class _StalledJWTKeyMappingStore:
    async def mapped_token(self, claim_name: str, claim_value: str, jwt_issuer: str | None = None) -> str | None:
        await asyncio.Event().wait()
        return None


async def _stalled_key_read() -> object:
    return await load_key_object("stalled", MagicMock(), None, None, user_api_key_cache=UserApiKeyCache())


async def _stalled_key_read_behind_get_key_object() -> object:
    return await get_key_object("stalled", MagicMock(), UserApiKeyCache())


async def _stalled_team_read() -> object:
    return await _get_team_db_check(team_id="stalled", prisma_client=MagicMock())


async def _stalled_jwt_key_mapping_read() -> object:
    return await auth_checks.get_jwt_key_mapping_object("sub", "stalled", MagicMock())


@pytest.mark.parametrize(
    ("read", "function_name"),
    [
        pytest.param(_stalled_key_read, "get_key_object", id="key"),
        pytest.param(_stalled_key_read_behind_get_key_object, "get_key_object", id="key-behind-get_key_object"),
        pytest.param(_stalled_team_read, "_get_team_db_check", id="team"),
        pytest.param(_stalled_user_read, "get_user_object", id="user"),
        pytest.param(_stalled_jwt_key_mapping_read, "get_jwt_key_mapping_object", id="jwt-key-mapping"),
    ],
)
@pytest.mark.asyncio
async def test_an_auth_read_that_passes_the_db_lookup_deadline_is_reported_as_one_db_failure(
    read: Callable[[], Awaitable[object]],
    function_name: str,
    _clear_db_lookup_stall: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    install_rust_auth_stores(monkeypatch, RustAuthStores(key=_StalledKeyStore(), user=_StalledUserStore()))
    answer: Final = rust_database.repository
    stalled: Final = MappingProxyType(
        {RustTeamRepository: _StalledTeamStore(), RustJwtKeyMappingRepository: _StalledJWTKeyMappingStore()}
    )
    monkeypatch.setattr(rust_database, "repository", lambda kind: stalled[kind] if kind in stalled else answer(kind))
    failure_hook: Final = AsyncMock()
    monkeypatch.setattr(proxy_server.proxy_logging_obj.service_logging_obj, "async_service_failure_hook", failure_hook)
    with (
        patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
            "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
        ),
        pytest.raises(DBLookupDeadlineExceeded),
    ):
        await read()

    assert [(event.kwargs["call_type"], type(event.kwargs["error"])) for event in failure_hook.await_args_list] == [
        (function_name, DBLookupDeadlineExceeded)
    ]


@pytest.mark.asyncio
async def test_a_stalled_end_user_read_answers_none_at_the_db_lookup_deadline(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    stores: Final = install_rust_auth_stores(monkeypatch, RustAuthStores(end_user=_StalledEndUserStore()))
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        found: Final = await auth_checks.get_end_user_object(
            end_user_id="stalled-end-user",
            prisma_client=MagicMock(),
            user_api_key_cache=UserApiKeyCache(),
            token_end_user_max_budget=1.0,
        )
        assert (found, time.monotonic() - started < 2, stores.end_user.lookups) == (None, True, ["stalled-end-user"])


class _StalledRestrictedRegistryStore(FakeEndUserStore):
    async def find_restricted_ids(self, limit: int) -> list[str]:
        await asyncio.Event().wait()
        return []


@pytest.mark.asyncio
async def test_a_stalled_end_user_registry_falls_back_at_the_db_lookup_deadline(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    """A stalled restricted end user registry is unusable rather than parking the request, so per-id lookups take
    over, and the stall is marked for readiness."""
    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

    install_rust_auth_stores(monkeypatch, RustAuthStores(end_user=_StalledRestrictedRegistryStore()))
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        registry: Final = await auth_checks._load_end_user_restricted_registry(
            prisma_client=MagicMock(), user_api_key_cache=UserApiKeyCache()
        )
        assert (registry, time.monotonic() - started < 2) == (None, True)

    assert db_lookup_stall_tracker.stalled_within(60)


@dataclass
class _StallableRegistryScanStore(FakeModelAccessGroupStore):
    """Budget rows always answer, while the names-only registry scan hangs until ``stalled`` is cleared."""

    stalled: bool = True
    scans: int = 0
    scan_started: asyncio.Event = field(default_factory=asyncio.Event)
    scan_cancelled: asyncio.Event = field(default_factory=asyncio.Event)

    async def find_names(self, limit: int) -> list[str]:
        self.scans += 1
        if not self.stalled:
            return await super().find_names(limit)
        self.scan_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.scan_cancelled.set()
            raise
        return []


_VIRTUAL_DEADLOCK_GUARD_SECONDS: Final = 10 * (PROXY_DB_LOOKUP_DEADLINE_SECONDS + REGISTRY_ERROR_NEGATIVE_CACHE_TTL)


def _run_on_autojump_clock(scenario: Callable[[AutojumpClockLoop], Awaitable[None]]) -> None:
    loop: Final = AutojumpClockLoop()
    try:
        loop.run_until_complete(asyncio.wait_for(scenario(loop), timeout=_VIRTUAL_DEADLOCK_GUARD_SECONDS))
    finally:
        leftover: Final = asyncio.all_tasks(loop)
        for task in leftover:
            task.cancel()
        if leftover:
            loop.run_until_complete(asyncio.gather(*leftover, return_exceptions=True))
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


def _cache_on_loop_clock(loop: AutojumpClockLoop) -> UserApiKeyCache:
    cache, _ = shared_cache(FakeAuthCache(attached=False, clock=loop.time))
    return cache


async def _load_model_access_group_registry(cache: UserApiKeyCache) -> frozenset[str] | None:
    return await auth_checks._load_model_access_group_registry(prisma_client=MagicMock(), user_api_key_cache=cache)


@pytest.fixture
def _isolated_model_access_group_registry_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    # A contended asyncio.Lock binds to the first loop that waits on it, so the module lock must not meet this loop.
    monkeypatch.setattr(auth_checks, "_MODEL_ACCESS_GROUP_REGISTRY_LOAD_LOCK", asyncio.Lock())


def test_a_stalled_model_access_group_registry_scan_frees_holder_and_waiter_at_the_db_lookup_deadline(
    _clear_db_lookup_stall, _isolated_model_access_group_registry_lock, monkeypatch: pytest.MonkeyPatch
):
    """A hung registry scan must not hold the load lock forever. The request running the scan and the request
    queued behind it both fall back to per-group reads at the lookup deadline, the scan runs once and is cancelled,
    and the miss is negative-cached for exactly its window before the scan is retried."""
    from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker

    async def scenario(loop: AutojumpClockLoop) -> None:
        store: Final = _StallableRegistryScanStore(groups={"tier-a": GroupBudget(max_budget=1.0)})
        install_rust_auth_stores(monkeypatch, RustAuthStores(model_access_group=store))
        cache: Final = _cache_on_loop_clock(loop)

        holder: Final = asyncio.ensure_future(_load_model_access_group_registry(cache))
        await store.scan_started.wait()
        waiter: Final = asyncio.ensure_future(_load_model_access_group_registry(cache))
        loaded: Final = await asyncio.gather(holder, waiter)
        released_at: Final = loop.time()
        await store.scan_cancelled.wait()

        assert (loaded, store.scans, released_at >= PROXY_DB_LOOKUP_DEADLINE_SECONDS) == ([None, None], 1, True)
        assert await cache.async_get_cache(key=AuthObject.model_access_group_registry()) == (
            MODEL_ACCESS_GROUP_REGISTRY_OVERFLOW_SENTINEL
        )
        assert db_lookup_stall_tracker.stalled_within(math.inf)

        store.stalled = False
        loop.advance(REGISTRY_ERROR_NEGATIVE_CACHE_TTL - 1)
        assert (await _load_model_access_group_registry(cache), store.scans) == (None, 1)

        loop.advance(2)
        assert (await _load_model_access_group_registry(cache), store.scans) == (frozenset({"tier-a"}), 2)

    _run_on_autojump_clock(scenario)


def test_cancelling_a_request_mid_registry_scan_cancels_the_scan_and_frees_the_load_lock(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    """Cancellation is not a database failure: it reaches the scan at once, caches nothing, and leaves the lock free
    for the next request."""

    async def scenario(loop: AutojumpClockLoop) -> None:
        store: Final = _StallableRegistryScanStore(groups={"tier-a": GroupBudget(max_budget=1.0)})
        install_rust_auth_stores(monkeypatch, RustAuthStores(model_access_group=store))
        cache: Final = _cache_on_loop_clock(loop)

        request: Final = asyncio.ensure_future(_load_model_access_group_registry(cache))
        await store.scan_started.wait()
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
        await store.scan_cancelled.wait()

        assert loop.time() < PROXY_DB_LOOKUP_DEADLINE_SECONDS
        assert await cache.async_get_cache(key=AuthObject.model_access_group_registry()) is None

        store.stalled = False
        assert (await _load_model_access_group_registry(cache), store.scans) == (frozenset({"tier-a"}), 2)

    _run_on_autojump_clock(scenario)


_ACCESS_GROUP_MODEL_LIST: Final = (
    {
        "model_name": "gpt-4o",
        "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"},
        "model_info": {"access_groups": ["tier-a", "tier-b"]},
    },
)


async def _spend_recorded_on_the_row(*, fallback_spend: float, **_: object) -> float:
    return fallback_spend


def test_an_over_budget_access_group_is_still_refused_when_the_registry_scan_stalls(
    _clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch
):
    """With the registry unusable after the deadline, every group serving the model stays a candidate, so the
    per-group budget read still refuses a request whose group is over budget."""

    async def scenario(loop: AutojumpClockLoop) -> None:
        store: Final = _StallableRegistryScanStore(groups={"tier-a": GroupBudget(spend=5.0, max_budget=1.0)})
        install_rust_auth_stores(monkeypatch, RustAuthStores(model_access_group=store))
        cache: Final = _cache_on_loop_clock(loop)

        with (
            patch(  # test-quality-ok: common_checks lazily imports prisma_client from proxy_server
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: common_checks lazily imports user_api_key_cache from proxy_server
                "litellm.proxy.proxy_server.user_api_key_cache", cache
            ),
            patch(  # test-quality-ok: get_current_spend is lazily imported inside the budget check
                "litellm.proxy.proxy_server.get_current_spend", _spend_recorded_on_the_row
            ),
            pytest.raises(litellm.BudgetExceededError) as exc_info,
        ):
            await common_checks(
                request_body={"model": "gpt-4o", "messages": []},
                team_object=None,
                user_object=None,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=litellm.Router(model_list=list(_ACCESS_GROUP_MODEL_LIST)),
                proxy_logging_obj=ProxyLogging(user_api_key_cache=cache),
                valid_token=UserAPIKeyAuth(api_key="hashed", models=["tier-a"], user_id="user-1"),
                request=SimpleNamespace(
                    method="POST", headers={}, query_params={}, url=SimpleNamespace(path="/v1/chat/completions")
                ),
                skip_budget_checks=False,
            )

        assert (exc_info.value.entity_id, store.scans, store.budget_lookups) == ("tier-a", 1, [("tier-a",)])
        assert loop.time() >= PROXY_DB_LOOKUP_DEADLINE_SECONDS

    _run_on_autojump_clock(scenario)


@pytest.mark.asyncio
async def test_team_lookup_fails_at_the_db_lookup_deadline_while_writes_stay_unbounded(
    _clear_db_lookup_stall, monkeypatch
):
    """Team, user, budget, and membership reads share the key lookup's deadline through
    the typed table wrappers; writes do not, since a slow write must land rather than
    fail the request that already passed auth."""
    from litellm.proxy.auth.auth_checks import _DeadlineBoundedTable
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded
    from litellm.repositories.table_repositories import TeamRepository

    prisma: Final = _StalledPrisma()

    async def stalled_team(team_id: str) -> None:
        await _stall_forever()

    _install_store(monkeypatch, RustTeamRepository, AsyncMock(side_effect=stalled_team))
    with patch(  # test-quality-ok: lowers the module-level lookup deadline so the stalled-read test finishes fast
        "litellm.proxy.db.db_lookup_gate.PROXY_DB_LOOKUP_DEADLINE_SECONDS", 0.05
    ):
        started: Final = time.monotonic()
        with pytest.raises(DBLookupDeadlineExceeded, match=r"team lookup did not answer within 0\.05s"):
            await _get_team_db_check(team_id="stalled-team", prisma_client=prisma)  # pyright: ignore[reportArgumentType]  # fake stands in for PrismaClient
        assert time.monotonic() - started < 2

        written: Final = await _DeadlineBoundedTable(TeamRepository(prisma).table, "team").update(
            where={"team_id": "slow-write"}, data={"spend": 1.0}
        )

    assert written == {"team_id": "slow-write"}


class TestAuthCacheRedisWritePolicy:
    """Redis auth-cache entries may only be written from fresh DB loads.

    With ``enable_redis_auth_cache`` and multiple replicas, a pod that re-publishes
    a cache-derived key object to Redis can resurrect a stale auth blob after
    ``/key/update`` or ``/key/delete`` already deleted it, so limit changes never
    propagate fleet-wide while traffic keeps refreshing the stale entry's TTL.
    """

    @pytest.mark.asyncio
    async def test_get_key_object_db_load_publishes_to_redis(self, rust_auth_stores: RustAuthStores):
        rust_auth_stores.key.rows["hashed-token-db"] = {"token": "hashed-token-db"}
        mock_prisma_client = MagicMock()

        cache, auth_store = shared_cache()

        key_obj = await get_key_object(
            hashed_token="hashed-token-db",
            prisma_client=mock_prisma_client,
            user_api_key_cache=cache,
        )

        assert key_obj.token == "hashed-token-db"
        writes: Final = [command[1] for command in auth_store.commands if command[0] != "GET"]
        assert writes == ["hashed-token-db"]
        assert "hashed-token-db" in auth_store.redis

    @pytest.mark.asyncio
    async def test_get_key_object_for_an_unknown_key_costs_redis_nothing_beyond_the_cache_read(
        self, rust_auth_stores: RustAuthStores
    ):
        """A flood of invalid keys must not buy a Redis round trip each on top of the cache read that missed."""
        cache, auth_store = shared_cache()

        with pytest.raises(ProxyException):
            await get_key_object(hashed_token="hashed-token-db", prisma_client=MagicMock(), user_api_key_cache=cache)

        assert [command[0] for command in auth_store.commands] == ["GET"]
        assert rust_auth_stores.key.lookups == [("hashed-token-db", False)]


def test_get_cli_jwt_auth_token_default_expiration(valid_sso_user_defined_values):
    """Test generating CLI JWT token with default 24-hour expiration"""
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values)

    # Decrypt and verify token contents
    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    assert token_data["user_id"] == "test_user"
    assert token_data["user_role"] == LitellmUserRoles.PROXY_ADMIN.value
    assert token_data["models"] == ["gpt-3.5-turbo"]
    # CLI session tokens carry no per-key budget; spend is enforced via the
    # shared team/user counters. The $0.25 UI session cap must not leak in.
    assert token_data.get("max_budget") is None
    # is_session_token=True causes key_management_endpoints to use the team
    # budget as the delegation ceiling instead of treating None as unlimited.
    assert token_data.get("is_session_token") is True

    # Verify expiration time is set to 24 hours (default)
    assert "expires" in token_data
    expires = datetime.fromisoformat(token_data["expires"].replace("Z", "+00:00"))
    assert expires > get_utc_datetime()
    assert expires <= get_utc_datetime() + timedelta(hours=24, minutes=1)
    assert expires >= get_utc_datetime() + timedelta(hours=23, minutes=59)


def test_get_cli_jwt_auth_token_custom_expiration(valid_sso_user_defined_values, monkeypatch):
    """Test generating a CLI JWT token with custom expiration via the configured constant"""
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(auth_checks, "CLI_JWT_EXPIRATION_HOURS", 48)

    token = auth_checks.ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values)

    # Decrypt and verify token contents
    decrypted_token = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted_token is not None
    token_data = json.loads(decrypted_token)

    # Verify expiration time is set to 48 hours
    assert "expires" in token_data
    expires = datetime.fromisoformat(token_data["expires"].replace("Z", "+00:00"))
    assert expires > get_utc_datetime() + timedelta(hours=47, minutes=59)
    assert expires <= get_utc_datetime() + timedelta(hours=48, minutes=1)


def test_get_cli_jwt_auth_token_unique_per_session(valid_sso_user_defined_values):
    """Each CLI login mints a unique token id (per-session spend isolation) while
    keeping a stable, user-scoped key_alias for log grouping. A regression that
    pins token back to a constant would collapse both ids and fail here."""
    from litellm.constants import CLI_SESSION_KEY_PREFIX

    def _decode(token: str) -> dict:
        decrypted = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
        assert decrypted is not None
        return json.loads(decrypted)

    first = _decode(ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values))
    second = _decode(ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values))

    assert first["token"].startswith(f"{CLI_SESSION_KEY_PREFIX}-")
    assert second["token"].startswith(f"{CLI_SESSION_KEY_PREFIX}-")
    assert first["token"] != second["token"]

    expected_alias = f"{CLI_SESSION_KEY_PREFIX}-test_user"
    assert first["key_alias"] == second["key_alias"] == expected_alias
    assert first["key_name"] == second["key_name"] == expected_alias


def test_get_cli_jwt_auth_token_applies_fallback_budget(valid_sso_user_defined_values):
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(
        valid_sso_user_defined_values, max_budget=litellm.max_ui_session_budget
    )
    decrypted = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted is not None
    assert json.loads(decrypted).get("max_budget") == litellm.max_ui_session_budget


def test_get_cli_jwt_auth_token_no_fallback_when_budget_provided(
    valid_sso_user_defined_values,
):
    token = ExperimentalUIJWTToken.get_cli_jwt_auth_token(valid_sso_user_defined_values, max_budget=None)
    decrypted = decrypt_bearer_token(token, prefix=LITELLM_SESSION_TOKEN_PREFIX)
    assert decrypted is not None
    assert json.loads(decrypted).get("max_budget") is None


def _no_user_yet() -> tuple[MagicMock, MagicMock]:
    """A Prisma double with no user row, and an empty cache."""
    prisma_client: Final = MagicMock()
    prisma_client.db = AsyncMock()
    prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    return prisma_client, cache


@pytest.mark.asyncio
async def test_default_internal_user_params_with_get_user_object(rust_auth_stores: RustAuthStores, monkeypatch):
    """Test that default_internal_user_params is used when creating a new user via get_user_object"""
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"models": ["gpt-4", "claude-3-opus"], "max_budget": 200.0, "user_role": LitellmUserRoles.INTERNAL_USER},
    )
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    user_obj: Final = await get_user_object(
        user_id="new_test_user",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=True,
        proxy_logging_obj=None,
    )

    assert [
        (inserted["user_id"], inserted["models"], inserted["max_budget"], inserted["user_role"])
        for inserted in rust_auth_stores.user.inserts
    ] == [("new_test_user", ("gpt-4", "claude-3-opus"), 200.0, "internal_user")]
    assert user_obj is not None
    assert (user_obj.models, user_obj.max_budget, user_obj.user_role) == (
        ["gpt-4", "claude-3-opus"],
        200.0,
        "internal_user",
    )


@pytest.mark.asyncio
async def test_get_user_object_upsert_stores_the_default_rate_limits(rust_auth_stores: RustAuthStores, monkeypatch):
    monkeypatch.setattr(
        litellm, "default_internal_user_params", {"tpm_limit": 1000, "rpm_limit": 60, "max_parallel_requests": 4}
    )
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    user_obj: Final = await get_user_object(
        user_id="jwt_upsert_rate_limits",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=True,
        proxy_logging_obj=None,
    )

    (inserted,) = rust_auth_stores.user.inserts
    assert (inserted["tpm_limit"], inserted["rpm_limit"], inserted["max_parallel_requests"]) == (1000, 60, 4)
    assert user_obj is not None
    assert (user_obj.tpm_limit, user_obj.rpm_limit, user_obj.max_parallel_requests) == (1000, 60, 4)


_OTHER_DEFAULT_COLUMNS: Final = MappingProxyType(
    {
        "user_alias": "new hire",
        "team_id": "team-1",
        "organization_id": "org-1",
        "object_permission_id": "permission-1",
        "password_reset_required": True,
        "allowed_cache_controls": ["no-cache"],
        "policies": ["policy-1"],
    }
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured",
    [
        pytest.param({"metadata": {"source": "jwt"}, "model_max_budget": {"gpt-4o": 5.0}}, id="yaml_mappings"),
        pytest.param({"metadata": '{"source": "jwt"}', "model_max_budget": '{"gpt-4o": 5.0}'}, id="json_text"),
    ],
)
async def test_get_user_object_upsert_stores_every_default_column_prisma_stored(
    configured: Mapping[str, object], caplog, rust_auth_stores: RustAuthStores, monkeypatch
):
    monkeypatch.setattr(litellm, "default_internal_user_params", {**_OTHER_DEFAULT_COLUMNS, **configured})
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        user_obj: Final = await get_user_object(
            user_id="jwt_upsert_other_columns",
            prisma_client=prisma_client,
            user_api_key_cache=cache,
            user_id_upsert=True,
            proxy_logging_obj=None,
        )

    (inserted,) = rust_auth_stores.user.inserts
    assert {
        **{key: inserted[key] for key in _OTHER_DEFAULT_COLUMNS},
        "allowed_cache_controls": list(inserted["allowed_cache_controls"]),
        "policies": list(inserted["policies"]),
        "metadata": json.loads(inserted["metadata"]),
        "model_max_budget": json.loads(inserted["model_max_budget"]),
    } == {**_OTHER_DEFAULT_COLUMNS, "metadata": {"source": "jwt"}, "model_max_budget": {"gpt-4o": 5.0}}
    assert user_obj is not None
    assert (user_obj.user_alias, user_obj.organization_id, user_obj.metadata) == (
        "new hire",
        "org-1",
        {"source": "jwt"},
    )
    assert [r.getMessage() for r in caplog.records if "default_internal_user_params" in r.getMessage()] == []


@pytest.mark.asyncio
async def test_get_user_object_upsert_warns_about_the_default_params_it_does_not_store(
    caplog, rust_auth_stores: RustAuthStores, monkeypatch
):
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {"max_budget": 5.0, "password": "shared", "spend": 1.5, "user_email": "x@y.z", "available_teams": ["team-1"]},
    )
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    with caplog.at_level("WARNING", logger="LiteLLM Proxy"):
        await get_user_object(
            user_id="jwt_upsert_unstored_defaults",
            prisma_client=prisma_client,
            user_api_key_cache=cache,
            user_id_upsert=True,
            proxy_logging_obj=None,
        )

    assert [
        record.getMessage() for record in caplog.records if "default_internal_user_params" in record.getMessage()
    ] == ["default_internal_user_params keys not stored on a user created at sign-in: password, spend, user_email"]


@pytest.mark.asyncio
@pytest.mark.parametrize("has_budget_duration", [True, False])
async def test_get_user_object_upsert_sets_budget_reset_at(
    rust_auth_stores: RustAuthStores, monkeypatch, has_budget_duration
):
    """The JWT first-login upsert must compute budget_reset_at when
    default_internal_user_params carries a budget_duration; otherwise the row
    lands with budget_reset_at=NULL and shows a null reset time until the next
    reset sweep heals it. Without a budget_duration, no reset time is written."""
    default_params = {"max_budget": 300.0}
    if has_budget_duration:
        default_params["budget_duration"] = "24h"
    monkeypatch.setattr(litellm, "default_internal_user_params", default_params)
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    before: Final = datetime.now(timezone.utc)

    user_obj: Final = await get_user_object(
        user_id=f"jwt_upsert_reset_at_{has_budget_duration}",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=True,
        proxy_logging_obj=None,
    )

    assert user_obj is not None
    (inserted,) = rust_auth_stores.user.inserts
    if has_budget_duration:
        assert user_obj.budget_reset_at is not None and user_obj.budget_reset_at > before
        assert inserted["budget_reset_at"] == user_obj.budget_reset_at.timestamp()
    else:
        assert (inserted["budget_reset_at"], user_obj.budget_reset_at) == (None, None)


@pytest.mark.asyncio
async def test_get_user_object_upsert_starts_each_default_window_with_its_own_reset(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    monkeypatch.setattr(
        litellm,
        "default_internal_user_params",
        {
            "budget_limits": [
                {"budget_duration": "1h", "max_budget": 5.0},
                {"budget_duration": "30d", "max_budget": 100.0},
            ]
        },
    )
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    resets_before_call: Final = {duration: get_budget_reset_time(duration) for duration in ("1h", "30d")}

    await get_user_object(
        user_id="jwt_upsert_windows",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=True,
        proxy_logging_obj=None,
    )

    resets_after_call: Final = {duration: get_budget_reset_time(duration) for duration in ("1h", "30d")}
    (inserted,) = rust_auth_stores.user.inserts
    windows: Final = json.loads(str(inserted["budget_limits"]))
    assert [window["budget_duration"] for window in windows] == ["1h", "30d"]
    assert all(
        datetime.fromisoformat(window["reset_at"])
        in (resets_before_call[window["budget_duration"]], resets_after_call[window["budget_duration"]])
        for window in windows
    )


@pytest.mark.asyncio
async def test_get_user_object_upsert_that_loses_to_a_concurrent_sign_in_returns_the_user_that_won(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    monkeypatch.setattr(litellm, "default_internal_user_params", {"teams": ["default-team"]})
    rust_auth_stores.user.writer = {"racing_user": {"user_id": "racing_user", "user_role": "proxy_admin"}}
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()

    with patch(
        "litellm.proxy.management_endpoints.internal_user_endpoints.add_new_user_to_default_team",
        new_callable=AsyncMock,
    ) as mock_add_to_team:
        user_obj: Final = await get_user_object(
            user_id="racing_user",
            prisma_client=MagicMock(),
            user_api_key_cache=cache,
            user_id_upsert=True,
            proxy_logging_obj=None,
        )

    assert user_obj is not None
    assert (user_obj.user_id, user_obj.user_role) == ("racing_user", "proxy_admin")
    mock_add_to_team.assert_not_awaited()


def _user_read_raising(stores: RustAuthStores, error: Exception) -> tuple[MagicMock, MagicMock]:
    prisma_client = MagicMock()
    stores.user.error = error
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    return prisma_client, cache


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outage",
    [
        httpx.ConnectError("All connection attempts failed"),
        httpx.ReadTimeout("timed out"),
        DataError(
            data={
                "user_facing_error": {
                    "message": "Can't reach database server at `127.0.0.1:41071`",
                    "error_code": "P1001",
                }
            }
        ),
    ],
    ids=["connect_error", "read_timeout", "p1001_as_data_error"],
)
async def test_get_user_object_surfaces_a_db_outage_as_503_not_as_a_missing_user(
    rust_auth_stores: RustAuthStores, outage
):
    from litellm.proxy.auth.auth_exception_handler import _as_proxy_exception

    prisma_client, cache = _user_read_raising(rust_auth_stores, outage)

    with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
        with pytest.raises(type(outage)) as raised:
            await get_user_object(
                user_id="outage-probe-user",
                prisma_client=prisma_client,
                user_api_key_cache=cache,
                user_id_upsert=False,
                proxy_logging_obj=None,
            )

    assert raised.value is outage
    assert PrismaDBExceptionHandler.find_database_service_unavailable_error_in_chain(raised.value) is outage
    surfaced = _as_proxy_exception(raised.value)
    assert (surfaced.code, surfaced.type) == ("503", ProxyErrorTypes.no_db_connection)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        DataError(data={"user_facing_error": {"message": "invalid byte sequence for encoding UTF8: 0x00"}}),
        RuntimeError("row validation failed"),
    ],
    ids=["query_level_data_error", "runtime_error"],
)
async def test_get_user_object_still_reports_a_non_outage_read_failure_as_a_missing_user(
    rust_auth_stores: RustAuthStores, failure
):
    from litellm.proxy.auth.auth_exception_handler import _as_proxy_exception

    prisma_client, cache = _user_read_raising(rust_auth_stores, failure)

    with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
        with pytest.raises(ValueError, match="User doesn't exist in db\\.") as raised:
            await get_user_object(
                user_id="data-error-probe-user",
                prisma_client=prisma_client,
                user_api_key_cache=cache,
                user_id_upsert=False,
                proxy_logging_obj=None,
            )

    assert raised.value.__context__ is failure
    surfaced = _as_proxy_exception(raised.value)
    assert (surfaced.code, surfaced.type) == ("401", ProxyErrorTypes.auth_error)


@pytest.mark.asyncio
async def test_get_user_object_check_db_only_ignores_recent_miss(rust_auth_stores: RustAuthStores, monkeypatch):
    """A database-only read is never answered by the per-worker negative memo: a row created after a miss on
    this worker is returned within db_cache_expiry seconds instead of raising UserNotFoundError, so the token
    exchange mints for a user JWT auth just accepted."""
    from litellm.proxy.auth import auth_checks

    user_id = "memo-probe-user"
    monkeypatch.setitem(auth_checks.last_db_access_time, f"user_id:{user_id}", (None, time.time()))
    db_row = LiteLLM_UserTable(user_id=user_id, user_email=None, user_role="internal_user")
    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.writer_db.litellm_usertable.find_unique = AsyncMock(return_value=db_row)

    result = await get_user_object(
        user_id=user_id,
        prisma_client=mock_prisma_client,
        user_api_key_cache=UserApiKeyCache(),
        user_id_upsert=False,
        check_db_only=True,
    )

    assert result is not None
    assert result.user_id == user_id
    mock_prisma_client.writer_db.litellm_usertable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(("email_holder", "stored_email"), [(None, "test@example.com"), (MagicMock(), None)])
async def test_get_user_object_upsert_stores_the_email_unless_another_user_holds_it(
    rust_auth_stores: RustAuthStores, email_holder: MagicMock | None, stored_email: str | None
):
    prisma_client, cache = _no_user_yet()
    prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=email_holder)
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    user_obj: Final = await get_user_object(
        user_id="new_test_user",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=True,
        proxy_logging_obj=None,
        user_email="test@example.com",
    )

    (inserted,) = rust_auth_stores.user.inserts
    assert (inserted["user_id"], inserted["user_email"]) == ("new_test_user", "test@example.com")
    assert user_obj is not None
    assert user_obj.user_email == stored_email


@pytest.mark.asyncio
async def test_get_user_object_backfills_null_email_from_cache_hit(rust_auth_stores: RustAuthStores) -> None:
    """
    Regression (LIT-4710): an existing user row with a null user_email must be
    backfilled from the JWT-provided email even when served from cache, so the
    JWT-to-virtual-key path (which resolves straight to the cached user) stops
    logging user_api_key_user_email=null forever. Before the fix the cached row
    was returned unchanged and the DB was never updated.
    """
    cache = UserApiKeyCache()
    existing = LiteLLM_UserTable(user_id="jwt-user-1", user_email=None, user_role="internal_user")
    await cache.async_set_cache(key=AuthObject.user("jwt-user-1"), value=existing, model_type=LiteLLM_UserTable)

    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock(return_value=1)
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(
        return_value=LiteLLM_UserTable(
            user_id="jwt-user-1",
            user_email="jwt-user-1@example.com",
            user_role="internal_user",
        )
    )

    result = await get_user_object(
        user_id="jwt-user-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=False,
        proxy_logging_obj=None,
        user_email="jwt-user-1@example.com",
    )

    assert result is not None
    assert result.user_email == "jwt-user-1@example.com"

    mock_prisma_client.db.litellm_usertable.update_many.assert_called_once()
    update_kwargs = mock_prisma_client.db.litellm_usertable.update_many.call_args.kwargs
    assert update_kwargs["where"] == {"user_id": "jwt-user-1", "user_email": None}
    assert update_kwargs["data"]["user_email"] == "jwt-user-1@example.com"

    refreshed = await cache.async_get_cache(key=AuthObject.user("jwt-user-1"), model_type=LiteLLM_UserTable)
    assert refreshed is not None
    assert refreshed.user_email == "jwt-user-1@example.com"


@pytest.mark.asyncio
async def test_get_user_object_backfills_null_email_from_db_read(rust_auth_stores: RustAuthStores):
    """
    Regression (LIT-4710): a user row read from the DB with a null user_email is
    backfilled from the JWT-provided email before it is cached and returned.
    """
    cache = UserApiKeyCache()
    db_row = LiteLLM_UserTable(user_id="jwt-user-3", user_email=None, user_role="internal_user")
    backfilled_row = LiteLLM_UserTable(
        user_id="jwt-user-3",
        user_email="jwt-user-3@example.com",
        user_role="internal_user",
    )

    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(side_effect=[db_row, backfilled_row])
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock(return_value=1)

    with patch("litellm.proxy.auth.auth_checks._should_check_db", return_value=True):
        result = await get_user_object(
            user_id="jwt-user-3",
            prisma_client=mock_prisma_client,
            user_api_key_cache=cache,
            user_id_upsert=False,
            proxy_logging_obj=None,
            user_email="jwt-user-3@example.com",
        )

    assert result is not None
    assert result.user_email == "jwt-user-3@example.com"
    mock_prisma_client.db.litellm_usertable.update_many.assert_called_once()

    refreshed = await cache.async_get_cache(key=AuthObject.user("jwt-user-3"), model_type=LiteLLM_UserTable)
    assert refreshed is not None
    assert refreshed.user_email == "jwt-user-3@example.com"


@pytest.mark.asyncio
async def test_get_user_object_does_not_overwrite_existing_email():
    """
    LIT-4710 guardrail: backfill is scoped to null-to-value. An existing non-null
    user_email (e.g. one an operator set intentionally) must never be overwritten
    by the JWT-provided email.
    """
    cache = UserApiKeyCache()
    existing = LiteLLM_UserTable(
        user_id="jwt-user-2",
        user_email="operator-set@example.com",
        user_role="internal_user",
    )
    await cache.async_set_cache(key=AuthObject.user("jwt-user-2"), value=existing, model_type=LiteLLM_UserTable)

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock(return_value=0)

    result = await get_user_object(
        user_id="jwt-user-2",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=False,
        proxy_logging_obj=None,
        user_email="different@example.com",
    )

    assert result is not None
    assert result.user_email == "operator-set@example.com"
    mock_prisma_client.db.litellm_usertable.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_get_user_object_backfill_race_prefers_db_email(rust_auth_stores: RustAuthStores) -> None:
    """
    LIT-4710 race guard: when the null-guarded update matches 0 rows because a
    concurrent writer already backfilled an email, the cache must be refreshed
    with the value the DB accepted, not this request's proposed email.
    """
    cache = UserApiKeyCache()
    existing = LiteLLM_UserTable(user_id="jwt-user-4", user_email=None, user_role="internal_user")
    await cache.async_set_cache(key=AuthObject.user("jwt-user-4"), value=existing, model_type=LiteLLM_UserTable)

    winner_row = LiteLLM_UserTable(
        user_id="jwt-user-4",
        user_email="winner@example.com",
        user_role="internal_user",
    )
    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock(return_value=0)
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=winner_row)

    result = await get_user_object(
        user_id="jwt-user-4",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=False,
        proxy_logging_obj=None,
        user_email="loser@example.com",
    )

    assert result is not None
    assert result.user_email == "winner@example.com"

    refreshed = await cache.async_get_cache(key=AuthObject.user("jwt-user-4"), model_type=LiteLLM_UserTable)
    assert refreshed is not None
    assert refreshed.user_email == "winner@example.com"


@pytest.mark.asyncio
async def test_get_user_object_backfill_caches_persisted_email_not_proposed(rust_auth_stores: RustAuthStores) -> None:
    """
    LIT-4710 cache-coherence: even when the null-guarded update succeeds, the
    cache must be refreshed from the row the DB actually holds, not this
    request's proposed email. A concurrent ordinary user update (not null
    guarded) can change the email in the window before the cache write, so
    optimistically caching the proposed email would serve a stale value.
    """
    cache = UserApiKeyCache()
    existing = LiteLLM_UserTable(user_id="jwt-user-5", user_email=None, user_role="internal_user")
    await cache.async_set_cache(key=AuthObject.user("jwt-user-5"), value=existing, model_type=LiteLLM_UserTable)

    persisted_row = LiteLLM_UserTable(
        user_id="jwt-user-5",
        user_email="admin-edited@example.com",
        user_role="internal_user",
    )
    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_usertable.update_many = AsyncMock(return_value=1)
    mock_prisma_client.db.litellm_usertable.find_first = AsyncMock(return_value=None)
    mock_prisma_client.db.litellm_usertable.find_unique = AsyncMock(return_value=persisted_row)

    result = await get_user_object(
        user_id="jwt-user-5",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
        user_id_upsert=False,
        proxy_logging_obj=None,
        user_email="jwt-user-5@example.com",
    )

    assert result is not None
    assert result.user_email == "admin-edited@example.com"

    refreshed = await cache.async_get_cache(key=AuthObject.user("jwt-user-5"), model_type=LiteLLM_UserTable)
    assert refreshed is not None
    assert refreshed.user_email == "admin-edited@example.com"


@pytest.mark.asyncio
async def test_get_user_object_upsert_routes_default_team_to_membership(rust_auth_stores: RustAuthStores, monkeypatch):
    """Regression for LIT-4324: a configured default team (list of NewUserRequestTeam
    dicts) must not be written into the user row (teams is a String[] column
    that rejects dicts). Instead it must be routed through add_new_user_to_default_team so
    the JWT-provisioned user gets a real team membership."""
    default_params = {
        "user_role": "internal_user",
        "teams": [{"team_id": "default-team", "user_role": "user"}],
    }
    monkeypatch.setattr(litellm, "default_internal_user_params", default_params)
    prisma_client, cache = _no_user_yet()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)

    with patch(
        "litellm.proxy.management_endpoints.internal_user_endpoints.add_new_user_to_default_team",
        new_callable=AsyncMock,
    ) as mock_add_to_team:
        user_obj: Final = await get_user_object(
            user_id="new_jwt_user",
            prisma_client=prisma_client,
            user_api_key_cache=cache,
            user_id_upsert=True,
            proxy_logging_obj=None,
        )

    assert user_obj is not None
    assert (user_obj.user_role, user_obj.teams) == ("internal_user", [])

    mock_add_to_team.assert_awaited_once()
    passed_teams = mock_add_to_team.await_args[1]["teams"]
    assert [team.team_id for team in passed_teams] == ["default-team"]
    assert mock_add_to_team.await_args[1]["user_api_key_dict"].user_role == LitellmUserRoles.PROXY_ADMIN


def test_log_budget_lookup_failure_dry_run():
    """Dry run: verify _log_budget_lookup_failure logs for schema/DB errors."""
    with patch("litellm.proxy.auth.auth_checks.verbose_proxy_logger") as mock_logger:
        err = Exception("column 'policies' does not exist in prisma schema")
        _log_budget_lookup_failure("user", err)
        mock_logger.error.assert_called_once()
        call_msg = _rendered_log_message(mock_logger.error.call_args)
        assert "user" in call_msg
        assert "cache will not be populated" in call_msg
        assert "policies" in call_msg or "prisma" in call_msg
        assert "prisma db push" in call_msg


def test_log_budget_lookup_failure_skips_user_not_found():
    """Verify _log_budget_lookup_failure does NOT log for expected user-not-found."""
    with patch("litellm.proxy.auth.auth_checks.verbose_proxy_logger") as mock_logger:
        err = Exception()  # bare Exception from get_user_object when user not found
        _log_budget_lookup_failure("user", err)
        mock_logger.error.assert_not_called()


@pytest.mark.asyncio
@patch("litellm.proxy.management_endpoints.team_endpoints.new_team", new_callable=AsyncMock)
async def test_get_team_db_check_calls_new_team_on_upsert(mock_new_team, monkeypatch):
    """
    Test that _get_team_db_check correctly calls the `new_team` function
    when a team does not exist and upsert is enabled.
    """
    _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=None))
    mock_prisma_client = MagicMock()

    # Define what our mocked `new_team` function should return
    team_id_to_create = "new-jwt-team"
    mock_new_team.return_value = {"team_id": team_id_to_create, "max_budget": 123.45}

    await _get_team_db_check(
        team_id=team_id_to_create,
        prisma_client=mock_prisma_client,
        team_id_upsert=True,
    )

    # Verify that our mocked `new_team` function was called exactly once
    mock_new_team.assert_called_once()

    call_args = mock_new_team.call_args[1]
    data_arg = call_args["data"]

    # Verify that `new_team` was called with the correct team_id and that
    # `max_budget` was None, as our function's job is to delegate, not to set defaults.
    assert data_arg.team_id == team_id_to_create
    assert data_arg.max_budget is None


@pytest.mark.asyncio
@patch("litellm.proxy.management_endpoints.team_endpoints.new_team", new_callable=AsyncMock)
async def test_get_team_db_check_does_not_call_new_team_if_exists(mock_new_team, monkeypatch):
    """
    Test that _get_team_db_check does NOT call the `new_team` function
    if the team already exists in the database.
    """
    _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=_team_json(team_id="existing-jwt-team")))
    mock_prisma_client = MagicMock()

    team_id_to_find = "existing-jwt-team"

    await _get_team_db_check(
        team_id=team_id_to_find,
        prisma_client=mock_prisma_client,
        team_id_upsert=True,
    )

    # Verify that `new_team` was NEVER called, because the team was found.
    mock_new_team.assert_not_called()


def _lost_create_race() -> Exception:
    from prisma.errors import UniqueViolationError

    return UniqueViolationError(
        data={"user_facing_error": {"message": "Unique constraint failed on the fields: (`team_id`)"}}
    )


def _create_refused(detail: str) -> Exception:
    from fastapi import HTTPException

    return HTTPException(status_code=400, detail={"error": detail})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "create_error",
    [_lost_create_race(), _create_refused("Team id = race-team already exists. Please use a different team id.")],
    ids=["unique-violation", "already-exists"],
)
async def test_an_upserted_team_the_replica_has_not_received_yet_is_read_from_the_writer_when_its_create_fails(
    monkeypatch: pytest.MonkeyPatch, create_error: Exception
):
    _install_store(
        monkeypatch,
        RustTeamRepository,
        AsyncMock(return_value=None),
        AsyncMock(return_value=_team_json(team_id="race-team")),
    )

    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.new_team", AsyncMock(side_effect=create_error)
    ) as create:
        team: Final = await _get_team_db_check(team_id="race-team", prisma_client=MagicMock(), team_id_upsert=True)

    create.assert_awaited_once()
    assert team is not None and team.team_id == "race-team"


@pytest.mark.asyncio
async def test_an_upserted_team_that_cannot_be_created_and_is_not_on_the_writer_keeps_its_create_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=None), AsyncMock(return_value=None))
    refused: Final = _create_refused("Default organization org-default-missing not found")

    with patch("litellm.proxy.management_endpoints.team_endpoints.new_team", AsyncMock(side_effect=refused)):
        with caplog.at_level("WARNING", logger="LiteLLM Proxy"), pytest.raises(type(refused)) as raised:
            await _get_team_db_check(team_id="new-team", prisma_client=MagicMock(), team_id_upsert=True)

    assert raised.value is refused
    assert [
        record.levelname
        for record in caplog.records
        if "new-team" in record.getMessage() and "org-default-missing not found" in record.getMessage()
    ] == ["WARNING"]


@pytest.mark.asyncio
async def test_an_upserted_team_that_cannot_be_created_keeps_its_create_error_while_the_writer_is_down(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    writer_down: Final = native_database_failure("unreachable")
    _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=None), AsyncMock(side_effect=writer_down))
    refused: Final = _create_refused("Team max_budget exceeds the organization's max_budget")

    with patch("litellm.proxy.management_endpoints.team_endpoints.new_team", AsyncMock(side_effect=refused)):
        with caplog.at_level("WARNING", logger="LiteLLM Proxy"), pytest.raises(type(refused)) as raised:
            await _get_team_db_check(
                team_id="team-refused-while-the-writer-is-down", prisma_client=MagicMock(), team_id_upsert=True
            )

    assert raised.value is refused
    assert [
        record.levelname
        for record in caplog.records
        if all(
            part in record.getMessage()
            for part in ("team-refused-while-the-writer-is-down", "exceeds the organization", str(writer_down))
        )
    ] == ["WARNING"]


def _prisma_client_with_a_read_replica() -> MagicMock:
    return MagicMock(db=RoutingPrismaWrapper(writer=MagicMock(), reader=MagicMock()))


async def _look_up_team_for_auth(team_id: str, prisma_client: MagicMock) -> LiteLLM_TeamTableCachedObj:
    return await auth_checks.get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=UserApiKeyCache(),
        for_auth=True,
        auth_user_id="member",
    )


async def _create_team_on_upsert(team_id: str, prisma_client: MagicMock) -> None:
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.new_team", AsyncMock(return_value={"team_id": team_id})
    ):
        await _get_team_db_check(team_id=team_id, prisma_client=prisma_client, team_id_upsert=True)


async def _lose_the_create_race_to_another_worker(team_id: str, prisma_client: MagicMock) -> None:
    with patch(
        "litellm.proxy.management_endpoints.team_endpoints.new_team", AsyncMock(side_effect=_lost_create_race())
    ):
        await _get_team_db_check(team_id=team_id, prisma_client=prisma_client, team_id_upsert=True)


async def _read_team_on_the_writer(team_id: str, prisma_client: MagicMock) -> None:
    await auth_checks.get_team_object(
        team_id=team_id, prisma_client=prisma_client, user_api_key_cache=UserApiKeyCache(), check_db_only=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "see_on_the_writer"),
    [
        ("team-this-worker-created", _create_team_on_upsert),
        ("team-another-worker-created-first", _lose_the_create_race_to_another_worker),
        ("team-a-member-was-just-added-to", _read_team_on_the_writer),
    ],
    ids=["created", "lost-create-race", "writer-read"],
)
async def test_a_team_this_worker_saw_on_the_writer_is_found_there_while_the_read_replica_lags(
    monkeypatch: pytest.MonkeyPatch,
    team_id: str,
    see_on_the_writer: Callable[[str, MagicMock], Awaitable[None]],
):
    _install_store(
        monkeypatch,
        RustTeamRepository,
        AsyncMock(return_value=None),
        AsyncMock(return_value=_team_json(team_id=team_id)),
    )
    prisma_client: Final = _prisma_client_with_a_read_replica()
    await see_on_the_writer(team_id, prisma_client)

    team: Final = await _look_up_team_for_auth(team_id, prisma_client)

    assert team.team_id == team_id


@pytest.mark.asyncio
async def test_a_team_an_earlier_read_found_is_found_on_the_writer_once_the_read_replica_misses_it(
    monkeypatch: pytest.MonkeyPatch,
):
    team_id: Final = "team-read-while-the-replica-was-down"
    _install_store(
        monkeypatch,
        RustTeamRepository,
        AsyncMock(side_effect=[_team_json(team_id=team_id), None]),
        AsyncMock(return_value=_team_json(team_id=team_id)),
    )
    prisma_client: Final = _prisma_client_with_a_read_replica()
    await _get_team_db_check(team_id=team_id, prisma_client=prisma_client)

    team: Final = await _look_up_team_for_auth(team_id, prisma_client)

    assert team.team_id == team_id


@pytest.mark.asyncio
async def test_a_writer_miss_that_started_before_another_request_created_the_team_does_not_hide_it(
    monkeypatch: pytest.MonkeyPatch,
):
    team_id: Final = "team-created-during-a-slower-writer-miss"
    prisma_client: Final = _prisma_client_with_a_read_replica()

    async def miss_while_another_request_creates_the_team() -> None:
        await _create_team_on_upsert(team_id, prisma_client)

    async def find_the_team() -> str:
        return _team_json(team_id=team_id)

    writer_answers: Final = iter((miss_while_another_request_creates_the_team, find_the_team))

    async def read_on_the_writer(*_args: object, **_kwargs: object) -> str | None:
        return await next(writer_answers)()

    _install_store(
        monkeypatch, RustTeamRepository, AsyncMock(return_value=None), AsyncMock(side_effect=read_on_the_writer)
    )
    with pytest.raises(auth_checks.TeamNotFoundError):
        await _read_team_on_the_writer(team_id, prisma_client)

    team: Final = await _look_up_team_for_auth(team_id, prisma_client)

    assert team.team_id == team_id


@pytest.mark.asyncio
async def test_a_team_no_database_has_is_looked_up_only_on_the_read_replica(monkeypatch: pytest.MonkeyPatch):
    reader: Final = AsyncMock(return_value=None)
    writer: Final = AsyncMock(return_value=None)
    _install_store(monkeypatch, RustTeamRepository, reader, writer)

    with pytest.raises(auth_checks.TeamNotFoundError):
        await _look_up_team_for_auth("idp-group-that-is-not-a-team", _prisma_client_with_a_read_replica())

    assert (reader.await_count, writer.await_count) == (1, 0)


@pytest.mark.asyncio
async def test_a_team_the_read_replica_does_not_have_is_not_found_while_the_writer_is_down(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_store(
        monkeypatch,
        RustTeamRepository,
        AsyncMock(return_value=None),
        AsyncMock(side_effect=native_database_failure("unreachable")),
    )

    with pytest.raises(auth_checks.TeamNotFoundError):
        await _look_up_team_for_auth("idp-group-while-the-writer-is-down", _prisma_client_with_a_read_replica())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "read_replica", "writer_reads_after_the_delete"),
    [("team-deleted-on-one-database", False, 0), ("team-deleted-behind-a-read-replica", True, 1)],
    ids=["one-database", "replica"],
)
async def test_a_team_deleted_since_this_worker_saw_it_on_the_writer_is_looked_up_there_at_most_once_more(
    monkeypatch: pytest.MonkeyPatch, team_id: str, read_replica: bool, writer_reads_after_the_delete: int
):
    reader: Final = AsyncMock(return_value=None)
    writer: Final = AsyncMock(side_effect=[_team_json(team_id=team_id), None, None])
    _install_store(monkeypatch, RustTeamRepository, reader, writer)
    prisma_client: Final = _prisma_client_with_a_read_replica() if read_replica else MagicMock()
    await _read_team_on_the_writer(team_id, prisma_client)

    for _ in range(2):
        with pytest.raises(auth_checks.TeamNotFoundError):
            await _look_up_team_for_auth(team_id, prisma_client)

    assert (reader.await_count, writer.await_count - 1) == (2, writer_reads_after_the_delete)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_writer", [False, True], ids=["reader", "writer"])
async def test_a_team_read_that_loses_its_connection_is_retried_once_on_the_same_database(
    monkeypatch: pytest.MonkeyPatch, use_writer: bool
):
    flaky: Final = AsyncMock(side_effect=[native_database_failure("unreachable"), _team_json(team_id="team-a")])
    other: Final = AsyncMock(return_value=None)
    _install_store(monkeypatch, RustTeamRepository, other if use_writer else flaky, flaky if use_writer else other)

    team: Final = await _get_team_db_check(team_id="team-a", prisma_client=MagicMock(), use_writer=use_writer)

    assert team is not None
    assert (team.team_id, flaky.await_count, other.await_count) == ("team-a", 2, 0)


@pytest.mark.asyncio
async def test_a_team_read_that_loses_its_connection_twice_raises_the_retry_failure(monkeypatch: pytest.MonkeyPatch):
    retry_failure: Final = native_database_failure("unreachable")
    reads: Final = AsyncMock(
        side_effect=[native_database_failure("unreachable"), retry_failure, _team_json(team_id="team-a")]
    )
    _install_store(monkeypatch, RustTeamRepository, reads)

    with pytest.raises(RustDatabaseFailure) as raised:
        await _get_team_db_check(team_id="team-a", prisma_client=MagicMock())

    assert (raised.value is retry_failure, reads.await_count) == (True, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["capacity", "other"])
async def test_a_team_read_that_fails_with_its_connection_intact_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, kind: Literal["capacity", "other"]
):
    failure: Final = native_database_failure(kind)
    reads: Final = AsyncMock(side_effect=[failure, _team_json(team_id="team-a")])
    _install_store(monkeypatch, RustTeamRepository, reads)

    with pytest.raises(RustDatabaseFailure) as raised:
        await _get_team_db_check(team_id="team-a", prisma_client=MagicMock())

    assert (raised.value is failure, reads.await_count) == (True, 1)


async def _lose_the_connection_late(**kwargs: object) -> None:
    await asyncio.sleep(PROXY_DB_LOOKUP_DEADLINE_SECONDS * 0.75)
    raise native_database_failure("unreachable")


def test_a_team_read_and_its_retry_share_one_lookup_deadline(_clear_db_lookup_stall, monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.db.db_lookup_gate import DBLookupDeadlineExceeded

    async def scenario(loop: AutojumpClockLoop) -> None:
        attempts: Final = iter((_lose_the_connection_late, _stall_forever))

        async def read(team_id: str) -> None:
            await next(attempts)()

        reads: Final = AsyncMock(side_effect=read)
        _install_store(monkeypatch, RustTeamRepository, reads)
        started: Final = loop.time()

        with pytest.raises(DBLookupDeadlineExceeded):
            await _get_team_db_check(team_id="team-a", prisma_client=MagicMock())

        assert (loop.time() - started, reads.await_count) == (pytest.approx(PROXY_DB_LOOKUP_DEADLINE_SECONDS), 2)

    _run_on_autojump_clock(scenario)


# Vector Store Auth Check Tests


@pytest.mark.asyncio
@pytest.mark.parametrize("prisma_client", [None, MagicMock()], ids=["no-prisma-client", "no-vector-stores-to-run"])
async def test_vector_store_access_check_early_returns(prisma_client):
    """Test vector_store_access_check returns True for early exit conditions"""
    request_body = {"messages": [{"role": "user", "content": "test"}]}

    with patch("litellm.proxy.proxy_server.prisma_client", prisma_client):
        result = await vector_store_access_check(
            request_body=request_body,
            team_object=None,
            valid_token=None,
        )

    assert result is True


@pytest.mark.asyncio
async def test_vector_store_access_check_skips_db_lookup_when_no_vector_stores_requested(
    rust_auth_stores: RustAuthStores,
):
    """A plain request names no vector store, so no object permission DB lookup should happen."""
    valid_token = UserAPIKeyAuth(token="test-token", object_permission_id="perm-123")
    team_object = MagicMock()
    team_object.object_permission_id = "team-permission"

    mock_prisma_client = MagicMock()

    with patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
        "litellm.proxy.proxy_server.prisma_client", mock_prisma_client
    ):
        result = await vector_store_access_check(
            request_body={"messages": [{"role": "user", "content": "test"}]},
            team_object=team_object,
            valid_token=valid_token,
        )

    assert result is True
    assert rust_auth_stores.object_permission.lookups == []


@pytest.mark.parametrize(
    "object_permissions,vector_store_ids,should_raise,error_type",
    [
        (None, ["store-1"], False, None),  # None permissions - should pass
        (
            {"vector_stores": []},
            ["store-1"],
            False,
            None,
        ),  # Empty vector_stores - should pass (access to all)
        (
            {"vector_stores": ["store-1", "store-2"]},
            ["store-1"],
            False,
            None,
        ),  # Has access
        (
            {"vector_stores": ["store-1", "store-2"]},
            ["store-3"],
            True,
            ProxyErrorTypes.key_vector_store_access_denied,
        ),  # No access
        (
            {"vector_stores": ["store-1"]},
            ["store-1", "store-3"],
            True,
            ProxyErrorTypes.team_vector_store_access_denied,
        ),  # Partial access
    ],
)
def test_can_object_call_vector_stores_scenarios(object_permissions, vector_store_ids, should_raise, error_type):
    """Test _can_object_call_vector_stores with various permission scenarios"""
    # Convert dict to object if not None
    if object_permissions is not None:
        mock_permissions = MagicMock()
        mock_permissions.vector_stores = object_permissions["vector_stores"]
        object_permissions = mock_permissions

    object_type = "key" if error_type == ProxyErrorTypes.key_vector_store_access_denied else "team"

    if should_raise:
        with pytest.raises(ProxyException) as exc_info:
            _can_object_call_vector_stores(
                object_type=object_type,
                vector_store_ids_to_run=vector_store_ids,
                object_permissions=object_permissions,
            )
        assert exc_info.value.type == error_type
    else:
        result = _can_object_call_vector_stores(
            object_type=object_type,
            vector_store_ids_to_run=vector_store_ids,
            object_permissions=object_permissions,
        )
        assert result is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_vector_store_id,expected_error_type",
    [
        ("KBOTHERTEAM99", ProxyErrorTypes.team_vector_store_access_denied),
        ("KBALLOWED123", None),
    ],
)
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_vector_store_access_check_enforces_team_allowlist_for_rag_query(
    requested_vector_store_id: str,
    expected_error_type: ProxyErrorTypes | None,
    vector_store_registry: VectorStoreRegistry | None,
    rust_auth_stores: RustAuthStores,
):
    """
    /v1/rag/query carries its vector store in retrieval_config.vector_store_id,
    not in tools[].vector_store_ids. The team allowlist must apply either way.
    """
    request_body = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "what is in this KB?"}],
        "retrieval_config": {
            "vector_store_id": requested_vector_store_id,
            "custom_llm_provider": "bedrock",
        },
    }
    valid_token = UserAPIKeyAuth(token="team-test-token", object_permission_id=None)

    team_object = LiteLLM_TeamTable(team_id="team-1", object_permission_id="team-permission")

    mock_prisma_client = MagicMock()
    team_permissions = LiteLLM_ObjectPermissionTable(
        object_permission_id="team-permission", vector_stores=["KBALLOWED123"]
    )
    rust_auth_stores.object_permission.seed("team-permission", team_permissions)

    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma_client),
        patch("litellm.vector_store_registry", vector_store_registry),
    ):
        if expected_error_type is None:
            result = await vector_store_access_check(
                request_body=request_body,
                team_object=team_object,
                valid_token=valid_token,
            )
            assert result is True
            return

        with pytest.raises(ProxyException) as exc_info:
            await vector_store_access_check(
                request_body=request_body,
                team_object=team_object,
                valid_token=valid_token,
            )

    assert exc_info.value.type == expected_error_type


def _file_search_tool_request(vector_store_id: str) -> dict[str, object]:
    return {
        "model": "gpt-5.4-mini",
        "input": "what is in this store?",
        "tools": [{"type": "file_search", "vector_store_ids": [vector_store_id]}],
    }


def _file_search_tool_string_id_request(vector_store_id: str) -> dict[str, object]:
    return {
        "model": "gpt-5.4-mini",
        "input": "what is in this store?",
        "tools": [{"type": "file_search", "vector_store_ids": vector_store_id}],
    }


def _vector_store_ids_request(vector_store_id: str) -> dict[str, object]:
    return {
        "model": "gpt-5.4-mini",
        "messages": [{"role": "user", "content": "what is in this store?"}],
        "vector_store_ids": [vector_store_id],
    }


def _drop_params_request(vector_store_ids: object) -> dict[str, object]:
    return {
        "model": "gpt-5.4-mini",
        "messages": [{"role": "user", "content": "what is in this store?"}],
        "drop_params": True,
        "vector_store_ids": vector_store_ids,
    }


def _allowlist(object_permission_id: str, vector_stores: list[str] | None) -> LiteLLM_ObjectPermissionTable | None:
    if vector_stores is None:
        return None
    return LiteLLM_ObjectPermissionTable(object_permission_id=object_permission_id, vector_stores=vector_stores)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_vector_stores", "team_vector_stores", "request_body", "denied_by"),
    [
        pytest.param(
            None,
            ["vs_allowed"],
            _file_search_tool_request("vs_other_team"),
            ProxyErrorTypes.team_vector_store_access_denied,
            id="team-file-search-tool-other-store",
        ),
        pytest.param(None, ["vs_allowed"], _file_search_tool_request("vs_allowed"), None, id="team-file-search-tool"),
        pytest.param(
            ["vs_allowed"],
            None,
            _vector_store_ids_request("vs_other_team"),
            ProxyErrorTypes.key_vector_store_access_denied,
            id="key-vector-store-ids-other-store",
        ),
        pytest.param(["vs_allowed"], None, _vector_store_ids_request("vs_allowed"), None, id="key-vector-store-ids"),
        pytest.param(
            None,
            ["vs_allowed"],
            _file_search_tool_string_id_request("vs_other_team"),
            ProxyErrorTypes.team_vector_store_access_denied,
            id="team-file-search-tool-string-id-other-store",
        ),
        pytest.param(
            None,
            None,
            _file_search_tool_string_id_request("vs_other_team"),
            None,
            id="unrestricted-file-search-tool-string-id",
        ),
        pytest.param(
            None,
            ["vs_allowed"],
            _drop_params_request(["vs_other_team", {"id": "vs_allowed"}]),
            ProxyErrorTypes.team_vector_store_access_denied,
            id="team-drop-params-list-with-an-object-other-store",
        ),
        pytest.param(
            None,
            ["vs_allowed"],
            {
                **_file_search_tool_request("vs_other_team"),
                "tools": [{"type": "file_search", "vector_store_ids": ["vs_other_team", 1]}],
            },
            ProxyErrorTypes.team_vector_store_access_denied,
            id="team-file-search-tool-with-an-int-other-store",
        ),
        pytest.param(
            None,
            ["vs_allowed"],
            {
                **_vector_store_ids_request("vs_other_team"),
                "additional_drop_params": ["vector_store_ids"],
                "vector_store_ids": {"vs_other_team": True},
            },
            None,
            id="team-additional-drop-params-object-names-no-store",
        ),
        pytest.param(
            None,
            ["vs_allowed"],
            _drop_params_request({"vs_other_team": True}),
            None,
            id="team-drop-params-object-names-no-store",
        ),
    ],
)
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_vector_store_access_check_enforces_allowlists_on_the_stores_the_request_names(
    key_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None,
    request_body: dict[str, object],
    denied_by: ProxyErrorTypes | None,
    vector_store_registry: VectorStoreRegistry | None,
) -> None:
    valid_token: Final = UserAPIKeyAuth(
        token="team-a-key",
        team_id="team-a",
        object_permission_id="key-permission",
        object_permission=_allowlist("key-permission", key_vector_stores),
    )
    team_object: Final = LiteLLM_TeamTable(
        team_id="team-a",
        object_permission_id="team-permission",
        object_permission=_allowlist("team-permission", team_vector_stores),
    )
    with (
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", vector_store_registry
        ),
    ):
        await _assert_rag_query_outcome(
            vector_store_access_check(request_body=request_body, team_object=team_object, valid_token=valid_token),
            denied_by,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project_vector_stores,requested_store,denied_by",
    [
        (["vs-allowed"], "vs-private", ProxyErrorTypes.project_vector_store_access_denied),
        (["vs-allowed"], "vs-allowed", None),
        ([], "vs-private", None),
        (None, "vs-private", None),
    ],
    ids=["project-denies-private", "project-allows-listed", "project-empty-allows-all", "project-none-allows-all"],
)
async def test_vector_store_access_check_enforces_project_allowlist(
    project_vector_stores: list[str] | None,
    requested_store: str,
    denied_by: ProxyErrorTypes | None,
) -> None:
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj

    valid_token: Final = UserAPIKeyAuth(
        token="project-bound-key",
        project_id="proj-1",
        object_permission_id="key-permission",
        object_permission=_allowlist("key-permission", ["vs-allowed", "vs-private"]),
    )
    project_object: Final = LiteLLM_ProjectTableCachedObj(
        project_id="proj-1",
        object_permission_id="proj-permission" if project_vector_stores is not None else None,
        object_permission=_allowlist("proj-permission", project_vector_stores)
        if project_vector_stores is not None
        else None,
    )
    request_body: Final[dict[str, object]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "lookup"}],
        "retrieval_config": {"vector_store_id": requested_store},
    }
    with (
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", VectorStoreRegistry()
        ),
    ):
        await _assert_rag_query_outcome(
            vector_store_access_check(
                request_body=request_body,
                team_object=None,
                valid_token=valid_token,
                project_object=project_object,
            ),
            denied_by,
        )


@pytest.mark.asyncio
async def test_vector_store_access_check_rejects_malformed_ids_when_project_restricts() -> None:
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj

    valid_token: Final = UserAPIKeyAuth(token="project-bound-key", project_id="proj-1")
    project_object: Final = LiteLLM_ProjectTableCachedObj(
        project_id="proj-1",
        object_permission_id="proj-permission",
        object_permission=_allowlist("proj-permission", ["vs-allowed"]),
    )
    request_body: Final[dict[str, object]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "lookup"}],
        "vector_store_ids": 7,
    }
    with (
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", VectorStoreRegistry()
        ),
    ):
        with pytest.raises(ProxyException) as exc_info:
            await vector_store_access_check(
                request_body=request_body,
                team_object=None,
                valid_token=valid_token,
                project_object=project_object,
                llm_router=_gpt_4o_mini_router({}),
            )
    assert exc_info.value.code == "400"
    assert exc_info.value.type == "invalid_request_error"


@pytest.mark.asyncio
async def test_vector_store_access_check_fails_closed_when_project_permission_unreadable() -> None:
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj

    valid_token: Final = UserAPIKeyAuth(token="project-bound-key", project_id="proj-1")
    project_object: Final = LiteLLM_ProjectTableCachedObj(
        project_id="proj-1",
        object_permission_id="proj-permission",
        object_permission=None,
    )
    request_body: Final[dict[str, object]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "lookup"}],
        "retrieval_config": {"vector_store_id": "vs-private"},
    }
    failing_prisma: Final = MagicMock()
    failing_prisma.db.litellm_objectpermissiontable.find_unique = AsyncMock(side_effect=RuntimeError("db down"))
    with (
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", failing_prisma
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", VectorStoreRegistry()
        ),
    ):
        await _assert_rag_query_outcome(
            vector_store_access_check(
                request_body=request_body,
                team_object=None,
                valid_token=valid_token,
                project_object=project_object,
            ),
            ProxyErrorTypes.project_vector_store_access_denied,
        )


@pytest.mark.asyncio
async def test_vector_store_access_check_fails_closed_when_project_row_missing() -> None:
    valid_token: Final = UserAPIKeyAuth(token="project-bound-key", project_id="proj-1")
    request_body: Final[dict[str, object]] = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "lookup"}],
        "retrieval_config": {"vector_store_id": "vs-private"},
    }
    with (
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", VectorStoreRegistry()
        ),
    ):
        await _assert_rag_query_outcome(
            vector_store_access_check(
                request_body=request_body,
                team_object=None,
                valid_token=valid_token,
                project_object=None,
            ),
            ProxyErrorTypes.project_vector_store_access_denied,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_litellm_settings_drop_params_skips_a_malformed_vector_store_ids(
    vector_store_registry: VectorStoreRegistry | None,
) -> None:
    with patch("litellm.drop_params", True):  # test-quality-ok: litellm_settings.drop_params is this module global
        assert await _common_checks_for_rag_query(
            {},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=["KBSTOREA"]),
            request_body={
                "model": "gpt-4o-mini",
                "input": "what is in this KB?",
                "vector_store_ids": {"KBSTOREB": True},
            },
            vector_store_registry=vector_store_registry,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_params",
    [{"drop_params": True}, {"additional_drop_params": ["vector_store_ids"]}],
    ids=["drop-params", "additional-drop-params"],
)
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_a_deployment_that_drops_vector_store_ids_skips_a_malformed_one(
    deployment_params: Mapping[str, object], vector_store_registry: VectorStoreRegistry | None
) -> None:
    assert await _common_checks_for_rag_query(
        {},
        _virtual_key(object_permission_id="key-permission"),
        SimpleNamespace(vector_stores=["KBSTOREA"]),
        request_body={"model": "gpt-4o-mini", "input": "what is in this KB?", "vector_store_ids": ["KBSTOREA", 1]},
        vector_store_registry=vector_store_registry,
        llm_router=_gpt_4o_mini_router(deployment_params),
    )


_KEY_DENIED: Final = ProxyErrorTypes.key_vector_store_access_denied
_TEAM_DENIED: Final = ProxyErrorTypes.team_vector_store_access_denied
_USER_DENIED: Final = ProxyErrorTypes.user_vector_store_access_denied


def _virtual_key(
    object_permission_id: str | None = None,
    api_key: str = "sk-standalone",
    user_role: LitellmUserRoles | None = None,
    team_id: str | None = None,
) -> UserAPIKeyAuth:
    key: Final = UserAPIKeyAuth(
        api_key=api_key,
        user_id="key-owner",
        user_role=user_role,
        team_id=team_id,
        object_permission_id=object_permission_id,
    )
    key.via_virtual_key = True
    return key


def _permission_row(
    object_permission_id: str, permission: SimpleNamespace | LiteLLM_ObjectPermissionTable | None
) -> LiteLLM_ObjectPermissionTable | None:
    if isinstance(permission, SimpleNamespace):
        return LiteLLM_ObjectPermissionTable(
            object_permission_id=object_permission_id, vector_stores=permission.vector_stores
        )
    return permission


async def _common_checks_for_rag_query(
    general_settings: Mapping[str, object],
    valid_token: UserAPIKeyAuth,
    key_permission: SimpleNamespace | None,
    team_object: LiteLLM_TeamTable | None = None,
    team_permission: SimpleNamespace | None = None,
    user_object: LiteLLM_UserTable | None = None,
    user_permission: SimpleNamespace | LiteLLM_ObjectPermissionTable | None = None,
    request_body: Mapping[str, object] | None = None,
    user_api_key_cache: UserApiKeyCache | None = None,
    vector_store_registry: VectorStoreRegistry | None = None,
    llm_router: "Router | None" = None,
) -> bool:
    permissions: Final = {
        "key-permission": _permission_row("key-permission", key_permission),
        "team-permission": _permission_row("team-permission", team_permission),
        "user-permission": _permission_row("user-permission", user_permission),
    }
    mock_prisma_client: Final = MagicMock()
    body: Final = (
        dict(request_body)
        if request_body is not None
        else {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "what is in this KB?"}],
            "retrieval_config": {"vector_store_id": "KBSTOREA", "custom_llm_provider": "bedrock"},
        }
    )
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        patch(  # test-quality-ok: production auth reads these module globals; no dependency injection seam exists
            "litellm.proxy.proxy_server.prisma_client", mock_prisma_client
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.vector_store_registry", vector_store_registry
        ),
        patch(  # test-quality-ok: production auth reads this module global; no dependency injection seam exists
            "litellm.proxy.proxy_server.user_api_key_cache",
            UserApiKeyCache() if user_api_key_cache is None else user_api_key_cache,
        ),
    ):
        stores: Final = install_rust_auth_stores(monkeypatch)
        for permission_id, permission_row in permissions.items():
            if permission_row is not None:
                stores.object_permission.seed(permission_id, permission_row)
        return await common_checks(
            request_body=body,
            team_object=team_object,
            user_object=user_object,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings=dict(general_settings),
            route="/v1/rag/query",
            llm_router=llm_router,
            proxy_logging_obj=MagicMock(),
            valid_token=valid_token,
            request=MagicMock(spec=Request),
        )


def _gpt_4o_mini_router(litellm_params: Mapping[str, object]) -> "Router":
    return litellm.Router(
        model_list=[
            {
                "model_name": "gpt-4o-mini",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test", **litellm_params},
            }
        ]
    )


async def _assert_rag_query_outcome(request: Awaitable[bool], denied_by: ProxyErrorTypes | None) -> None:
    if denied_by is None:
        assert await request is True
        return
    with pytest.raises(ProxyException) as exc_info:
        await request
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (denied_by, "vector_store", "401")


async def _team_key_rag_query(
    general_settings: Mapping[str, object],
    key_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None,
    user_object: LiteLLM_UserTable | None = None,
) -> bool:
    return await _common_checks_for_rag_query(
        general_settings,
        _virtual_key(object_permission_id=None if key_vector_stores is None else "key-permission", team_id="team-1"),
        None if key_vector_stores is None else SimpleNamespace(vector_stores=key_vector_stores),
        LiteLLM_TeamTable(
            team_id="team-1", object_permission_id=None if team_vector_stores is None else "team-permission"
        ),
        None if team_vector_stores is None else SimpleNamespace(vector_stores=team_vector_stores),
        user_object,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "denied_by"),
    [
        ({}, None),
        ({"vector_store_deny_by_default": False}, None),
        ({"vector_store_deny_by_default": True}, _KEY_DENIED),
    ],
    ids=["flag-omitted", "flag-false", "flag-true"],
)
async def test_standalone_key_without_vector_store_permission_follows_deny_by_default(
    general_settings: Mapping[str, object], denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(_common_checks_for_rag_query(general_settings, _virtual_key(), None), denied_by)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deny_by_default", "vector_stores", "denied_by"),
    [
        (True, [], _KEY_DENIED),
        (True, ["KBSTOREA"], None),
        (True, ["KBSTOREB"], _KEY_DENIED),
        (True, None, _KEY_DENIED),
        (False, ["KBSTOREB"], _KEY_DENIED),
    ],
    ids=["enabled-empty", "enabled-contains", "enabled-excludes", "enabled-null", "disabled-excludes"],
)
async def test_standalone_key_vector_store_permission_record_under_deny_by_default(
    deny_by_default: bool, vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=vector_stores),
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_by_default", [False, True], ids=["flag-false", "flag-true"])
async def test_master_key_rag_query_is_unchanged_by_deny_by_default(deny_by_default: bool):
    master_key: Final = _virtual_key(api_key=LITELLM_PROXY_MASTER_KEY_ALIAS, user_role=LitellmUserRoles.PROXY_ADMIN)

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query({"vector_store_deny_by_default": deny_by_default}, master_key, None), None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "vector_stores", "denied_by"),
    [
        ({}, None, None),
        ({"vector_store_deny_by_default": False}, None, None),
        ({"vector_store_deny_by_default": False}, ["KBSTOREB"], _KEY_DENIED),
    ],
    ids=["flag-omitted-no-record", "flag-false-no-record", "flag-false-excludes"],
)
async def test_proxy_admin_virtual_key_keeps_flag_off_vector_store_behavior(
    general_settings: Mapping[str, object], vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    admin_key: Final = _virtual_key(
        object_permission_id=None if vector_stores is None else "key-permission", user_role=LitellmUserRoles.PROXY_ADMIN
    )
    key_permission: Final = None if vector_stores is None else SimpleNamespace(vector_stores=vector_stores)

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(general_settings, admin_key, key_permission), denied_by
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_vector_stores", "team_vector_stores", "denied_by"),
    [
        (["KBSTOREA"], ["KBSTOREA"], None),
        (None, ["KBSTOREA"], _KEY_DENIED),
        ([], ["KBSTOREA"], _KEY_DENIED),
        (["KBSTOREA"], None, _TEAM_DENIED),
        (["KBSTOREA"], [], _TEAM_DENIED),
        (["KBSTOREB"], ["KBSTOREA"], _KEY_DENIED),
        (["KBSTOREA"], ["KBSTOREB"], _TEAM_DENIED),
    ],
    ids=["both-grant", "key-no-record", "key-empty", "team-no-record", "team-empty", "key-excludes", "team-excludes"],
)
async def test_team_key_requires_key_and_team_grant_under_deny_by_default(
    key_vector_stores: list[str] | None, team_vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _team_key_rag_query({"vector_store_deny_by_default": True}, key_vector_stores, team_vector_stores), denied_by
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "key_vector_stores", "team_vector_stores", "denied_by"),
    [
        ({}, [], ["KBSTOREA"], None),
        ({"vector_store_deny_by_default": False}, [], ["KBSTOREA"], None),
        ({"vector_store_deny_by_default": False}, None, None, None),
        ({"vector_store_deny_by_default": False}, ["KBSTOREB"], ["KBSTOREA"], _KEY_DENIED),
        ({"vector_store_deny_by_default": False}, ["KBSTOREA"], ["KBSTOREB"], _TEAM_DENIED),
    ],
    ids=["omitted-key-empty", "false-key-empty", "false-no-records", "false-key-excludes", "false-team-excludes"],
)
async def test_team_key_keeps_legacy_vector_store_behavior_when_flag_off(
    general_settings: Mapping[str, object],
    key_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None,
    denied_by: ProxyErrorTypes | None,
):
    await _assert_rag_query_outcome(
        _team_key_rag_query(general_settings, key_vector_stores, team_vector_stores), denied_by
    )


@pytest.mark.asyncio
async def test_user_owned_team_key_without_key_grant_is_denied_despite_team_membership():
    team_member: Final = LiteLLM_UserTable(
        user_id="key-owner", teams=["team-1"], user_role=LitellmUserRoles.INTERNAL_USER
    )

    await _assert_rag_query_outcome(
        _team_key_rag_query({"vector_store_deny_by_default": True}, [], ["KBSTOREA"], team_member), _KEY_DENIED
    )


def _user_row(user_vector_stores: list[str] | None, teams: tuple[str, ...] = ()) -> LiteLLM_UserTable:
    return LiteLLM_UserTable(
        user_id="user-1",
        teams=list(teams),
        user_role=LitellmUserRoles.INTERNAL_USER,
        object_permission_id=None if user_vector_stores is None else "user-permission",
    )


async def _keyless_rag_query(
    general_settings: Mapping[str, object],
    user_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None = None,
    team_id: str | None = None,
    user_permission: LiteLLM_ObjectPermissionTable | None = None,
) -> bool:
    return await _common_checks_for_rag_query(
        general_settings,
        UserAPIKeyAuth(user_id="user-1", team_id=team_id, user_role=LitellmUserRoles.INTERNAL_USER),
        None,
        None
        if team_id is None
        else LiteLLM_TeamTable(
            team_id=team_id, object_permission_id=None if team_vector_stores is None else "team-permission"
        ),
        None if team_vector_stores is None else SimpleNamespace(vector_stores=team_vector_stores),
        _user_row(user_vector_stores, teams=() if team_id is None else (team_id,)),
        user_permission or (None if user_vector_stores is None else SimpleNamespace(vector_stores=user_vector_stores)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_vector_stores", "denied_by"),
    [(["KBSTOREA"], None), (["KBSTOREB"], _USER_DENIED), ([], _USER_DENIED), (None, _USER_DENIED)],
    ids=["user-grants", "user-excludes", "user-empty", "user-no-record"],
)
async def test_keyless_user_without_team_needs_user_grant_under_deny_by_default(
    user_vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _keyless_rag_query({"vector_store_deny_by_default": True}, user_vector_stores), denied_by
    )


@pytest.mark.asyncio
async def test_keyless_user_null_vector_store_list_grants_nothing_under_deny_by_default():
    null_list: Final = LiteLLM_ObjectPermissionTable(object_permission_id="user-permission", vector_stores=None)

    await _assert_rag_query_outcome(
        _keyless_rag_query({"vector_store_deny_by_default": True}, [], user_permission=null_list), _USER_DENIED
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "user_vector_stores"),
    [({}, ["KBSTOREB"]), ({"vector_store_deny_by_default": False}, ["KBSTOREB"]), ({}, None)],
    ids=["omitted-user-excludes", "false-user-excludes", "omitted-user-no-record"],
)
async def test_keyless_user_keeps_legacy_vector_store_behavior_when_flag_off(
    general_settings: Mapping[str, object], user_vector_stores: list[str] | None
):
    await _assert_rag_query_outcome(_keyless_rag_query(general_settings, user_vector_stores), None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_vector_stores", "user_vector_stores", "denied_by"),
    [
        (["KBSTOREA"], [], None),
        (["KBSTOREB"], ["KBSTOREA"], _TEAM_DENIED),
        ([], ["KBSTOREA"], _TEAM_DENIED),
        (None, ["KBSTOREA"], _TEAM_DENIED),
    ],
    ids=["team-grants-user-empty", "team-excludes-user-grants", "team-empty-user-grants", "team-no-record-user-grants"],
)
async def test_keyless_team_member_needs_only_team_grant_under_deny_by_default(
    team_vector_stores: list[str] | None, user_vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _keyless_rag_query({"vector_store_deny_by_default": True}, user_vector_stores, team_vector_stores, "team-1"),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_id", "denied_by"),
    [("team-1", None), (None, None)],
    ids=["session-on-team-uses-team-grant", "session-without-team-uses-user-grant"],
)
async def test_session_token_is_not_a_virtual_key_under_deny_by_default(
    team_id: str | None, denied_by: ProxyErrorTypes | None
):
    session: Final = UserAPIKeyAuth(
        api_key="hashed-session-token",
        user_id="user-1",
        team_id=team_id,
        user_role=LitellmUserRoles.INTERNAL_USER,
        is_session_token=True,
    )
    session.via_virtual_key = True

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            session,
            None,
            None if team_id is None else LiteLLM_TeamTable(team_id=team_id, object_permission_id="team-permission"),
            SimpleNamespace(vector_stores=["KBSTOREA"]),
            _user_row(["KBSTOREA"] if team_id is None else []),
            SimpleNamespace(vector_stores=["KBSTOREA"] if team_id is None else []),
        ),
        denied_by,
    )


@pytest.mark.asyncio
async def test_user_owned_standalone_key_cannot_use_owner_grants_under_deny_by_default():
    owner: Final = LiteLLM_UserTable(
        user_id="key-owner", user_role=LitellmUserRoles.INTERNAL_USER, object_permission_id="user-permission"
    )

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            _virtual_key(),
            None,
            user_object=owner,
            user_permission=SimpleNamespace(vector_stores=["KBSTOREA"]),
        ),
        _KEY_DENIED,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deny_by_default", "key_vector_stores", "denied_by"),
    [
        (True, ["KBSTOREA", "KBSTOREB"], None),
        (True, ["KBSTOREA"], _KEY_DENIED),
        (True, ["KBSTOREB"], _KEY_DENIED),
        (False, ["KBSTOREA"], _KEY_DENIED),
    ],
    ids=["enabled-grants-both", "enabled-missing-second", "enabled-missing-first", "disabled-missing-second"],
)
async def test_every_requested_vector_store_needs_a_grant(
    deny_by_default: bool, key_vector_stores: list[str], denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=key_vector_stores),
            request_body={
                "model": "gpt-4o-mini",
                "messages": [{"role": "user", "content": "what is in these KBs?"}],
                "tools": [{"type": "file_search", "vector_store_ids": ["KBSTOREB"]}],
                "retrieval_config": {"vector_store_id": "KBSTOREA", "custom_llm_provider": "bedrock"},
            },
            vector_store_registry=VectorStoreRegistry(),
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "valid_token",
    [_virtual_key(), UserAPIKeyAuth(user_id="user-1", user_role=LitellmUserRoles.INTERNAL_USER)],
    ids=["standalone-key", "keyless-user"],
)
async def test_request_without_vector_stores_is_unaffected_by_deny_by_default(valid_token: UserAPIKeyAuth):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            valid_token,
            None,
            user_object=_user_row(None),
            request_body={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]},
            vector_store_registry=VectorStoreRegistry(),
        ),
        None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        {"query": "what is in this KB?", "vector_store_id": "KBSTOREA", "vector_store_ids": ["KBSTOREA"]},
        {
            "model": "gpt-4o-mini",
            "input": "what is in this KB?",
            "tools": [{"type": "file_search", "vector_store_ids": ["KBSTOREA"]}],
        },
    ],
    ids=["vector-store-search-route", "responses-file-search"],
)
@pytest.mark.parametrize(
    ("deny_by_default", "key_vector_stores", "denied_by"),
    [(True, None, _KEY_DENIED), (True, ["KBSTOREA"], None), (False, None, None)],
    ids=["enabled-no-grant", "enabled-grant", "disabled-no-grant"],
)
async def test_deny_by_default_reads_requested_vector_stores_without_a_registry(
    request_body: Mapping[str, object],
    deny_by_default: bool,
    key_vector_stores: list[str] | None,
    denied_by: ProxyErrorTypes | None,
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id=None if key_vector_stores is None else "key-permission"),
            None if key_vector_stores is None else SimpleNamespace(vector_stores=key_vector_stores),
            request_body=request_body,
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_body", "key_vector_stores", "denied_by"),
    [
        ({"tools": [1]}, None, None),
        ({"tools": 1}, None, None),
        ({"tools": [{"type": "file_search", "vector_store_ids": None}]}, None, None),
        ({"tools": [1, {"type": "file_search", "vector_store_ids": ["KBSTOREA"]}]}, ["KBSTOREA"], None),
        ({"tools": [1, {"type": "file_search", "vector_store_ids": ["KBSTOREA"]}]}, ["KBSTOREB"], _KEY_DENIED),
    ],
    ids=["int-tool", "non-list-tools", "null-tool-ids", "int-tool-beside-granted", "int-tool-beside-ungranted"],
)
async def test_deny_by_default_ignores_tools_that_name_no_vector_store(
    request_body: Mapping[str, object], key_vector_stores: list[str] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            _virtual_key(object_permission_id=None if key_vector_stores is None else "key-permission"),
            None if key_vector_stores is None else SimpleNamespace(vector_stores=key_vector_stores),
            request_body={"model": "gpt-4o-mini", "input": "what is in this KB?", **request_body},
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_by_default", [False, True], ids=["legacy", "deny-by-default"])
@pytest.mark.parametrize(
    ("key_vector_stores", "denied_by"),
    [(["KBSTOREA"], _KEY_DENIED), (["KBSTOREB"], None)],
    ids=["ungranted", "granted"],
)
async def test_file_search_inside_additional_tools_input_item_needs_a_vector_store_grant(
    deny_by_default: bool, key_vector_stores: list[str], denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=key_vector_stores),
            request_body={
                "model": "gpt-4o-mini",
                "input": [
                    {
                        "type": "additional_tools",
                        "role": "developer",
                        "tools": [{"type": "file_search", "vector_store_ids": ["KBSTOREB"]}],
                    },
                    {"type": "message", "role": "user", "content": "what is in this KB?"},
                ],
            },
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_by_default", [False, True], ids=["legacy", "deny-by-default"])
@pytest.mark.parametrize("update_kind", ["add", "replace"])
@pytest.mark.parametrize(
    ("key_vector_stores", "denied_by"),
    [(["KBSTOREA"], _KEY_DENIED), (["KBSTOREB"], None)],
    ids=["ungranted", "granted"],
)
async def test_file_search_inside_configuration_update_input_item_needs_a_vector_store_grant(
    deny_by_default: bool, update_kind: str, key_vector_stores: list[str], denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=key_vector_stores),
            request_body={
                "model": "gpt-4o-mini",
                "input": [
                    {"type": "message", "role": "user", "content": "what is in this KB?"},
                    {
                        "type": "configuration_update",
                        "tools": {
                            update_kind: [{"definition": {"type": "file_search", "vector_store_ids": ["KBSTOREB"]}}]
                        },
                    },
                ],
            },
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        {"tools": [{"type": "file_search", "vector_store_ids": "KBSTOREA"}]},
        {"tools": [{"type": "file_search", "vector_store_ids": [1]}]},
        {"vector_store_ids": "KBSTOREA"},
    ],
    ids=["string-tool-ids", "int-tool-id", "string-top-level-ids"],
)
async def test_deny_by_default_rejects_malformed_vector_store_ids_as_bad_request(request_body: Mapping[str, object]):
    with pytest.raises(ProxyException) as exc_info:
        await _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=["KBSTOREA"]),
            request_body={"model": "gpt-4o-mini", "input": "what is in this KB?", **request_body},
        )
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        "invalid_request_error",
        "vector_store_ids",
        "400",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_body",
    [
        {"vector_store_ids": {"KBSTOREB": True}},
        {"vector_store_ids": ["KBSTOREA", {"id": "KBSTOREB"}]},
        {"vector_store_ids": 7},
    ],
    ids=["object-top-level-ids", "object-top-level-id", "int-top-level-ids"],
)
@pytest.mark.parametrize(
    "general_settings", [{"vector_store_deny_by_default": True}, {}], ids=["deny-by-default", "legacy"]
)
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_malformed_vector_store_ids_are_rejected_as_bad_request(
    request_body: Mapping[str, object],
    general_settings: Mapping[str, object],
    vector_store_registry: VectorStoreRegistry | None,
):
    with pytest.raises(ProxyException) as exc_info:
        await _common_checks_for_rag_query(
            general_settings,
            _virtual_key(object_permission_id="key-permission"),
            SimpleNamespace(vector_stores=["KBSTOREA"]),
            request_body={"model": "gpt-4o-mini", "input": "what is in this KB?", **request_body},
            vector_store_registry=vector_store_registry,
            llm_router=_gpt_4o_mini_router({}),
        )
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        "invalid_request_error",
        "vector_store_ids",
        "400",
    )


_MALFORMED_TOP_LEVEL_IDS: Final = pytest.mark.parametrize(
    "vector_store_ids",
    [{"KBSTOREB": True}, ["KBSTOREA", {"id": "KBSTOREB"}], 7],
    ids=["object-top-level-ids", "object-top-level-id", "int-top-level-ids"],
)


async def _team_key_query_with_top_level_ids(
    key_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None,
    vector_store_ids: object,
    vector_store_registry: VectorStoreRegistry | None,
) -> bool:
    return await _common_checks_for_rag_query(
        {},
        _virtual_key(object_permission_id=None if key_vector_stores is None else "key-permission", team_id="team-1"),
        None if key_vector_stores is None else SimpleNamespace(vector_stores=key_vector_stores),
        LiteLLM_TeamTable(
            team_id="team-1", object_permission_id=None if team_vector_stores is None else "team-permission"
        ),
        None if team_vector_stores is None else SimpleNamespace(vector_stores=team_vector_stores),
        request_body={"model": "gpt-4o-mini", "input": "what is in this KB?", "vector_store_ids": vector_store_ids},
        vector_store_registry=vector_store_registry,
        llm_router=_gpt_4o_mini_router({}),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "vector_store_ids",
    ["KBSTOREB", {"KBSTOREB": True}, ["KBSTOREA", {"id": "KBSTOREB"}]],
    ids=["string-top-level-ids", "object-top-level-ids", "object-top-level-id"],
)
@pytest.mark.parametrize(
    ("key_vector_stores", "team_vector_stores"),
    [(None, None), ([], [])],
    ids=["no-permission-rows", "empty-allowlists"],
)
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_legacy_mode_passes_malformed_vector_store_ids_through_without_an_allowlist(
    vector_store_ids: object,
    key_vector_stores: list[str] | None,
    team_vector_stores: list[str] | None,
    vector_store_registry: VectorStoreRegistry | None,
):
    assert (
        await _team_key_query_with_top_level_ids(
            key_vector_stores, team_vector_stores, vector_store_ids, vector_store_registry
        )
        is True
    )


@pytest.mark.asyncio
@_MALFORMED_TOP_LEVEL_IDS
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_legacy_mode_rejects_malformed_vector_store_ids_under_a_team_allowlist(
    vector_store_ids: object, vector_store_registry: VectorStoreRegistry | None
):
    with pytest.raises(ProxyException) as exc_info:
        await _team_key_query_with_top_level_ids(None, ["KBSTOREA"], vector_store_ids, vector_store_registry)
    assert (exc_info.value.type, exc_info.value.param, exc_info.value.code) == (
        "invalid_request_error",
        "vector_store_ids",
        "400",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("vector_store_ids", "denied_by"), [("KBSTOREA", None), ("KBSTOREB", _TEAM_DENIED)])
@pytest.mark.parametrize("vector_store_registry", [VectorStoreRegistry(), None], ids=["registry", "no-registry"])
async def test_legacy_mode_checks_a_top_level_vector_store_ids_string_as_one_store(
    vector_store_ids: str, denied_by: ProxyErrorTypes | None, vector_store_registry: VectorStoreRegistry | None
):
    await _assert_rag_query_outcome(
        _team_key_query_with_top_level_ids(None, ["KBSTOREA"], vector_store_ids, vector_store_registry), denied_by
    )


def _managed_vector_store_id(unified_uuid: str, provider_vector_store_id: str) -> str:
    return encode_unified_id(
        generate_unified_id_string(
            resource_type="vector_store",
            unified_uuid=unified_uuid,
            target_model_names=["gpt-4o-mini"],
            provider_resource_id=provider_vector_store_id,
            model_id="deployment-1",
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_vector_stores", "requested_id", "denied_by"),
    [
        (["KBSTOREA"], _managed_vector_store_id("uuid-a", "KBSTOREA"), None),
        ([_managed_vector_store_id("uuid-a", "KBSTOREA")], "KBSTOREA", None),
        ([_managed_vector_store_id("uuid-a", "KBSTOREA")], _managed_vector_store_id("uuid-a2", "KBSTOREA"), None),
        (["KBSTOREA"], _managed_vector_store_id("uuid-b", "KBSTOREB"), _TEAM_DENIED),
        (["uuid-a"], _managed_vector_store_id("uuid-a", "KBSTOREB"), _TEAM_DENIED),
        ([_managed_vector_store_id("uuid-a", "KBSTOREA")], "KBSTOREB", _TEAM_DENIED),
        (["KBSTOREA"], "litellm_proxy:vector_store;unified_id,uuid-a;resource_id,KBSTOREA", _TEAM_DENIED),
    ],
    ids=[
        "provider-id-allows-its-managed-id",
        "managed-id-allows-its-provider-id",
        "managed-ids-for-one-provider-store",
        "managed-id-for-another-store",
        "managed-uuid-cannot-vouch-for-another-store",
        "managed-id-for-another-provider-store",
        "undecoded-managed-id-is-its-own-store",
    ],
)
@pytest.mark.parametrize("deny_by_default", [True, False], ids=["strict", "default"])
async def test_allowlist_compares_a_managed_vector_store_id_by_the_provider_store_it_names(
    team_vector_stores: list[str], requested_id: str, denied_by: ProxyErrorTypes | None, deny_by_default: bool
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission", team_id="team-1"),
            SimpleNamespace(vector_stores=[requested_id]),
            LiteLLM_TeamTable(team_id="team-1", object_permission_id="team-permission"),
            SimpleNamespace(vector_stores=team_vector_stores),
            request_body={
                "model": "gpt-4o-mini",
                "input": "what is in this KB?",
                "tools": [{"type": "file_search", "vector_store_ids": [requested_id]}],
            },
        ),
        denied_by,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_body", "denied_by"),
    [
        ({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}, None),
        (None, _KEY_DENIED),
    ],
    ids=["no-vector-store", "ungranted-vector-store"],
)
@pytest.mark.parametrize("flag_value", [None, "enabled"], ids=["null", "string"])
async def test_invalid_deny_by_default_value_only_denies_vector_store_requests(
    flag_value: object, request_body: Mapping[str, object] | None, denied_by: ProxyErrorTypes | None
):
    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": flag_value}, _virtual_key(), None, request_body=request_body
        ),
        denied_by,
    )


@pytest.mark.asyncio
async def test_keyless_user_grant_is_read_through_the_object_permission_cache():
    cache: Final = UserApiKeyCache(default_in_memory_ttl=60)
    await cache.async_set_cache(
        key=AuthObject.object_permission("user-permission"),
        value=LiteLLM_ObjectPermissionTable(object_permission_id="user-permission", vector_stores=["KBSTOREA"]),
        model_type=LiteLLM_ObjectPermissionTable,
    )

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": True},
            UserAPIKeyAuth(user_id="user-1", user_role=LitellmUserRoles.INTERNAL_USER),
            None,
            user_object=_user_row(["KBSTOREA"]),
            user_api_key_cache=cache,
        ),
        None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("deny_by_default", [True, False], ids=["strict", "default"])
async def test_key_and_team_grants_are_read_through_the_object_permission_cache(deny_by_default: bool):
    cache: Final = UserApiKeyCache(default_in_memory_ttl=60)
    for object_permission_id, vector_stores in (("key-permission", ["KBSTOREA"]), ("team-permission", ["KBSTOREB"])):
        await cache.async_set_cache(
            key=AuthObject.object_permission(object_permission_id),
            value=LiteLLM_ObjectPermissionTable(object_permission_id=object_permission_id, vector_stores=vector_stores),
            model_type=LiteLLM_ObjectPermissionTable,
        )

    await _assert_rag_query_outcome(
        _common_checks_for_rag_query(
            {"vector_store_deny_by_default": deny_by_default},
            _virtual_key(object_permission_id="key-permission", team_id="team-1"),
            None,
            LiteLLM_TeamTable(team_id="team-1", object_permission_id="team-permission"),
            None,
            user_api_key_cache=cache,
        ),
        _TEAM_DENIED,
    )


def test_can_object_call_model_with_alias():
    """Test that can_object_call_model works with model aliases"""
    from litellm import Router
    from litellm.proxy.auth.auth_checks import can_object_call_model

    model = "[ip-approved] gpt-4o"
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-3.5-turbo",
                "litellm_params": {
                    "model": "gpt-3.5-turbo",
                    "api_key": "test-api-key",
                },
            }
        ],
        model_group_alias={
            "[ip-approved] gpt-4o": {
                "model": "gpt-3.5-turbo",
                "hidden": True,
            },
        },
    )

    result = can_object_call_model(
        model=model,
        llm_router=llm_router,
        models=["gpt-3.5-turbo"],
        team_model_aliases=None,
        object_type="key",
        fallback_depth=0,
    )

    print(result)


def test_can_object_call_model_access_via_alias_only():
    """
    Test that a key can access a model via alias even when it doesn't have access to the underlying model.

    This tests the scenario where:
    - Router has model alias: "my-fake-gpt" -> "gpt-4"
    - Key has access to: ["my-fake-gpt"] (alias)
    - Key does NOT have access to: ["gpt-4"] (underlying model)
    - The call should succeed because access is granted via the alias
    """
    from litellm import Router
    from litellm.proxy.auth.auth_checks import can_object_call_model

    model = "my-fake-gpt"
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "test-api-key",
                },
            }
        ],
        model_group_alias={
            "my-fake-gpt": {
                "model": "gpt-4",
                "hidden": False,
            },
        },
    )

    # Key has access to the alias but NOT the underlying model
    result = can_object_call_model(
        model=model,
        llm_router=llm_router,
        models=["my-fake-gpt"],  # Only has access to alias, not "gpt-4"
        team_model_aliases=None,
        object_type="key",
        fallback_depth=0,
    )

    # Should return True because access is granted via the alias
    assert result is True


def test_can_object_call_model_key_alias_to_allowed_target_is_allowed():
    """A key alias whose target is on the key allowlist resolves like a team alias."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    result = can_object_call_model(
        model="mistral-7b",
        llm_router=None,
        models=["gpt-4o-mini"],
        key_model_aliases={"mistral-7b": "gpt-4o-mini"},
        object_type="key",
        fallback_depth=0,
    )

    assert result is True


def test_can_object_call_model_key_alias_to_disallowed_target_is_denied():
    """A key alias whose target is outside the key allowlist stays denied."""
    from litellm.proxy._types import ProxyErrorTypes, ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="mistral-7b",
            llm_router=None,
            models=["gpt-4o-mini"],
            key_model_aliases={"mistral-7b": "gpt-4"},
            object_type="key",
            fallback_depth=0,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied
    assert exc_info.value.code == "403"


@pytest.mark.asyncio
async def test_can_team_access_model_honors_key_alias():
    """A key on a team can call a model through its own alias when the target is on the team allowlist."""
    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(
        team_id="team-123",
        models=["gpt-4o-mini"],
    )

    assert (
        await can_team_access_model(
            model="mistral-7b",
            team_object=team_object,
            llm_router=None,
            key_model_aliases={"mistral-7b": "gpt-4o-mini"},
        )
        is True
    )

    with pytest.raises(ProxyException) as exc_info:
        await can_team_access_model(
            model="mistral-7b",
            team_object=team_object,
            llm_router=None,
        )

    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


@pytest.mark.asyncio
async def test_can_key_call_model_honors_key_alias():
    """The real key entry point resolves a key alias to its target before the allowlist check."""
    from litellm.proxy.auth.auth_checks import can_key_call_model

    allowed_token = UserAPIKeyAuth(
        api_key="sk-test",
        models=["gpt-4o-mini"],
        aliases={"mistral-7b": "gpt-4o-mini"},
    )

    assert (
        await can_key_call_model(
            model="mistral-7b",
            llm_model_list=None,
            valid_token=allowed_token,
            llm_router=None,
        )
        is True
    )

    denied_token = UserAPIKeyAuth(
        api_key="sk-test",
        models=["gpt-4o-mini"],
        aliases={"mistral-7b": "gpt-4"},
    )

    with pytest.raises(ProxyException) as exc_info:
        await can_key_call_model(
            model="mistral-7b",
            llm_model_list=None,
            valid_token=denied_token,
            llm_router=None,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


def test_can_object_call_model_key_alias_applies_before_global_alias(monkeypatch):
    """The key alias rewrite precedes the global one at dispatch, so the key target is authorized."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    monkeypatch.setattr(litellm, "model_alias_map", {"foo": "bar"})

    assert (
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["baz"],
            key_model_aliases={"foo": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )

    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["bar"],
            key_model_aliases={"foo": "baz"},
            object_type="key",
            fallback_depth=0,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


def test_can_object_call_model_key_alias_matches_global_rewritten_name(monkeypatch):
    """A key alias on the globally rewritten name resolves the same way the request chain does."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    monkeypatch.setattr(litellm, "model_alias_map", {"foo": "bar"})

    assert (
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["baz"],
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )


def test_can_object_call_model_chained_alias_requires_final_target(monkeypatch):
    """When a key alias fires on the globally rewritten name, only the final target is dispatched."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    monkeypatch.setattr(litellm, "model_alias_map", {"foo": "bar"})

    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["bar"],
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied

    assert (
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["baz"],
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )


def test_can_object_call_model_key_alias_name_alone_is_not_enough():
    """A key that may call the alias name but not its target cannot call the alias."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="bar",
            llm_router=None,
            models=["bar"],
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied

    assert (
        can_object_call_model(
            model="bar",
            llm_router=None,
            models=["baz"],
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )


def test_can_object_call_model_team_alias_applies_before_key_alias():
    """A key alias on the raw name loses to the team alias that rewrites it first at dispatch."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    assert (
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["bar"],
            team_model_aliases={"foo": "bar"},
            key_model_aliases={"foo": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )


def test_can_object_call_model_key_alias_on_team_alias_target():
    """A key alias on the team-rewritten name resolves like the dispatch chain does."""
    from litellm.proxy.auth.auth_checks import can_object_call_model

    assert (
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["baz"],
            team_model_aliases={"foo": "bar"},
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )
        is True
    )

    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model="foo",
            llm_router=None,
            models=["bar"],
            team_model_aliases={"foo": "bar"},
            key_model_aliases={"bar": "baz"},
            object_type="key",
            fallback_depth=0,
        )

    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied


@pytest.mark.asyncio
async def test_can_user_call_model_honors_key_alias():
    """A personal-scope key alias resolves to its target before the user allowlist check."""
    from litellm.proxy.auth.auth_checks import can_user_call_model

    user_object = LiteLLM_UserTable(user_id="test-user", models=["gpt-4o-mini"])

    assert (
        await can_user_call_model(
            model="mistral-7b",
            llm_router=None,
            user_object=user_object,
            key_model_aliases={"mistral-7b": "gpt-4o-mini"},
        )
        is True
    )

    with pytest.raises(ProxyException) as exc_info:
        await can_user_call_model(
            model="mistral-7b",
            llm_router=None,
            user_object=user_object,
        )

    assert exc_info.value.type == ProxyErrorTypes.user_model_access_denied


@pytest.mark.asyncio
async def test_check_team_member_model_access_honors_key_alias():
    """A key alias resolves against the member allowlist, not just the raw alias name."""
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.auth.auth_checks import check_team_member_model_access

    membership = LiteLLM_TeamMembership(
        user_id="alice",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(allowed_models=["gpt-4o-mini"]),
    )

    await check_team_member_model_access(
        model="mistral-7b",
        team_object=LiteLLM_TeamTable(team_id="team-a"),
        valid_token=UserAPIKeyAuth(token="sk-test", user_id="alice", team_id="team-a"),
        llm_router=None,
        prisma_client=None,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
        team_membership=membership,
        team_membership_loaded=True,
        key_model_aliases={"mistral-7b": "gpt-4o-mini"},
    )

    with pytest.raises(ProxyException) as exc_info:
        await check_team_member_model_access(
            model="mistral-7b",
            team_object=LiteLLM_TeamTable(team_id="team-a"),
            valid_token=UserAPIKeyAuth(token="sk-test", user_id="alice", team_id="team-a"),
            llm_router=None,
            prisma_client=None,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=MagicMock(),
            team_membership=membership,
            team_membership_loaded=True,
        )

    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


def test_can_object_call_model_access_via_underlying_model_only():
    """
    Test that a key can access a model via underlying model even when using an alias.

    This tests the scenario where:
    - Router has model alias: "my-fake-gpt" -> "gpt-4"
    - Key has access to: ["gpt-4"] (underlying model)
    - Key does NOT have access to: ["my-fake-gpt"] (alias)
    - The call should succeed because access is granted via the underlying model
    """
    from litellm import Router
    from litellm.proxy.auth.auth_checks import can_object_call_model

    model = "my-fake-gpt"
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "test-api-key",
                },
            }
        ],
        model_group_alias={
            "my-fake-gpt": {
                "model": "gpt-4",
                "hidden": False,
            },
        },
    )

    # Key has access to the underlying model but NOT the alias
    result = can_object_call_model(
        model=model,
        llm_router=llm_router,
        models=["gpt-4"],  # Only has access to underlying model, not "my-fake-gpt"
        team_model_aliases=None,
        object_type="key",
        fallback_depth=0,
    )

    # Should return True because access is granted via the underlying model
    assert result is True


def test_can_object_call_model_no_access_to_alias_or_underlying():
    """
    Test that a key cannot access a model when it has no access to either alias or underlying model.
    """
    from litellm import Router
    from litellm.proxy._types import ProxyErrorTypes, ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    model = "my-fake-gpt"
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                    "api_key": "test-api-key",
                },
            }
        ],
        model_group_alias={
            "my-fake-gpt": {
                "model": "gpt-4",
                "hidden": False,
            },
        },
    )

    # Key has access to neither the alias nor the underlying model
    with pytest.raises(ProxyException) as exc_info:
        can_object_call_model(
            model=model,
            llm_router=llm_router,
            models=["gpt-3.5-turbo"],  # Has access to different model entirely
            team_model_aliases=None,
            object_type="key",
            fallback_depth=0,
        )

    # Should raise ProxyException with appropriate error type
    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied
    assert "is not available for this API key" in str(exc_info.value.message)
    assert "my-fake-gpt" in str(exc_info.value.message)


_DENIED_MESSAGE_TEMPLATE: Final = (
    "The requested model '{model}' is not available for this API key, or the model name is invalid. "
    "Check the models available to you and try again."
)


def test_can_object_call_model_denial_hides_allowlist_and_keeps_detail_on_exception(caplog):
    with caplog.at_level("DEBUG", logger="LiteLLM Proxy"):
        with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
            can_object_call_model(
                model="anthropic-sonnet-4-5",
                llm_router=None,
                models=["internal-models"],
                object_type="key",
            )

    assert exc_info.value.message == _DENIED_MESSAGE_TEMPLATE.format(model="anthropic-sonnet-4-5")
    assert "internal-models" not in exc_info.value.message
    assert exc_info.value.type == ProxyErrorTypes.key_model_access_denied
    assert exc_info.value.param == "model"
    assert int(exc_info.value.code) == status.HTTP_403_FORBIDDEN
    assert exc_info.value.internal_message == (
        "key not allowed to access model. This key can only access models=['internal-models']. "
        "Tried to access anthropic-sonnet-4-5"
    )
    assert "internal-models" not in caplog.text


@pytest.mark.asyncio
async def test_access_group_fallback_grant_does_not_log_a_denial(caplog):
    from litellm.proxy.auth.auth_checks import can_team_access_model

    team_object = LiteLLM_TeamTable(team_id="team-123", models=["direct-model"], access_group_ids=["ag-1"])

    with (
        patch(  # test-quality-ok: access-group lookup has no dependency-injection seam
            "litellm.proxy.auth.auth_checks.get_models_from_access_groups",
            new=AsyncMock(return_value=["group-model"]),
        ),
        caplog.at_level("DEBUG", logger="LiteLLM Proxy"),
    ):
        assert await can_team_access_model("group-model", team_object, None) is True

    assert "not allowed to access model" not in caplog.text


@pytest.mark.parametrize(
    "object_type, expected_type",
    [
        ("team", ProxyErrorTypes.team_model_access_denied),
        ("user", ProxyErrorTypes.user_model_access_denied),
        ("org", ProxyErrorTypes.org_model_access_denied),
    ],
)
def test_can_object_call_model_denial_same_client_message_for_every_object_type(object_type, expected_type):
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        can_object_call_model(
            model="anthropic-sonnet-4-5",
            llm_router=None,
            models=["internal-models"],
            object_type=object_type,
        )

    assert exc_info.value.message == _DENIED_MESSAGE_TEMPLATE.format(model="anthropic-sonnet-4-5")
    assert exc_info.value.type == expected_type
    assert f"{object_type} not allowed to access model" in exc_info.value.internal_message


@pytest.mark.asyncio
async def test_can_user_call_model_no_default_models_hides_policy_detail():
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.auth_checks import can_user_call_model

    user_object = LiteLLM_UserTable(user_id="test-user", models=[SpecialModelNames.no_default_models.value])

    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await can_user_call_model(model="restricted-model", llm_router=None, user_object=user_object)

    assert exc_info.value.message == _DENIED_MESSAGE_TEMPLATE.format(model="restricted-model")
    assert "only team models allowed" in exc_info.value.internal_message
    assert int(exc_info.value.code) == status.HTTP_403_FORBIDDEN


@pytest.mark.asyncio
async def test_check_team_member_model_access_denied_hides_member_allowlist():
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.auth.auth_checks import check_team_member_model_access

    membership = LiteLLM_TeamMembership(
        user_id="alice",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(allowed_models=["fast-models"]),
    )
    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="alice", team_id="team-a"),
        value=membership,
        model_type=LiteLLM_TeamMembership,
    )

    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await check_team_member_model_access(
            model="mock-vision",
            team_object=LiteLLM_TeamTable(team_id="team-a"),
            valid_token=UserAPIKeyAuth(token="sk-test", user_id="alice", team_id="team-a"),
            llm_router=_make_team_scoped_router(),
            prisma_client=None,
            user_api_key_cache=cache,
            proxy_logging_obj=MagicMock(),
        )

    assert exc_info.value.message == _DENIED_MESSAGE_TEMPLATE.format(model="mock-vision")
    assert "fast-models" not in exc_info.value.message
    assert "Allowed member models = ['fast-models']" in exc_info.value.internal_message
    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


# -- Team-member access-group resolution with team-scoped DB models -----------


def _make_team_scoped_router(team_id: str = "team-a"):
    """
    Build a Router whose model_list looks like what the proxy creates for
    team-scoped BYOK DB models: the internal model_name is
    ``<public_name>_<team_id>_<uuid>`` and the public name lives in
    ``model_info.team_public_model_name``.  Two models belong to the
    access group ``fast-models``; one (``mock-power``) does not.
    """
    from litellm import Router

    model_list = [
        {
            "model_name": f"mock-fast-1_{team_id}_aaa",
            "litellm_params": {
                "model": "openai/mock-fast-1",
                "api_key": "fake",
            },
            "model_info": {
                "id": f"demo-mock-fast-1-{team_id}",
                "team_id": team_id,
                "team_public_model_name": "mock-fast-1",
                "access_groups": ["fast-models"],
            },
        },
        {
            "model_name": f"mock-fast-2_{team_id}_bbb",
            "litellm_params": {
                "model": "openai/mock-fast-2",
                "api_key": "fake",
            },
            "model_info": {
                "id": f"demo-mock-fast-2-{team_id}",
                "team_id": team_id,
                "team_public_model_name": "mock-fast-2",
                "access_groups": ["fast-models"],
            },
        },
        {
            "model_name": f"mock-power_{team_id}_ccc",
            "litellm_params": {
                "model": "openai/mock-power",
                "api_key": "fake",
            },
            "model_info": {
                "id": f"demo-mock-power-{team_id}",
                "team_id": team_id,
                "team_public_model_name": "mock-power",
            },
        },
    ]
    return Router(model_list=model_list)


def test_can_object_call_model_access_group_with_team_id():
    """
    When team_id is passed, _can_object_call_model should resolve
    model_info.access_groups for team-scoped DB models and allow
    access via group name.
    """
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_team_scoped_router()

    result = can_object_call_model(
        model="mock-fast-1",
        llm_router=router,
        models=["fast-models", "mock-power"],
        object_type="team",
        team_id="team-a",
    )
    assert result is True


def test_can_object_call_model_access_group_without_team_id_fails():
    """
    Without team_id the router cannot find team-scoped DB models, so
    access group resolution fails and the call is denied.
    This is the pre-fix behavior.
    """
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_team_scoped_router()

    with pytest.raises(ProxyException):
        can_object_call_model(
            model="mock-fast-1",
            llm_router=router,
            models=["fast-models", "mock-power"],
            object_type="team",
            # team_id intentionally omitted
        )


def test_can_object_call_model_literal_name_with_team_id():
    """
    Literal model name matching should still work when team_id is
    passed — no regression from adding team_id.
    """
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_team_scoped_router()

    result = can_object_call_model(
        model="mock-power",
        llm_router=router,
        models=["fast-models", "mock-power"],
        object_type="team",
        team_id="team-a",
    )
    assert result is True


def test_can_object_call_model_denied_model_with_team_id():
    """
    A model not in the allowed list (by name or access group) should
    still be denied even when team_id is passed.
    """
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_team_scoped_router()

    with pytest.raises(ProxyException):
        can_object_call_model(
            model="mock-vision",
            llm_router=router,
            models=["fast-models", "mock-power"],
            object_type="team",
            team_id="team-a",
        )


def test_can_object_call_model_second_group_member_with_team_id():
    """
    Both models in the access group should be reachable, not just
    the first one.
    """
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_team_scoped_router()

    result = can_object_call_model(
        model="mock-fast-2",
        llm_router=router,
        models=["fast-models"],
        object_type="team",
        team_id="team-a",
    )
    assert result is True


@pytest.mark.asyncio
async def test_check_team_member_model_access_with_access_group():
    """
    End-to-end test of _check_team_member_model_access: a member whose
    allowed_models contains an access group name should be allowed to
    call models in that group for team-scoped DB models.
    """
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamMembership,
        LiteLLM_TeamTable,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.auth_checks import check_team_member_model_access

    router = _make_team_scoped_router()
    team = LiteLLM_TeamTable(team_id="team-a")
    token = UserAPIKeyAuth(token="sk-test", user_id="alice", team_id="team-a")
    membership = LiteLLM_TeamMembership(
        user_id="alice",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(
            allowed_models=["fast-models", "mock-power"],
        ),
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_team_membership",
        return_value=membership,
    ):
        # Should not raise — mock-fast-1 is in the fast-models group
        await check_team_member_model_access(
            model="mock-fast-1",
            team_object=team,
            valid_token=token,
            llm_router=router,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
        )


@pytest.mark.asyncio
async def test_check_team_member_model_access_denied_model():
    """
    A member with per-member allowed_models should be denied access to
    a model that is neither listed by name nor covered by an access group.
    """
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamMembership,
        LiteLLM_TeamTable,
        ProxyException,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.auth_checks import check_team_member_model_access

    router = _make_team_scoped_router()
    team = LiteLLM_TeamTable(team_id="team-a")
    token = UserAPIKeyAuth(token="sk-test", user_id="alice", team_id="team-a")
    membership = LiteLLM_TeamMembership(
        user_id="alice",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(
            allowed_models=["fast-models", "mock-power"],
        ),
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_team_membership",
        return_value=membership,
    ):
        with pytest.raises(ProxyException) as exc_info:
            await check_team_member_model_access(
                model="mock-vision",
                team_object=team,
                valid_token=token,
                llm_router=router,
                prisma_client=None,
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=MagicMock(),
            )
        assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied
        assert int(exc_info.value.code) == status.HTTP_403_FORBIDDEN


@pytest.mark.asyncio
async def test_check_team_member_model_access_no_override_inherits_team():
    """
    When a member has no allowed_models (empty budget table), the function
    should return without raising — the team-level check applies instead.
    """
    from litellm.proxy._types import (
        LiteLLM_BudgetTable,
        LiteLLM_TeamMembership,
        LiteLLM_TeamTable,
        UserAPIKeyAuth,
    )
    from litellm.proxy.auth.auth_checks import check_team_member_model_access

    router = _make_team_scoped_router()
    team = LiteLLM_TeamTable(team_id="team-a")
    token = UserAPIKeyAuth(token="sk-test", user_id="bob", team_id="team-a")
    membership = LiteLLM_TeamMembership(
        user_id="bob",
        team_id="team-a",
        litellm_budget_table=LiteLLM_BudgetTable(),
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_team_membership",
        return_value=membership,
    ):
        # Should return without raising — no per-member restriction
        await check_team_member_model_access(
            model="mock-vision",
            team_object=team,
            valid_token=token,
            llm_router=router,
            prisma_client=None,
            user_api_key_cache=MagicMock(),
            proxy_logging_obj=MagicMock(),
        )


# Tag Budget Enforcement Tests


@pytest.mark.asyncio
async def test_get_tag_objects_batch(rust_auth_stores: RustAuthStores):
    """
    Test batch fetching of tags validates:
    - Cached tags are fetched from cache (no DB call for them)
    - Uncached tags are fetched in ONE batch DB query
    - After fetching, uncached tags are cached
    """
    from litellm.proxy._types import LiteLLM_TagTable
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    mock_prisma = MagicMock()
    mock_cache = MagicMock()
    mock_proxy_logging = MagicMock()

    # Simulate 5 tags: 2 cached, 3 uncached
    tag_names = ["cached-1", "uncached-1", "cached-2", "uncached-2", "uncached-3"]

    # Mock cached tags — must be LiteLLM_TagTable instances: the mocked async_get_cache
    # bypasses UserApiKeyCache deserialization, so returning plain dicts would flow through
    # as dict (production returns models after Codec.deserialize inside the cache).
    cached_tag_1 = LiteLLM_TagTable(
        tag_name="cached-1",
        spend=10.0,
        models=[],
        litellm_budget_table=None,
    )
    cached_tag_2 = LiteLLM_TagTable(
        tag_name="cached-2",
        spend=20.0,
        models=[],
        litellm_budget_table=None,
    )

    # Mock DB response for uncached tags
    uncached_tag_1 = LiteLLM_TagTable(
        tag_name="uncached-1",
        spend=30.0,
        models=[],
        litellm_budget_table=None,
    )

    uncached_tag_2 = LiteLLM_TagTable(
        tag_name="uncached-2",
        spend=40.0,
        models=[],
        litellm_budget_table=None,
    )

    uncached_tag_3 = LiteLLM_TagTable(
        tag_name="uncached-3",
        spend=50.0,
        models=[],
        litellm_budget_table=None,
    )

    # Mock cache behavior - return cached tags, None for uncached
    async def mock_get_cache(*args, **kwargs):
        key = kwargs.get("key")
        if key == AuthObject.tag("cached-1"):
            return cached_tag_1
        if key == AuthObject.tag("cached-2"):
            return cached_tag_2
        return None

    mock_cache.async_get_cache = AsyncMock(side_effect=mock_get_cache)
    mock_cache.async_set_cache = AsyncMock()

    # Mock DB to return all uncached tags in ONE query
    for uncached_tag in (uncached_tag_1, uncached_tag_2, uncached_tag_3):
        rust_auth_stores.tag.seed(uncached_tag.tag_name, uncached_tag)

    # Call batch fetch
    tag_objects = await get_tag_objects_batch(
        tag_names=tag_names,
        prisma_client=mock_prisma,
        user_api_key_cache=mock_cache,
        proxy_logging_obj=mock_proxy_logging,
    )

    # Verify results
    assert len(tag_objects) == 5
    assert "cached-1" in tag_objects
    assert "cached-2" in tag_objects
    assert "uncached-1" in tag_objects
    assert "uncached-2" in tag_objects
    assert "uncached-3" in tag_objects

    # Verify cached tags have correct values
    assert tag_objects["cached-1"].spend == 10.0
    assert tag_objects["cached-2"].spend == 20.0

    # Verify uncached tags have correct values
    assert tag_objects["uncached-1"].spend == 30.0
    assert tag_objects["uncached-2"].spend == 40.0
    assert tag_objects["uncached-3"].spend == 50.0

    # Verify the DB saw exactly the registry query plus ONE batch query for all 3 uncached tags
    assert rust_auth_stores.tag.name_listings == [TAG_REGISTRY_MAX_SIZE + 1]
    assert rust_auth_stores.tag.batches == [
        (
            "uncached-1",
            "uncached-2",
            "uncached-3",
        )
    ]

    # Verify uncached tags were cached after fetching, alongside the tag-name registry
    cache_calls = mock_cache.async_set_cache.call_args_list
    cached_keys = [call.kwargs["key"] for call in cache_calls]
    assert sorted(key.key for key in cached_keys) == [
        "tag:uncached-1",
        "tag:uncached-2",
        "tag:uncached-3",
        "tag_registry",
    ]
    # Every write is TTL-bounded; an unbounded tag entry would outlive budget updates.
    assert all("ttl" in call.kwargs for call in cache_calls)


class _TtlRecordingCache(UserApiKeyCache):
    """A real cache that also records the ttl each write carried, so tests can catch unbounded entries."""

    def __init__(self):
        super().__init__()
        self.writes = []

    async def async_set_cache(self, key, value, local_only: bool = False, **kwargs):
        self.writes.append((key, kwargs.get("ttl")))
        return await super().async_set_cache(key, value, local_only=local_only, **kwargs)


def _tag_db_row(tag_name: str, max_budget=None):
    budget = None if max_budget is None else LiteLLM_BudgetTable(max_budget=max_budget)
    return LiteLLM_TagTable(tag_name=tag_name, spend=0.0, models=[], litellm_budget_table=budget)


class _YieldingTagStore:
    def __init__(self, store):
        self._store = store

    async def find_names(self, limit):
        await asyncio.sleep(0)
        return await self._store.find_names(limit)

    async def find_many_with_budgets(self, tag_names):
        return await self._store.find_many_with_budgets(tag_names)


@pytest.mark.asyncio
async def test_get_tag_objects_batch_never_queries_db_for_unregistered_tags(rust_auth_stores: RustAuthStores):
    """
    Regression: a request tag with no LiteLLM_TagTable row must not cost a DB read per request.

    Cost-attribution tags are free-form, so most carry no tag row. Before the cached name
    registry, every request carrying one ran its own Postgres find_many, forever, which is what
    saturated a customer's Prisma pool.
    """
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    mock_prisma = MagicMock()
    rust_auth_stores.tag.seed("some-other-tag", _tag_db_row("some-other-tag"))
    cache = UserApiKeyCache()

    first = await get_tag_objects_batch(
        tag_names=["unregistered-tag"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert first == {}

    # The only query is the names-only registry fetch; the tag itself is never looked up.
    assert rust_auth_stores.tag.name_listings == [TAG_REGISTRY_MAX_SIZE + 1]
    assert rust_auth_stores.tag.batches == []

    second = await get_tag_objects_batch(
        tag_names=["unregistered-tag"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert second == {}
    assert len(rust_auth_stores.tag.name_listings) == 1
    assert rust_auth_stores.tag.batches == []


@pytest.mark.asyncio
async def test_get_tag_objects_batch_fetches_only_registered_uncached_tags(rust_auth_stores: RustAuthStores):
    """Cached tags skip the DB, registered ones are batch-fetched, unregistered ones are dropped."""
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.tag("cached-tag"),
        value=LiteLLM_TagTable(tag_name="cached-tag", spend=7.0, models=[]),
        model_type=LiteLLM_TagTable,
    )

    rust_auth_stores.tag.reader["cached-tag"] = _tag_db_row("cached-tag")
    rust_auth_stores.tag.seed("registered-tag", _tag_db_row("registered-tag"))

    mock_prisma = MagicMock()

    tag_objects = await get_tag_objects_batch(
        tag_names=["cached-tag", "registered-tag", "unregistered-tag"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )

    assert sorted(tag_objects) == ["cached-tag", "registered-tag"]
    assert tag_objects["cached-tag"].spend == 7.0

    assert rust_auth_stores.tag.batches == [("registered-tag",)]


@pytest.mark.asyncio
async def test_get_tag_objects_batch_caches_empty_registry(rust_auth_stores: RustAuthStores):
    """An empty tag table is a valid registry answer and must be cached, not re-queried."""
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    mock_prisma = MagicMock()
    cache = UserApiKeyCache()

    assert (
        await get_tag_objects_batch(
            tag_names=["tag-a", "tag-b"],
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        == {}
    )
    # "No tags registered" is a cached answer, not a cache miss (which would be None).
    cached_registry = await cache.async_get_cache(key=AuthObject.tag_registry())
    assert cached_registry is not None
    assert tuple(cached_registry) == ()

    assert (
        await get_tag_objects_batch(
            tag_names=["tag-a", "tag-b"],
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        == {}
    )
    assert len(rust_auth_stores.tag.name_listings) == 1
    assert rust_auth_stores.tag.batches == []


@pytest.mark.asyncio
async def test_get_tag_objects_batch_registry_db_error_negative_caches_and_keeps_per_tag_fetch(
    rust_auth_stores: RustAuthStores,
):
    """
    A degraded database must not be re-asked for the registry on every request.

    Without the negative cache the failing scan re-runs per request on top of the per-tag fallback
    it triggers, doubling load exactly when Postgres is least able to take it. Tag budgets keep
    being enforced through the per-tag path throughout, and the registry is retried once the
    negative entry expires.
    """
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    rust_auth_stores.tag.names_error = Exception("registry query failed")
    for name in ("tag-a", "tag-b", "tag-c"):
        rust_auth_stores.tag.seed(name, _tag_db_row(name))

    mock_prisma = MagicMock()
    cache = _TtlRecordingCache()

    first = await get_tag_objects_batch(
        tag_names=["tag-a"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert list(first) == ["tag-a"]
    assert await cache.async_get_cache(key=AuthObject.tag_registry()) == TAG_REGISTRY_OVERFLOW_SENTINEL
    assert (AuthObject.tag_registry(), REGISTRY_ERROR_NEGATIVE_CACHE_TTL) in cache.writes

    second = await get_tag_objects_batch(
        tag_names=["tag-b"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert list(second) == ["tag-b"]
    assert len(rust_auth_stores.tag.name_listings) == 1

    # The window closing (here: the entry expiring) puts the registry back in play.
    await cache.async_delete_cache(key=AuthObject.tag_registry().key)
    third = await get_tag_objects_batch(
        tag_names=["tag-c"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert list(third) == ["tag-c"]
    assert len(rust_auth_stores.tag.name_listings) == 2


@pytest.mark.asyncio
async def test_tag_registry_load_is_single_flighted_across_concurrent_requests(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
):
    """
    A cold registry under load must run one scan, not one per in-flight request.

    The registry query is an unindexed table scan; a TTL expiry on a busy worker would otherwise
    fan out into as many identical scans as there are concurrent requests.
    """
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    rust_auth_stores.tag.seed("registered-tag", _tag_db_row("registered-tag"))
    fake_repository = rust_database.repository
    monkeypatch.setattr(
        rust_database,
        "repository",
        lambda kind: _YieldingTagStore(fake_repository(kind)) if kind is RustTagRepository else fake_repository(kind),
    )

    mock_prisma = MagicMock()
    cache = UserApiKeyCache()

    results = await asyncio.gather(
        *(
            get_tag_objects_batch(
                tag_names=["registered-tag"],
                prisma_client=mock_prisma,
                user_api_key_cache=cache,
            )
            for _ in range(8)
        )
    )

    assert all(list(result) == ["registered-tag"] for result in results)
    assert len(rust_auth_stores.tag.name_listings) == 1


@pytest.mark.asyncio
async def test_get_tag_objects_batch_oversized_registry_falls_back_and_stops_refetching(
    rust_auth_stores: RustAuthStores,
):
    """Past the cap the registry is unusable: keep the old per-tag path, but stop rebuilding it."""
    from litellm.proxy.auth.auth_checks import get_tag_objects_batch

    for index in range(TAG_REGISTRY_MAX_SIZE + 1):
        rust_auth_stores.tag.reader[f"tag-{index}"] = _tag_db_row(f"tag-{index}")
    for name in ("tag-a", "tag-b"):
        rust_auth_stores.tag.seed(name, _tag_db_row(name))

    mock_prisma = MagicMock()
    cache = UserApiKeyCache()

    first = await get_tag_objects_batch(
        tag_names=["tag-a"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert list(first) == ["tag-a"]
    assert await cache.async_get_cache(key=AuthObject.tag_registry()) == TAG_REGISTRY_OVERFLOW_SENTINEL

    second = await get_tag_objects_batch(
        tag_names=["tag-b"],
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert list(second) == ["tag-b"]

    assert len(rust_auth_stores.tag.name_listings) == 1
    assert rust_auth_stores.tag.batches == [
        ("tag-a",),
        ("tag-b",),
    ]


@pytest.mark.asyncio
async def test_tag_max_budget_check_still_enforces_registered_tag_over_budget(rust_auth_stores: RustAuthStores):
    """The registry filter must not swallow a real tag: an over-budget tag still raises."""
    from litellm.proxy.utils import ProxyLogging

    rust_auth_stores.tag.seed("paid-tag", _tag_db_row("paid-tag", max_budget=1.0))

    mock_prisma = MagicMock()

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:tag:paid-tag":
            return 1.5
        return fallback_spend

    with patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _tag_max_budget_check(
                request_body={"metadata": {"tags": ["paid-tag", "unregistered-tag"]}},
                prisma_client=mock_prisma,
                user_api_key_cache=UserApiKeyCache(),
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                valid_token=UserAPIKeyAuth(token="test-token"),
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.entity_id == "paid-tag"

    # The unregistered tag alongside it never reached the DB.
    assert rust_auth_stores.tag.batches == [("paid-tag",)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_tags", "key_metadata"),
    [
        (b'"run-123"', {"tags": ["engineering"]}),
        (b'""', {}),
        (b"{}", {}),
        (b"false", {}),
        (b"0", {}),
    ],
    ids=["string_replaced_by_key_tags", "empty_string", "empty_object", "false", "zero"],
)
async def test_common_checks_rejects_a_spent_mapped_tag_whatever_non_list_tags_the_client_sends(
    client_tags: bytes, key_metadata: dict[str, list[str]], rust_auth_stores: RustAuthStores
):
    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.proxy.common_utils.http_parsing_utils import read_request_body
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
    from litellm.proxy.utils import ProxyLogging

    rust_auth_stores.tag.seed("app:spent", _tag_db_row("app:spent", max_budget=1.0))

    async def spent_tag_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 1.5 if counter_key == "spend:tag:app:spent" else fallback_spend

    async def receive():
        return {
            "type": "http.request",
            "body": b'{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"metadata":{"tags":'
            + client_tags
            + b"}}",
        }

    mock_prisma: Final = MagicMock()
    request: Final = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "scheme": "http",
            "server": ("localhost", 4000),
            "query_string": b"",
            "headers": [(b"content-type", b"application/json"), (b"baggage", b"service=spent")],
        },
        receive,
    )
    request_body: Final = await read_request_body(request)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        request_body,
        {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:"}]},
        None,
        MagicMock(),
    )
    with (
        patch("litellm.proxy.proxy_server.prisma_client", mock_prisma),
        patch("litellm.proxy.proxy_server.get_current_spend", spent_tag_spend),
        pytest.raises(litellm.BudgetExceededError) as exc_info,
    ):
        await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=None,
            proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
            valid_token=UserAPIKeyAuth(token="test-token", metadata=key_metadata),
            request=request,
        )
    assert exc_info.value.entity_id == "app:spent"


@pytest.mark.asyncio
async def test_get_team_object_raises_404_when_not_found(monkeypatch: pytest.MonkeyPatch):
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import get_team_object

    store = _install_store(monkeypatch, RustTeamRepository, AsyncMock(), AsyncMock(return_value=None))
    mock_prisma_client = MagicMock()

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)

    with pytest.raises(HTTPException) as exc_info:
        await get_team_object(
            team_id="nonexistent-team",
            prisma_client=mock_prisma_client,
            user_api_key_cache=mock_cache,
            check_cache_only=False,
            check_db_only=True,
        )

    assert exc_info.value.status_code == 404
    assert "Team doesn't exist in db" in str(exc_info.value.detail)
    store.writer.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_team_object_check_db_only_reads_writer_through_the_shared_loader(monkeypatch):
    """Management endpoints mock ``_get_team_object_from_user_api_key_cache`` and expect
    ``check_db_only`` to still flow through it; only the table it reads moves to the writer."""
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import get_team_object

    row = _team_json(team_id="team-writer", models=["gpt-4o"], object_permission_id=None)
    store = _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=row), AsyncMock(return_value=row))
    prisma = MagicMock()
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    shared_loader = AsyncMock(wraps=auth_checks._get_team_object_from_user_api_key_cache)

    with patch.object(auth_checks, "_get_team_object_from_user_api_key_cache", shared_loader):
        team = await get_team_object("team-writer", prisma, cache, check_db_only=True)

    assert team.team_id == "team-writer"
    assert shared_loader.await_args.kwargs["use_writer"] is True
    store.writer.assert_awaited_once()
    store.reader.assert_not_awaited()
    cache.async_set_cache.assert_awaited_once()


class _SplitStore:
    """A Rust store fake whose reads go to ``reader``, and whose writer reads go to ``writer`` when set."""

    def __init__(self, reader: AsyncMock, writer: AsyncMock | None = None) -> None:
        self.reader: Final = reader
        self.writer: Final = reader if writer is None else writer

    async def _read(self, *args: object, use_writer: bool = False, **kwargs: object) -> str | None:
        return await (self.writer if use_writer else self.reader)(*args, **kwargs)

    find_with_model_aliases = _read
    find_with_budget = _read
    find_with_optional_budget = _read


def _install_store(
    monkeypatch: pytest.MonkeyPatch, kind: object, reader: AsyncMock, writer: AsyncMock | None = None
) -> _SplitStore:
    from litellm.repositories import rust_database

    store: Final = _SplitStore(reader, writer)
    real_store: Final = rust_database.repository
    monkeypatch.setattr(rust_database, "repository", lambda k: store if k is kind else real_store(k))
    return store


def _membership_json(**fields: object) -> str:
    return LiteLLM_TeamMembership(**fields).model_dump_json()


def _team_json(**fields: object) -> str:
    return LiteLLM_TeamTable(**fields).model_dump_json()


_TEAM_ALIAS_TABLE_ROW = {"id": 1, "model_aliases": '{"fast": "gpt-4o"}', "created_by": "admin", "updated_by": "admin"}


@pytest.mark.asyncio
async def test_get_team_object_loads_model_aliases_relation(monkeypatch):
    """LIT-5858: the auth path read teams without `include`ing `litellm_model_table`, so every JWT
    team came back with `model_aliases=None` and alias requests 403'd."""
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.auth.team_grants import team_model_aliases

    _install_store(
        monkeypatch,
        RustTeamRepository,
        AsyncMock(
            return_value=_team_json(
                team_id="team-aliases",
                team_alias="aliases",
                models=["gpt-4o"],
                litellm_model_table=_TEAM_ALIAS_TABLE_ROW,
            )
        ),
    )
    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    team = await get_team_object(
        team_id="team-aliases",
        prisma_client=MagicMock(),
        user_api_key_cache=mock_cache,
        check_db_only=True,
    )

    assert team_model_aliases(team) == {"fast": "gpt-4o"}


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError("db unreachable"), rust_database.NoDatabaseConnected()])
async def test_get_team_object_distinguishes_absent_team_from_unreadable_row(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from unittest.mock import AsyncMock, MagicMock

    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import TeamNotFoundError, get_team_object

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)

    _install_store(monkeypatch, RustTeamRepository, AsyncMock(return_value=None))
    with pytest.raises(TeamNotFoundError) as absent_info:
        await get_team_object(
            team_id="absent-team-lit5522",
            prisma_client=MagicMock(),
            user_api_key_cache=mock_cache,
            check_db_only=True,
        )
    assert absent_info.value.status_code == 404
    assert "Team doesn't exist in db" in str(absent_info.value.detail)

    _install_store(monkeypatch, RustTeamRepository, AsyncMock(side_effect=error))
    with pytest.raises(HTTPException) as unreadable_info:
        await get_team_object(
            team_id="unreadable-team-lit5522",
            prisma_client=MagicMock(),
            user_api_key_cache=mock_cache,
            check_db_only=True,
        )
    assert unreadable_info.value.status_code == 503
    assert unreadable_info.value.detail == "Team policy is unavailable"
    assert unreadable_info.value.__cause__ is error
    assert not isinstance(unreadable_info.value, TeamNotFoundError)


# Reject Client-Side Metadata Tags Tests


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/chat/completions", "/queue/chat/completions"])
async def test_reject_clientside_metadata_tags_enabled_with_tags(route):
    """Test that common_checks rejects request when reject_clientside_metadata_tags is True and metadata.tags is present."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "metadata": {"tags": ["custom-tag"]},
    }

    general_settings = {"reject_clientside_metadata_tags": True}

    # Create a mock request object
    mock_request = MagicMock(spec=Request)

    # Create a valid token for the test
    valid_token = UserAPIKeyAuth(token="test-token", models=["gpt-3.5-turbo"])

    with pytest.raises(ProxyException) as exc_info:
        await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings=general_settings,
            route=route,
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=valid_token,
            request=mock_request,
        )

    assert exc_info.value.type == ProxyErrorTypes.bad_request_error
    assert "metadata.tags" in exc_info.value.message
    assert exc_info.value.param == "metadata.tags"
    assert exc_info.value.code == "400"


@pytest.mark.asyncio
async def test_reject_clientside_metadata_tags_enabled_without_tags():
    """Test that common_checks allows request when reject_clientside_metadata_tags is True but no metadata.tags is present."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "metadata": {"custom_field": "value"},  # No tags field
    }

    general_settings = {"reject_clientside_metadata_tags": True}

    # Create a mock request object
    mock_request = MagicMock(spec=Request)

    # Create a valid token for the test
    valid_token = UserAPIKeyAuth(token="test-token", models=["gpt-3.5-turbo"])

    # Should not raise an exception
    result = await common_checks(
        request_body=request_body,
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings=general_settings,
        route="/chat/completions",
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=valid_token,
        request=mock_request,
    )

    assert result is True


@pytest.mark.asyncio
async def test_reject_clientside_metadata_tags_disabled_with_tags():
    """Test that common_checks allows request with metadata.tags when reject_clientside_metadata_tags is False."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "metadata": {"tags": ["custom-tag"]},
    }

    general_settings = {"reject_clientside_metadata_tags": False}

    # Create a mock request object
    mock_request = MagicMock(spec=Request)

    # Create a valid token for the test
    valid_token = UserAPIKeyAuth(token="test-token", models=["gpt-3.5-turbo"])

    # Should not raise an exception
    result = await common_checks(
        request_body=request_body,
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings=general_settings,
        route="/chat/completions",
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=valid_token,
        request=mock_request,
    )

    assert result is True


@pytest.mark.asyncio
async def test_reject_clientside_metadata_tags_not_set_with_tags():
    """Test that common_checks allows request with metadata.tags when reject_clientside_metadata_tags is not set."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
        "metadata": {"tags": ["custom-tag"]},
    }

    general_settings = {}  # No reject_clientside_metadata_tags setting

    # Create a mock request object
    mock_request = MagicMock(spec=Request)

    # Create a valid token for the test
    valid_token = UserAPIKeyAuth(token="test-token", models=["gpt-3.5-turbo"])

    # Should not raise an exception
    result = await common_checks(
        request_body=request_body,
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings=general_settings,
        route="/chat/completions",
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=valid_token,
        request=mock_request,
    )

    assert result is True


@pytest.mark.asyncio
async def test_reject_clientside_metadata_tags_non_llm_route():
    """Test that reject_clientside_metadata_tags check only applies to LLM API routes."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "metadata": {"tags": ["custom-tag"]},
    }

    general_settings = {"reject_clientside_metadata_tags": True}

    # Create a mock request object
    mock_request = MagicMock(spec=Request)

    # Create a valid token for the test
    valid_token = UserAPIKeyAuth(token="test-token", models=["gpt-3.5-turbo"])

    # Create an admin user object for the management route
    admin_user = LiteLLM_UserTable(
        user_id="admin-user",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )

    # Should not raise an exception for non-LLM route
    result = await common_checks(
        request_body=request_body,
        team_object=None,
        user_object=admin_user,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings=general_settings,
        route="/key/generate",  # Management route, not LLM route
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=valid_token,
        request=mock_request,
    )

    assert result is True


@pytest.mark.asyncio
async def test_reject_clientside_metadata_tags_allows_key_tags_without_client_tags():
    """Key metadata.tags are injected after the reject check; requests without
    client metadata.tags must not be blocked when reject_clientside_metadata_tags is on.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {
        "model": "gpt-3.5-turbo",
        "messages": [{"role": "user", "content": "test"}],
    }

    general_settings = {"reject_clientside_metadata_tags": True}
    mock_request = MagicMock(spec=Request)
    valid_token = UserAPIKeyAuth(
        token="test-token",
        models=["gpt-3.5-turbo"],
        metadata={"tags": ["engineering"]},
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
        new_callable=AsyncMock,
        return_value={},
    ):
        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings=general_settings,
            route="/chat/completions",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=valid_token,
            request=mock_request,
        )

    assert result is True
    assert request_body["metadata"]["tags"] == ["engineering"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route",
    [
        "/bedrock/model/us.anthropic.claude-sonnet-4-6/invoke",
        "/v1/messages",
    ],
)
async def test_common_checks_metadata_route_keeps_key_tags_out_of_provider_metadata(
    route,
):
    """GH#30629: on routes that track tags in litellm_metadata (bedrock, /v1/messages,
    responses, ...) key-level tags must land in litellm_metadata, never in the
    provider-facing metadata field (Bedrock rejects non-user_id metadata with HTTP 400).
    The auth-time pre-seed keys off LITELLM_METADATA_ROUTES, so hardcoding a single route
    or dropping the pre-seed makes apply_key_tags_pre_auth fall back to metadata; this
    guards that regression.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    request_body = {"messages": [{"role": "user", "content": "test"}]}

    mock_request = MagicMock(spec=Request)
    valid_token = UserAPIKeyAuth(
        token="test-token",
        metadata={"tags": ["engineering"]},
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
        new_callable=AsyncMock,
        return_value={},
    ):
        result = await common_checks(
            request_body=request_body,
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=valid_token,
            request=mock_request,
        )

    assert result is True
    assert request_body["litellm_metadata"]["tags"] == ["engineering"]
    assert "metadata" not in request_body


def _pass_through_request() -> Request:
    """A Request whose FastAPI-resolved endpoint carries the pass-through marker,
    i.e. the request was dispatched to a user-defined pass-through handler."""
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        LITELLM_PASS_THROUGH_ENDPOINT_MARKER,
    )

    def pass_through_endpoint(): ...

    setattr(pass_through_endpoint, LITELLM_PASS_THROUGH_ENDPOINT_MARKER, True)
    return Request(scope={"type": "http", "headers": [], "endpoint": pass_through_endpoint})


def _builtin_request() -> Request:
    """A Request dispatched to a built-in (non-pass-through) handler, e.g. what a
    custom path colliding with a core route actually resolves to."""

    def chat_completions(): ...

    return Request(scope={"type": "http", "headers": [], "endpoint": chat_completions})


@pytest.mark.asyncio
async def test_common_checks_auth_enforced_pass_through_ignores_upstream_model():
    """An auth-enforced (`auth: true`) user-defined pass-through endpoint must
    authenticate the key but forward the body unchanged; a body `model` naming an
    upstream-only model must not be rejected against the team/key model allowlist
    when the request was dispatched to the pass-through handler. The same body on a
    request dispatched to a built-in handler (e.g. a path collision) must still be
    enforced."""
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="team-1", models=["gpt-4o"])
    valid_token = UserAPIKeyAuth(
        token="test-token",
        team_id="team-1",
        models=[],
        metadata={"allowed_passthrough_routes": ["/my-custom-endpoint"]},
    )

    with patch(
        "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
        new_callable=AsyncMock,
        return_value={},
    ):
        result = await common_checks(
            request_body={"model": "upstream-special-model", "prompt": "hi"},
            team_object=team_object,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/my-custom-endpoint",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=valid_token,
            request=_pass_through_request(),
        )
        assert result is True

        with pytest.raises(ProxyException) as exc_info:
            await common_checks(
                request_body={"model": "upstream-special-model", "prompt": "hi"},
                team_object=team_object,
                user_object=None,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/v1/chat/completions",
                llm_router=None,
                proxy_logging_obj=MagicMock(),
                valid_token=valid_token,
                request=_builtin_request(),
            )
        assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied


@pytest.mark.asyncio
async def test_virtual_key_soft_budget_check_with_user_obj():
    """Test _virtual_key_soft_budget_check includes user_email when user_obj is provided"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info
            assert type == "soft_budget"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=100.0,
        soft_budget=50.0,
        user_id="test-user",
        team_id="test-team",
        team_alias="test-team-alias",
        org_id="test-org",
        key_alias="test-key",
        max_budget=200.0,
    )

    user_obj = LiteLLM_UserTable(
        user_id="test-user",
        user_email="test@example.com",
        max_budget=None,
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_soft_budget_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=user_obj,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.user_email == "test@example.com"
    assert captured_call_info.token == "test-token"
    assert captured_call_info.spend == 100.0
    assert captured_call_info.soft_budget == 50.0
    assert captured_call_info.max_budget == 200.0
    assert captured_call_info.user_id == "test-user"
    assert captured_call_info.team_id == "test-team"
    assert captured_call_info.team_alias == "test-team-alias"
    assert captured_call_info.organization_id == "test-org"
    assert captured_call_info.key_alias == "test-key"
    assert captured_call_info.event_group == Litellm_EntityType.KEY


@pytest.mark.asyncio
async def test_virtual_key_soft_budget_check_without_user_obj():
    """Test _virtual_key_soft_budget_check sets user_email to None when user_obj is not provided"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info
            assert type == "soft_budget"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=100.0,
        soft_budget=50.0,
        user_id="test-user",
        team_id="test-team",
        key_alias="test-key",
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_soft_budget_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=None,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.user_email is None


@pytest.mark.parametrize(
    "spend, soft_budget, expect_alert",
    [
        (100.0, 50.0, True),  # Over soft budget
        (50.0, 50.0, True),  # At soft budget
        (25.0, 50.0, False),  # Under soft budget
        (100.0, None, False),  # No soft budget set
    ],
)
@pytest.mark.asyncio
async def test_virtual_key_soft_budget_check_scenarios(spend, soft_budget, expect_alert):
    """Test _virtual_key_soft_budget_check with various spend and soft_budget scenarios"""
    alert_triggered = False

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered
            alert_triggered = True
            assert type == "soft_budget"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=spend,
        soft_budget=soft_budget,
        user_id="test-user",
        key_alias="test-key",
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_soft_budget_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=None,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered == expect_alert, (
        f"Expected alert_triggered to be {expect_alert} for spend={spend}, soft_budget={soft_budget}"
    )


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_with_user_obj():
    """Test _virtual_key_max_budget_alert_check includes user_email when user_obj is provided"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info
            assert type == "max_budget_alert"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=90.0,
        max_budget=100.0,
        user_id="test-user",
        team_id="test-team",
        team_alias="test-team-alias",
        org_id="test-org",
        key_alias="test-key",
        soft_budget=50.0,
    )

    user_obj = LiteLLM_UserTable(
        user_id="test-user",
        user_email="test@example.com",
        max_budget=None,
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=user_obj,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.user_email == "test@example.com"
    assert captured_call_info.token == "test-token"
    assert captured_call_info.spend == 90.0
    assert captured_call_info.max_budget == 100.0
    assert captured_call_info.soft_budget == 50.0
    assert captured_call_info.user_id == "test-user"
    assert captured_call_info.team_id == "test-team"
    assert captured_call_info.team_alias == "test-team-alias"
    assert captured_call_info.organization_id == "test-org"
    assert captured_call_info.key_alias == "test-key"
    assert captured_call_info.event_group == Litellm_EntityType.KEY


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_without_user_obj():
    """Test _virtual_key_max_budget_alert_check sets user_email to None when user_obj is not provided"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info
            assert type == "max_budget_alert"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=90.0,
        max_budget=100.0,
        user_id="test-user",
        team_id="test-team",
        key_alias="test-key",
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=None,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.user_email is None


@pytest.mark.parametrize(
    "spend, team_metadata, expect_alert",
    [
        (0.05, {"team_member_max_budget_alert_emails": {"50": [], "100": ["finance@co.com"]}}, True),
        (0.10, {"team_member_max_budget_alert_emails": {"50": [], "100": ["finance@co.com"]}}, True),
        (0.049, {"team_member_max_budget_alert_emails": {"50": [], "100": ["finance@co.com"]}}, False),
        (0.0, {"team_member_max_budget_alert_emails": {"50": []}}, False),
        (0.10, {"team_member_max_budget_alert_emails": {"abc": []}}, False),
        (0.05, {"team_member_max_budget_alert_emails": {"0": ["finance@co.com"], "100": []}}, False),
        (0.10, {"team_member_max_budget_alert_emails": {"101": ["finance@co.com"]}}, False),
        (0.10, {"team_member_max_budget_alert_emails": "50"}, False),
        (0.10, {"soft_budget_alerting_emails": ["finance@co.com"]}, False),
        (0.10, None, False),
    ],
)
@pytest.mark.asyncio
async def test_team_member_max_budget_alert_check_dispatches_only_at_configured_thresholds(
    spend, team_metadata, expect_alert
):
    captured: list[tuple[str, CallInfo]] = []

    class RecordingProxyLogging:
        async def budget_alerts(self, type, user_info):
            captured.append((type, user_info))

    team_member_max_budget_alert_check(
        team_id="team-1",
        team_alias="platform",
        team_metadata=team_metadata,
        organization_id="org-1",
        user_id="user-1",
        user_email="member@co.com",
        proxy_logging_obj=RecordingProxyLogging(),
        spend=spend,
        max_budget=0.10,
    )
    await asyncio.sleep(0)

    if not expect_alert:
        assert captured == [], captured
        return
    assert [type for type, _ in captured] == ["max_budget_alert"], captured
    call_info = captured[0][1]
    assert call_info.event_group == Litellm_EntityType.TEAM_MEMBER
    assert (call_info.spend, call_info.max_budget) == (spend, 0.10)
    assert (call_info.user_id, call_info.user_email) == ("user-1", "member@co.com")
    assert (call_info.team_id, call_info.team_alias, call_info.organization_id) == ("team-1", "platform", "org-1")
    assert call_info.max_budget_alert_emails == {"50": [], "100": ["finance@co.com"]}
    assert call_info.token is None


@pytest.mark.asyncio
async def test_team_member_max_budget_alert_check_drops_thresholds_outside_1_to_100():
    captured: list[CallInfo] = []

    class RecordingProxyLogging:
        async def budget_alerts(self, type, user_info):
            captured.append(user_info)

    team_member_max_budget_alert_check(
        team_id="team-1",
        team_alias="platform",
        team_metadata={
            "team_member_max_budget_alert_emails": {
                "0": ["a@co.com"],
                "50": [],
                "150": ["b@co.com"],
                "1" * (sys.int_info.default_max_str_digits + 1): ["c@co.com"],
            }
        },
        organization_id="org-1",
        user_id="user-1",
        user_email="member@co.com",
        proxy_logging_obj=RecordingProxyLogging(),
        spend=0.05,
        max_budget=0.10,
    )
    await asyncio.sleep(0)

    assert [call_info.max_budget_alert_emails for call_info in captured] == [{"50": []}], captured


@pytest.mark.asyncio
async def test_check_team_member_budget_dispatches_the_configured_alert_before_the_hard_cap():
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership

    captured: list[tuple[str, CallInfo]] = []

    class RecordingProxyLogging:
        async def budget_alerts(self, type, user_info):
            captured.append((type, user_info))

    team_object = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="platform",
        metadata={"team_member_max_budget_alert_emails": {"50": [], "100": ["finance@co.com"]}},
    )
    user_object = LiteLLM_UserTable(user_id="user-1", user_email="member@co.com")
    valid_token = UserAPIKeyAuth(token="tok-1", user_id="user-1", team_id="team-1")
    team_membership = LiteLLM_TeamMembership(
        user_id="user-1",
        team_id="team-1",
        spend=0.10,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.10),
    )

    async def spend_from_fallback(counter_key, fallback_spend, max_budget=None, **kwargs):
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", spend_from_fallback),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership", new_callable=AsyncMock, return_value=team_membership
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=MagicMock(),
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=RecordingProxyLogging(),
            )
    await asyncio.sleep(0)

    assert (exc_info.value.entity_type, exc_info.value.entity_id) == ("team_member", "user-1:team-1")
    assert [type for type, _ in captured] == ["max_budget_alert"], captured
    call_info = captured[0][1]
    assert call_info.event_group == Litellm_EntityType.TEAM_MEMBER
    assert (call_info.spend, call_info.max_budget) == (0.10, 0.10)
    assert (call_info.user_id, call_info.user_email, call_info.team_id) == ("user-1", "member@co.com", "team-1")
    assert call_info.max_budget_alert_emails == {"50": [], "100": ["finance@co.com"]}


TEAM_ALERT_CONFIG: Final = {"50": ["a@co.com"], "75": ["b@co.com"], "90": ["c@co.com"]}


class _RecordingProxyLogging:
    def __init__(self) -> None:
        self.alerts: Final[list[tuple[str, CallInfo]]] = []

    async def budget_alerts(self, type: str, user_info: CallInfo) -> None:
        self.alerts.append((type, user_info))


async def _counter_spend(value: float, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy import proxy_server
    from litellm.redis.stores.connection import connect
    from litellm.redis.stores.spend_counters import SpendCounterStore, team_counter

    store: Final = SpendCounterStore(connect(None).spend_counters())
    await store.set(team_counter("team-1"), value)
    monkeypatch.setattr(proxy_server, "spend_counter_store", store)


@pytest.mark.parametrize(
    "counter_spend, expect_alert",
    [(49.99, False), (50.0, True), (74.0, True), (90.0, True), (99.0, True)],
)
@pytest.mark.parametrize("send_percentage_alerts", [False, True])
@pytest.mark.asyncio
async def test_team_max_budget_check_dispatches_team_alert_from_the_shared_spend_counter(
    counter_spend: float, expect_alert: bool, send_percentage_alerts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    team_object: Final = LiteLLM_TeamTable(
        team_id="team-1",
        team_alias="platform",
        spend=0.0,
        max_budget=100.0,
        metadata={"max_budget_alert_emails": TEAM_ALERT_CONFIG},
    )
    proxy_logging_obj: Final = _RecordingProxyLogging()

    await _counter_spend(counter_spend, monkeypatch)
    await team_max_budget_check(
        team_object=team_object,
        valid_token=UserAPIKeyAuth(token="rotating-key", team_id="team-1", user_id="owner"),
        proxy_logging_obj=proxy_logging_obj,
        send_percentage_alerts=send_percentage_alerts,
    )
    await asyncio.sleep(0)

    if not expect_alert or not send_percentage_alerts:
        assert proxy_logging_obj.alerts == []
        return
    assert [type for type, _ in proxy_logging_obj.alerts] == ["max_budget_alert"]
    call_info: Final = proxy_logging_obj.alerts[0][1]
    assert call_info.event_group == Litellm_EntityType.TEAM
    assert (call_info.spend, call_info.max_budget) == (counter_spend, 100.0)
    assert (call_info.team_id, call_info.team_alias) == ("team-1", "platform")
    assert (call_info.token, call_info.user_id, call_info.user_email) == (None, None, None)
    assert call_info.max_budget_alert_emails == {"50": ["a@co.com"], "75": ["b@co.com"], "90": ["c@co.com"]}


@pytest.mark.parametrize("send_percentage_alerts", [False, True])
@pytest.mark.asyncio
async def test_team_max_budget_check_still_rejects_over_budget_after_dispatching_the_alert(
    send_percentage_alerts: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    team_object: Final = LiteLLM_TeamTable(
        team_id="team-1",
        max_budget=100.0,
        metadata={"max_budget_alert_emails": TEAM_ALERT_CONFIG},
    )
    proxy_logging_obj: Final = _RecordingProxyLogging()

    await _counter_spend(120.0, monkeypatch)
    with pytest.raises(litellm.BudgetExceededError) as exc_info:
        await team_max_budget_check(
            team_object=team_object,
            valid_token=UserAPIKeyAuth(token="tok", team_id="team-1"),
            proxy_logging_obj=proxy_logging_obj,
            send_percentage_alerts=send_percentage_alerts,
        )
    await asyncio.sleep(0)

    assert (exc_info.value.entity_type, exc_info.value.entity_id) == ("team", "team-1")
    expected: Final = ["max_budget_alert", "team_budget"] if send_percentage_alerts else ["team_budget"]
    assert sorted(type for type, _ in proxy_logging_obj.alerts) == expected


@pytest.mark.parametrize(
    "max_budget, metadata, spend",
    [
        (None, {"max_budget_alert_emails": TEAM_ALERT_CONFIG}, 90.0),
        (0.0, {"max_budget_alert_emails": TEAM_ALERT_CONFIG}, 90.0),
        (-5.0, {"max_budget_alert_emails": TEAM_ALERT_CONFIG}, 90.0),
        (float("inf"), {"max_budget_alert_emails": TEAM_ALERT_CONFIG}, 90.0),
        (100.0, {"max_budget_alert_emails": TEAM_ALERT_CONFIG}, 0.0),
        (100.0, None, 90.0),
        (100.0, {"cost_center": "eng"}, 90.0),
        (100.0, {"max_budget_alert_emails": "50"}, 90.0),
        (100.0, {"max_budget_alert_emails": {"abc": ["a@co.com"], "0": ["a@co.com"], "101": ["a@co.com"]}}, 90.0),
        (100.0, {"team_member_max_budget_alert_emails": TEAM_ALERT_CONFIG}, 90.0),
        (100.0, {"soft_budget_alerting_emails": ["a@co.com"]}, 90.0),
    ],
)
@pytest.mark.asyncio
async def test_team_max_budget_alert_check_stays_silent_without_an_effective_config(
    max_budget: float | None, metadata: dict[str, object] | None, spend: float
) -> None:
    proxy_logging_obj: Final = _RecordingProxyLogging()

    team_max_budget_alert_check(
        team_id="team-1",
        team_alias="platform",
        team_metadata=metadata,
        max_budget=max_budget,
        proxy_logging_obj=proxy_logging_obj,
        spend=spend,
    )
    await asyncio.sleep(0)

    assert proxy_logging_obj.alerts == []


@pytest.mark.parametrize(
    "raw_config, max_budget, expect_error",
    [
        ({"50": ["a@co.com"], "90": "b@co.com, c@co.com"}, 100.0, False),
        ({}, None, False),
        (None, None, False),
        ({"50": ["a@co.com"]}, None, True),
        ({"50": ["a@co.com"]}, 0.0, True),
        ({"50": ["a@co.com"]}, float("nan"), True),
        ("50", 100.0, True),
        (["50"], 100.0, True),
        ({"50": 7}, 100.0, True),
        ({"50": ["a@co.com", 7]}, 100.0, True),
        ({"50": []}, 100.0, True),
        ({"50": ""}, 100.0, True),
        ({"50": [" ", ""]}, 100.0, True),
        ({"50": " , , "}, 100.0, True),
        ({"50": ["ops@internal"]}, 100.0, False),
        ({"50": ["first.last+tag@sub.example.co.uk"]}, 100.0, False),
        ({"0": ["a@co.com"]}, 100.0, True),
        ({"101": ["a@co.com"]}, 100.0, True),
        ({"abc": ["a@co.com"]}, 100.0, True),
        ({"050": ["a@co.com"]}, 100.0, True),
        ({"7.5": ["a@co.com"]}, 100.0, True),
    ],
)
def test_team_max_budget_alert_emails_error_flags_only_configs_that_could_never_alert(
    raw_config: object, max_budget: float | None, expect_error: bool
) -> None:
    error: Final = team_max_budget_alert_emails_error(raw_config, max_budget)

    assert (error is not None) is expect_error, error


@pytest.mark.parametrize("pct", ["\u00b2", "\u0663\u0660", "\uff15\uff10"])
def test_non_ascii_digit_thresholds_are_rejected_on_write_and_ignored_at_runtime(pct: str) -> None:
    assert team_max_budget_alert_emails_error({pct: ["a@co.com"]}, 100.0) is not None


@pytest.mark.parametrize("pct", ["\u00b2", "\u0663\u0660", "\uff15\uff10"])
@pytest.mark.asyncio
async def test_runtime_alert_checks_skip_non_ascii_digit_thresholds_without_raising(pct: str) -> None:
    team_logging: Final = _RecordingProxyLogging()
    member_logging: Final = _RecordingProxyLogging()
    config: Final = {pct: ["bad@co.com"], "50": ["good@co.com"]}

    team_max_budget_alert_check(
        team_id="team-1",
        team_alias="platform",
        team_metadata={"max_budget_alert_emails": config},
        max_budget=100.0,
        proxy_logging_obj=team_logging,
        spend=60.0,
    )
    team_member_max_budget_alert_check(
        team_id="team-1",
        team_alias="platform",
        team_metadata={"team_member_max_budget_alert_emails": config},
        organization_id=None,
        user_id="user-1",
        user_email=None,
        proxy_logging_obj=member_logging,
        spend=60.0,
        max_budget=100.0,
    )
    await asyncio.sleep(0)

    assert [info.max_budget_alert_emails for _, info in team_logging.alerts] == [{"50": ["good@co.com"]}]
    assert [info.max_budget_alert_emails for _, info in member_logging.alerts] == [{"50": ["good@co.com"]}]


@pytest.mark.asyncio
async def test_personal_key_owner_teams_reports_over_budget_and_blocked_teams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    cache: Final = UserApiKeyCache()
    logging_obj: Final = ProxyLogging(user_api_key_cache=cache)
    owner: Final = LiteLLM_UserTable(
        user_id="owner",
        teams=["team-a", "team-b", "team-blocked", "team-other-org"],
    )
    loaded_teams: Final = {
        "team-a": LiteLLM_TeamTable(team_id="team-a", organization_id="org-1"),
        "team-b": LiteLLM_TeamTable(team_id="team-b", organization_id="org-1"),
        "team-blocked": LiteLLM_TeamTable(team_id="team-blocked", organization_id="org-1", blocked=True),
        "team-other-org": LiteLLM_TeamTable(team_id="team-other-org", organization_id="org-2"),
    }
    memberships: Final = {
        "team-a": LiteLLM_TeamMembership(
            user_id="owner",
            team_id="team-a",
            spend=1.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=5.0),
        ),
        "team-b": LiteLLM_TeamMembership(
            user_id="owner",
            team_id="team-b",
            spend=1.0,
            litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0),
        ),
    }
    get_user = AsyncMock(return_value=owner)
    get_membership = AsyncMock(side_effect=lambda *, team_id, **_: memberships[team_id])

    async def get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTable:
        return loaded_teams[team_id]

    async def current_spend(
        counter_key: str,
        fallback_spend: float,
        max_budget: float | None = None,
    ) -> float:
        assert counter_key.startswith("spend:team_member:") and max_budget is not None
        return fallback_spend

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(auth_checks, "get_user_object", get_user)
    monkeypatch.setattr(auth_checks, "get_team_object", get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", get_membership)
    monkeypatch.setattr(proxy_server, "get_current_spend", current_spend)

    result: Final = await personal_key_owner_teams_with_status(
        valid_token=UserAPIKeyAuth(api_key="sk-personal", user_id="owner", org_id="org-1"),
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
    )

    assert tuple(team.team_id for team in result.teams) == ("team-a",)
    assert {team.team_id for team in result.withheld} == {"team-b", "team-blocked"}
    assert all(team.team_id != "team-other-org" for team in (*result.teams, *result.withheld))
    assert result.unreadable is False
    assert get_user.await_count == 1
    assert {call.kwargs["team_id"] for call in get_membership.await_args_list} == {"team-a", "team-b"}


@pytest.mark.asyncio
async def test_personal_key_owner_teams_check_db_only_refreshes_cached_owner(
    rust_auth_stores: RustAuthStores,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    user_id = "owner-cache-refresh"
    cached_owner: Final = LiteLLM_UserTable(
        user_id=user_id,
        user_email="owner@example.com",
        teams=["team-a"],
    )
    database_owner: Final = LiteLLM_UserTable(
        user_id=user_id,
        user_email="owner@example.com",
        teams=[],
    )
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(key=AuthObject.user(user_id), value=cached_owner, model_type=LiteLLM_UserTable)
    logging_obj: Final = ProxyLogging(user_api_key_cache=cache)
    prisma: Final = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma)
    prisma.writer_db.litellm_usertable.find_unique = AsyncMock(return_value=database_owner)
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=LiteLLM_TeamTable(team_id="team-a")))
    monkeypatch.setattr(auth_checks, "get_team_membership", AsyncMock(return_value=None))
    valid_token: Final = UserAPIKeyAuth(api_key="sk-personal", user_id=user_id)

    cached_result: Final = await personal_key_owner_teams_with_status(
        valid_token=valid_token,
        prisma_client=prisma,
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
    )
    fresh_result: Final = await personal_key_owner_teams_with_status(
        valid_token=valid_token,
        prisma_client=prisma,
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
        check_db_only=True,
    )

    assert tuple(team.team_id for team in cached_result.teams) == ("team-a",)
    assert fresh_result.teams == ()
    prisma.writer_db.litellm_usertable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
async def test_personal_key_owner_teams_check_db_only_uses_fresh_membership_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    user_id: Final = "owner-membership-refresh"
    team_id: Final = "team-membership-refresh"
    cached_membership: Final = LiteLLM_TeamMembership(
        user_id=user_id,
        team_id=team_id,
        spend=1.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=5.0),
    )
    database_membership: Final = LiteLLM_TeamMembership(
        user_id=user_id,
        team_id=team_id,
        spend=10.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=5.0),
    )
    store: Final = _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(),
        AsyncMock(return_value=database_membership.model_dump_json()),
    )
    prisma: Final = MagicMock()
    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id),
        value=cached_membership,
        model_type=LiteLLM_TeamMembership,
    )
    logging_obj: Final = ProxyLogging(user_api_key_cache=cache)
    owner: Final = LiteLLM_UserTable(user_id=user_id, teams=[team_id])
    team: Final = LiteLLM_TeamTable(team_id=team_id)

    async def current_spend(
        counter_key: str,
        fallback_spend: float,
        max_budget: float | None = None,
    ) -> float:
        return fallback_spend

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)
    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=owner))
    monkeypatch.setattr(auth_checks, "get_team_object", AsyncMock(return_value=team))
    monkeypatch.setattr(proxy_server, "get_current_spend", current_spend)
    valid_token: Final = UserAPIKeyAuth(api_key="sk-personal", user_id=user_id)

    cached_result: Final = await personal_key_owner_teams_with_status(
        valid_token=valid_token,
        prisma_client=prisma,
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
    )
    fresh_result: Final = await personal_key_owner_teams_with_status(
        valid_token=valid_token,
        prisma_client=prisma,
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
        check_db_only=True,
    )

    assert tuple(team.team_id for team in cached_result.teams) == (team_id,)
    assert cached_result.withheld == ()
    assert fresh_result.teams == ()
    assert tuple(team.team_id for team in fresh_result.withheld) == (team_id,)
    store.reader.assert_not_awaited()
    store.writer.assert_awaited_once()


@pytest.mark.parametrize(
    "spend, max_budget, expect_alert",
    [
        (80.0, 100.0, True),  # At 80% threshold (alert threshold)
        (90.0, 100.0, True),  # Above threshold, below max_budget
        (79.0, 100.0, False),  # Below threshold
        (100.0, 100.0, False),  # At max_budget (not below, so no alert)
        (110.0, 100.0, False),  # Above max_budget (already exceeded)
        (100.0, None, False),  # No max_budget set
        (0.0, 100.0, False),  # Spend is 0
    ],
)
@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_scenarios(spend, max_budget, expect_alert):
    """Test _virtual_key_max_budget_alert_check with various spend and max_budget scenarios"""
    alert_triggered = False

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered
            alert_triggered = True
            assert type == "max_budget_alert"
            assert isinstance(user_info, CallInfo)

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=spend,
        max_budget=max_budget,
        user_id="test-user",
        key_alias="test-key",
    )

    proxy_logging_obj = MockProxyLogging()

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=proxy_logging_obj,
        user_obj=None,
    )

    await asyncio.sleep(0.1)

    assert alert_triggered == expect_alert, (
        f"Expected alert_triggered to be {expect_alert} for spend={spend}, max_budget={max_budget}"
    )


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_with_multi_threshold_map():
    """Test that max_budget_alert_emails map from metadata is attached to CallInfo on the new path"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info

    alert_config = {
        "50": ["finance@co.com"],
        "75": ["finance@co.com", "bu_lead@co.com"],
    }
    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=60.0,
        max_budget=100.0,
        user_id="test-user",
        key_alias="test-key",
        metadata={"max_budget_alert_emails": alert_config},
    )
    user_obj = LiteLLM_UserTable(
        user_id="test-user",
        user_email="owner@co.com",
        max_budget=None,
    )

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=MockProxyLogging(),
        user_obj=user_obj,
    )
    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.max_budget_alert_emails == alert_config
    assert captured_call_info.user_email == "owner@co.com"
    assert captured_call_info.event_group == Litellm_EntityType.KEY


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_old_path_no_map():
    """Test that old single-threshold path is used when no max_budget_alert_emails in metadata"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info

    # spend=90 is above 80% of 100 → old path should fire
    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=90.0,
        max_budget=100.0,
        user_id="test-user",
        key_alias="test-key",
        metadata={},
    )

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=MockProxyLogging(),
        user_obj=None,
    )
    await asyncio.sleep(0.1)

    assert alert_triggered is True
    assert captured_call_info is not None
    assert captured_call_info.max_budget_alert_emails is None


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_old_path_below_threshold_no_alert():
    """Test that old path does NOT fire when spend is below 80% and no map is set"""
    alert_triggered = False

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered
            alert_triggered = True

    # spend=50 is below 80% of 100 → should NOT fire
    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=50.0,
        max_budget=100.0,
        user_id="test-user",
        key_alias="test-key",
        metadata={},
    )

    await virtual_key_max_budget_alert_check(
        valid_token=valid_token,
        proxy_logging_obj=MockProxyLogging(),
        user_obj=None,
    )
    await asyncio.sleep(0.1)

    assert alert_triggered is False


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_global_fallback():
    """Test that litellm.default_key_max_budget_alert_emails is used when key metadata has no map"""
    alert_triggered = False
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal alert_triggered, captured_call_info
            alert_triggered = True
            captured_call_info = user_info

    global_config = {
        "50": ["global-finance@co.com"],
        "75": ["global-finance@co.com", "global-lead@co.com"],
    }
    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=60.0,
        max_budget=100.0,
        user_id="test-user",
        key_alias="test-key",
        metadata={},  # no per-key config
    )

    import litellm

    original = litellm.default_key_max_budget_alert_emails
    try:
        litellm.default_key_max_budget_alert_emails = global_config
        await virtual_key_max_budget_alert_check(
            valid_token=valid_token,
            proxy_logging_obj=MockProxyLogging(),
            user_obj=None,
        )
        await asyncio.sleep(0.1)

        assert alert_triggered is True
        assert captured_call_info.max_budget_alert_emails == global_config
    finally:
        litellm.default_key_max_budget_alert_emails = original


@pytest.mark.asyncio
async def test_virtual_key_max_budget_alert_check_per_key_merges_with_global():
    """Test that per-key and global configs are additively merged"""
    captured_call_info = None

    class MockProxyLogging:
        async def budget_alerts(self, type, user_info):
            nonlocal captured_call_info
            captured_call_info = user_info

    per_key_config = {"50": ["per-key@co.com"]}
    global_config = {"75": ["global@co.com"]}

    valid_token = UserAPIKeyAuth(
        token="test-token",
        spend=60.0,
        max_budget=100.0,
        user_id="test-user",
        key_alias="test-key",
        metadata={"max_budget_alert_emails": per_key_config},
    )

    import litellm

    original = litellm.default_key_max_budget_alert_emails
    try:
        litellm.default_key_max_budget_alert_emails = global_config
        await virtual_key_max_budget_alert_check(
            valid_token=valid_token,
            proxy_logging_obj=MockProxyLogging(),
            user_obj=None,
        )
        await asyncio.sleep(0.1)

        # Additive merge: both thresholds present, recipients merged per threshold
        assert captured_call_info.max_budget_alert_emails == {
            "50": ["per-key@co.com"],
            "75": ["global@co.com"],
        }
    finally:
        litellm.default_key_max_budget_alert_emails = original


@pytest.mark.asyncio
async def test_custom_auth_common_checks_opt_in():
    """
    Test that common_checks only runs for a custom-auth deployment when
    custom_auth_run_common_checks is explicitly set to True in general_settings.

    After the centralization refactor, common_checks runs in the
    ``user_api_key_auth`` wrapper via ``run_centralized_common_checks``
    (not inside ``_run_post_custom_auth_checks``). The opt-in flag now
    gates the centralized gate for custom-auth deployments, preserving
    the pre-existing RPS guarantee for custom-auth hot paths.
    """
    import litellm.proxy.proxy_server as _proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import run_centralized_common_checks

    valid_token = UserAPIKeyAuth(token="test-token", user_id="u1")
    mock_request = MagicMock()

    def _attrs(flag, user_custom_auth):
        return {
            "prisma_client": None,
            "user_api_key_cache": MagicMock(),
            "proxy_logging_obj": MagicMock(),
            "general_settings": ({"custom_auth_run_common_checks": True} if flag else {}),
            "llm_router": None,
            "user_custom_auth": user_custom_auth,
            "litellm_proxy_admin_name": "admin",
            "master_key": "sk-test-master",
        }

    # Default (no flag) with custom auth configured — centralized gate
    # SHOULD skip to preserve custom-auth RPS.
    attrs = _attrs(flag=False, user_custom_auth=AsyncMock())
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_common:
            await run_centralized_common_checks(
                user_api_key_auth_obj=valid_token,
                request=mock_request,
                request_data={},
                route="/chat/completions",
            )
            mock_common.assert_not_called()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)

    # With flag=True and custom auth configured — common_checks SHOULD run.
    attrs = _attrs(flag=True, user_custom_auth=AsyncMock())
    originals = {a: getattr(_proxy_server_mod, a, None) for a in attrs}
    try:
        for k, v in attrs.items():
            setattr(_proxy_server_mod, k, v)
        with patch(
            "litellm.proxy.auth.user_api_key_auth.common_checks",
            new_callable=AsyncMock,
        ) as mock_common:
            await run_centralized_common_checks(
                user_api_key_auth_obj=valid_token,
                request=mock_request,
                request_data={},
                route="/chat/completions",
            )
            mock_common.assert_called_once()
    finally:
        for k, v in originals.items():
            setattr(_proxy_server_mod, k, v)


# =====================================================================
# Spend counter budget check tests (v2 — Redis-backed spend counters)
# =====================================================================


@pytest.mark.asyncio
async def test_virtual_key_budget_check_reads_from_spend_counter():
    """Budget check should use get_current_spend when counter exists,
    even if cached object shows lower spend."""
    from litellm.proxy.utils import ProxyLogging

    valid_token = UserAPIKeyAuth(
        token="test-hashed-token",
        spend=0.0,  # stale — counter has 1.5
        max_budget=1.0,
        user_id="test-user",
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)
    proxy_logging_obj.budget_alerts = AsyncMock()

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:key:test-hashed-token":
            return 1.5
        return fallback_spend

    with patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.max_budget == 1.0
        assert exc_info.value.entity_type == "key"
        assert exc_info.value.entity_id == "test-hashed-token"


@pytest.mark.asyncio
async def test_virtual_key_budget_check_fallback_no_counter():
    """When counter doesn't exist, budget check should fall back
    to cached object's spend via fallback_spend."""
    from litellm.proxy.utils import ProxyLogging

    valid_token = UserAPIKeyAuth(
        token="test-hashed-token",
        spend=15.0,
        max_budget=10.0,
        user_id="test-user",
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)
    proxy_logging_obj.budget_alerts = AsyncMock()

    # get_current_spend returns fallback_spend when no counter exists
    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        return fallback_spend

    with patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )
        assert exc_info.value.current_cost == 15.0


# =====================================================================
# Throttle-on-budget-exceeded tests (LIT-3894): an over-budget key that
# opted in is throttled to a global % of its TPM/RPM instead of blocked.
# =====================================================================


def _over_budget_token(**overrides) -> UserAPIKeyAuth:
    base = dict(
        token="throttle-token",
        spend=20.0,
        max_budget=10.0,
        user_id="test-user",
    )
    base.update(overrides)
    return UserAPIKeyAuth(**base)


def _patched_spend(value: float):
    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        return value

    return patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend)


def _budget_logging_obj():
    from litellm.proxy.utils import ProxyLogging

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)
    proxy_logging_obj.budget_alerts = AsyncMock()
    return proxy_logging_obj


@pytest.mark.parametrize(
    "limit, pct, expected",
    [
        (1000, 0.1, 100),
        (100, 0.1, 10),
        (1, 0.1, 1),  # floor would be 0; trickle of 1 keeps the key alive
        (None, 0.1, None),
        (50, 0.5, 25),
        (1000, None, 1000),  # no percentage -> limit unchanged
    ],
)
def test_throttled_limit(limit, pct, expected):
    from litellm.proxy.auth.budget_throttle import throttled_limit

    assert throttled_limit(limit, pct) == expected


@pytest.mark.asyncio
async def test_budget_exceeded_throttles_instead_of_blocking(monkeypatch):
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", 0.1)
    valid_token = _over_budget_token(
        tpm_limit=1000,
        rpm_limit=100,
        metadata={"throttle_on_budget_exceeded": True},
    )

    with _patched_spend(20.0):
        await virtual_key_max_budget_check(
            valid_token=valid_token,
            proxy_logging_obj=_budget_logging_obj(),
        )

    # persistent limits are untouched (so the throttle never compounds); the
    # request-scoped percentage is what the rate limiter scales by
    assert valid_token.budget_throttle_pct == 0.1
    assert valid_token.tpm_limit == 1000
    assert valid_token.rpm_limit == 100
    # the request-scoped decision must not leak into serialized responses
    assert "budget_throttle_pct" not in valid_token.model_dump()


@pytest.mark.asyncio
async def test_budget_throttle_decision_cleared_before_caching():
    """The request-scoped throttle decision must not persist into the key cache,
    otherwise it would re-apply (and compound) on every subsequent request."""
    from litellm.proxy.auth.auth_checks import copy_user_api_key_auth_for_cache

    valid_token = _over_budget_token(tpm_limit=1000, rpm_limit=100, metadata={"throttle_on_budget_exceeded": True})
    valid_token.budget_throttle_pct = 0.1

    cached = copy_user_api_key_auth_for_cache(user_api_key_obj=valid_token)

    assert cached.budget_throttle_pct is None
    assert cached.tpm_limit == 1000
    assert cached.rpm_limit == 100


@pytest.mark.asyncio
async def test_budget_exceeded_throttle_no_configured_limits(monkeypatch):
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", 0.1)
    valid_token = _over_budget_token(metadata={"throttle_on_budget_exceeded": True})
    assert valid_token.tpm_limit is None
    assert valid_token.rpm_limit is None

    with _patched_spend(20.0):
        with pytest.raises(litellm.BudgetExceededError):
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=_budget_logging_obj(),
            )

    assert valid_token.budget_throttle_pct is None


@pytest.mark.asyncio
async def test_budget_exceeded_not_opted_in_still_blocks(monkeypatch):
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", 0.1)
    valid_token = _over_budget_token(tpm_limit=1000, rpm_limit=100)

    with _patched_spend(20.0):
        with pytest.raises(litellm.BudgetExceededError):
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=_budget_logging_obj(),
            )

    assert valid_token.budget_throttle_pct is None


@pytest.mark.parametrize("pct", [None, 0, 1.5, -0.1, True])
@pytest.mark.asyncio
async def test_budget_exceeded_invalid_percentage_blocks(monkeypatch, pct):
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", pct)
    valid_token = _over_budget_token(
        tpm_limit=1000,
        rpm_limit=100,
        metadata={"throttle_on_budget_exceeded": True},
    )

    with _patched_spend(20.0):
        with pytest.raises(litellm.BudgetExceededError):
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=_budget_logging_obj(),
            )

    assert valid_token.budget_throttle_pct is None


@pytest.mark.asyncio
async def test_under_budget_does_not_throttle(monkeypatch):
    monkeypatch.setattr(litellm, "budget_exceeded_throttle_percentage", 0.1)
    valid_token = _over_budget_token(
        max_budget=100.0,
        tpm_limit=1000,
        rpm_limit=100,
        metadata={"throttle_on_budget_exceeded": True},
    )

    with _patched_spend(5.0):
        await virtual_key_max_budget_check(
            valid_token=valid_token,
            proxy_logging_obj=_budget_logging_obj(),
        )

    assert valid_token.budget_throttle_pct is None


@pytest.mark.asyncio
async def test_team_budget_check_reads_from_spend_counter():
    """Team budget check should use get_current_spend when counter exists."""
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        spend=0.0,  # stale
        max_budget=1.0,
    )
    valid_token = UserAPIKeyAuth(token="test-token", team_id="test-team")

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)
    proxy_logging_obj.budget_alerts = AsyncMock()

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team:test-team":
            return 1.5
        return fallback_spend

    with patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await team_max_budget_check(
                team_object=team_object,
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.entity_type == "team"
        assert exc_info.value.entity_id == "test-team"


@pytest.mark.asyncio
async def test_end_user_budget_check_reads_from_spend_counter():
    """End-user budget check should use get_current_spend when counter exists."""
    end_user_object = LiteLLM_EndUserTable(
        user_id="customer-1",
        blocked=False,
        spend=0.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0),
    )

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:end_user:customer-1":
            return 1.5
        return fallback_spend

    with patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await check_end_user_budget(
                end_user_obj=end_user_object,
                route="/chat/completions",
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.max_budget == 1.0
        assert exc_info.value.entity_type == "end_user"
        assert exc_info.value.entity_id == "customer-1"


@pytest.mark.asyncio
async def test_tag_budget_check_reads_from_spend_counter():
    """Tag budget check should use get_current_spend when counter exists."""
    from litellm.proxy.utils import ProxyLogging

    tag_object = LiteLLM_TagTable(
        tag_name="paid-tag",
        spend=0.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0),
    )

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:tag:paid-tag":
            return 1.5
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_tag_objects_batch",
            new_callable=AsyncMock,
            return_value={"paid-tag": tag_object},
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _tag_max_budget_check(
                request_body={"metadata": {"tags": ["paid-tag"]}},
                prisma_client=MagicMock(),
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
                valid_token=UserAPIKeyAuth(token="test-token"),
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.max_budget == 1.0
        assert exc_info.value.entity_type == "tag"
        assert exc_info.value.entity_id == "paid-tag"


@pytest.mark.asyncio
async def test_team_member_budget_check_reads_from_spend_counter():
    """Team member budget check should use get_current_spend when counter exists."""
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(team_id="test-team")
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,  # stale
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=1.0),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 1.5
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=MagicMock(),
                user_api_key_cache=MagicMock(),
                proxy_logging_obj=proxy_logging_obj,
            )
        assert exc_info.value.current_cost == 1.5
        assert exc_info.value.entity_type == "team_member"
        assert exc_info.value.entity_id == "test-user:test-team"


class TestGuardrailModificationCheck:
    """Defense-in-depth: `guardrail_modification_check` must 403 when the
    caller's metadata attempts to modify any guardrail-related key and the
    team lacks the `modify_guardrails` permission. Checks both the
    historically-covered `guardrails` list and the bypass toggles that
    `_get_admin_metadata` silently ignores at read time.
    """

    def _call(self, request_body):
        from litellm.proxy.auth.auth_checks import guardrail_modification_check

        team_object = MagicMock()
        team_object.metadata = {}  # no permission
        return guardrail_modification_check(request_body=request_body, team_object=team_object)

    def test_noop_when_no_guardrail_keys_present(self):
        # no-op — should return silently
        self._call({"metadata": {"unrelated": "value"}})

    def test_rejects_guardrails_list(self):
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": {"guardrails": ["custom"]}})
            assert exc.value.status_code == 403

    def test_rejects_disable_global_guardrails_plural(self):
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": {"disable_global_guardrails": True}})
            assert exc.value.status_code == 403

    def test_rejects_disable_global_guardrail_singular(self):
        """VERIA-28's originally-reported singular-key typo variant."""
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": {"disable_global_guardrail": True}})
            assert exc.value.status_code == 403

    def test_rejects_opted_out_global_guardrails(self):
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": {"opted_out_global_guardrails": ["some_guardrail"]}})
            assert exc.value.status_code == 403

    @pytest.mark.parametrize(
        "key",
        [
            "guardrails",
            "disable_global_guardrails",
            "disable_global_guardrail",
            "opted_out_global_guardrails",
        ],
    )
    @pytest.mark.parametrize("empty_value", [{}, [], "", 0, False])
    def test_rejects_empty_value_modification(self, key, empty_value):
        """Regression: an explicitly-supplied empty/falsy value still expresses
        intent to modify and must trigger the permission check. Truthiness-based
        gating let callers bypass the check by sending e.g.
        ``metadata={"guardrails": {}}``, which downstream evaluation interpreted
        as "disable all guardrails" while the auth layer treated it as no-op.
        """
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": {key: empty_value}})
            assert exc.value.status_code == 403

    def test_rejects_injection_via_litellm_metadata_key(self):
        """Caller can populate the OTHER metadata key; that must also 403."""
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"litellm_metadata": {"disable_global_guardrails": True}})
            assert exc.value.status_code == 403

    def test_rejects_root_level_injection(self):
        """Top-level injection (`request_body["disable_global_guardrails"]`)
        was VERIA-28's easiest variant to hit — keep it rejected."""
        from fastapi import HTTPException

        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"disable_global_guardrails": True})
            assert exc.value.status_code == 403

    def test_allows_when_team_has_permission(self):
        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=True,
        ):
            # no-op, should not raise
            self._call({"metadata": {"disable_global_guardrails": True}})

    def test_rejects_string_encoded_metadata_bypass(self):
        """Regression: attacker sends metadata as JSON string to bypass the
        isinstance(dict) guard. The check must coerce the string to dict
        and evaluate guardrail modification keys inside it."""
        import json as _json

        from fastapi import HTTPException

        attacker_payload = {"disable_global_guardrails": True}
        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"metadata": _json.dumps(attacker_payload)})
            assert exc.value.status_code == 403

    def test_rejects_string_encoded_litellm_metadata_bypass(self):
        """Same bypass via the litellm_metadata key."""
        import json as _json

        from fastapi import HTTPException

        attacker_payload = {"guardrails": ["evaded"]}
        with patch(
            "litellm.proxy.guardrails.guardrail_helpers.can_modify_guardrails",
            return_value=False,
        ):
            with pytest.raises(HTTPException) as exc:
                self._call({"litellm_metadata": _json.dumps(attacker_payload)})
            assert exc.value.status_code == 403

    def test_noop_when_string_is_not_json_object(self):
        """Unparseable strings should not trigger a 403 — they have no keys."""
        self._call({"metadata": "not-json"})
        self._call({"metadata": '"just a string"'})


def _member_without_row_prisma(max_budget: float) -> MagicMock:
    budget_row: Final = MagicMock()
    budget_row.max_budget = max_budget
    budget_row.dict = MagicMock(return_value={"budget_id": "budget-default", "max_budget": max_budget})
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=budget_row)
    return prisma_client


async def _check_member_without_membership_row(prisma_client: MagicMock) -> None:
    from litellm.proxy.utils import ProxyLogging

    await _check_team_member_budget(
        team_object=LiteLLM_TeamTable(team_id="team-1", metadata={"team_member_budget_id": "budget-default"}),
        user_object=LiteLLM_UserTable(user_id="user-1"),
        valid_token=UserAPIKeyAuth(token="tok-1", user_id="user-1", team_id="team-1"),
        prisma_client=prisma_client,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
    )


@pytest.mark.asyncio
async def test_fail_closed_rejects_member_without_membership_row_with_a_403_naming_member_add(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from fastapi import HTTPException

    import litellm.proxy.proxy_server as ps
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    spend: Final = FakeSpendCounters(redis={})
    prisma_client: Final = _member_without_row_prisma(100.0)
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    membership_store: Final = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(return_value=None))
    monkeypatch.setattr(ps, "general_settings", {"fail_closed_budget_enforcement": True})
    monkeypatch.setattr(ps, "spend_counter_store", spend.store())
    monkeypatch.setattr(ps, "prisma_client", prisma_client)

    with pytest.raises(HTTPException) as exc_info:
        await _check_member_without_membership_row(prisma_client)

    assert exc_info.value.status_code == 403
    message: Final = str(exc_info.value.detail)
    assert "user-1" in message and "team-1" in message and "/team/member_add" in message
    membership_store.reader.assert_awaited_once()
    assert spend.commands == []


@pytest.mark.asyncio
async def test_fail_closed_off_still_admits_member_without_membership_row(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    import litellm.proxy.proxy_server as ps
    from tests.unit.redis.stores.spend_counters_double import FakeSpendCounters

    spend: Final = FakeSpendCounters(redis={})
    prisma_client: Final = _member_without_row_prisma(100.0)
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    membership_store: Final = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(return_value=None))
    monkeypatch.setattr(ps, "general_settings", {})
    monkeypatch.setattr(ps, "spend_counter_store", spend.store())
    monkeypatch.setattr(ps, "prisma_client", prisma_client)

    await _check_member_without_membership_row(prisma_client)

    assert spend.commands, "the member budget check must still read the spend counter with the flag off"
    membership_store.reader.assert_awaited_once()


@pytest.mark.asyncio
async def test_team_member_budget_check_falls_back_to_team_default_budget_id(rust_auth_stores: RustAuthStores):
    """When a member's TeamMembership has no linked budget row, the check
    should fall back to team.metadata["team_member_budget_id"] and still
    enforce the cap. Pre-fix, this path silently skipped enforcement."""
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    # Membership row without an attached budget.
    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id=None,
        litellm_budget_table=None,
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    fake_budget_row = MagicMock()
    fake_budget_row.max_budget = 50.0
    fake_budget_row.dict = MagicMock(return_value={"budget_id": "budget-default", "max_budget": 50.0})

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=fake_budget_row)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 70.0
        return fallback_spend

    user_api_key_cache = UserApiKeyCache()

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
        assert exc_info.value.current_cost == 70.0
        assert exc_info.value.max_budget == 50.0

    # First call did perform the fallback DB lookup.
    prisma_client.db.litellm_budgettable.find_unique.assert_awaited_once()

    # Second call hits the cached budget row, no additional prisma read.
    prisma_client.db.litellm_budgettable.find_unique.reset_mock()
    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as second_exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )
    # The cached $50 cap is still being applied (not a coincidental skip)
    assert second_exc_info.value.current_cost == 70.0
    assert second_exc_info.value.max_budget == 50.0
    prisma_client.db.litellm_budgettable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_team_member_budget_check_per_member_override_wins_over_team_default(rust_auth_stores: RustAuthStores):
    """If a member has a per-member budget AND the team carries a
    team_member_budget_id default, the per-member value wins and the
    fallback prisma lookup is never performed."""
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-override",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=200.0),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    # Team-default row resolves to $50. If the fallback fired (it must
    # not here), spend $70 would exceed that $50 cap and raise.
    fake_budget_row = MagicMock()
    fake_budget_row.max_budget = 50.0

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=fake_budget_row)

    mocked_spend = 70.0

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return mocked_spend
        return fallback_spend

    # 1. spend ($70) < per-member cap ($200) → no raise, no fallback lookup.
    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        await _check_team_member_budget(
            team_object=team_object,
            user_object=user_object,
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=proxy_logging_obj,
        )

    prisma_client.db.litellm_budgettable.find_unique.assert_not_awaited()

    # 2. Now push spend above the per-member cap ($200). Must raise with
    # max_budget=200 to prove the per-member cap is the value being
    # enforced (not just that enforcement silently skipped).
    mocked_spend = 250.0
    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=UserApiKeyCache(),
                proxy_logging_obj=proxy_logging_obj,
            )
    assert exc_info.value.current_cost == 250.0
    assert exc_info.value.max_budget == 200.0


@pytest.mark.asyncio
async def test_team_member_budget_check_null_clone_falls_back_to_team_default(rust_auth_stores: RustAuthStores):
    """Per-member NULL max_budget falls through to the team default cap."""
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    # Per-member row exists with NULL max_budget (the cloned-from-incomplete-default case).
    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-clone",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=None),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    fake_default_row = MagicMock()
    fake_default_row.max_budget = 65.0
    fake_default_row.dict = MagicMock(return_value={"budget_id": "budget-default", "max_budget": 65.0})

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=fake_default_row)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 500.0
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=UserApiKeyCache(),
                proxy_logging_obj=proxy_logging_obj,
            )

    assert exc_info.value.current_cost == 500.0
    assert exc_info.value.max_budget == 65.0
    prisma_client.db.litellm_budgettable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
async def test_team_member_budget_check_null_clone_with_null_default_skips_enforcement(
    rust_auth_stores: RustAuthStores,
):
    """When per-member and team default are both NULL, enforcement still skips."""
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-clone",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=None),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    fake_default_row = MagicMock()
    fake_default_row.max_budget = None
    fake_default_row.dict = MagicMock(return_value={"budget_id": "budget-default", "max_budget": None})

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=fake_default_row)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 1000.0
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        # No raise: both rows are NULL, so enforcement is correctly skipped.
        await _check_team_member_budget(
            team_object=team_object,
            user_object=user_object,
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=proxy_logging_obj,
        )


@pytest.mark.asyncio
async def test_team_member_budget_check_zero_team_default_treated_as_no_cap(rust_auth_stores: RustAuthStores):
    """A team default budget with max_budget=0.0 (likely a stale/accidental
    write) must not block every member. The fallback path treats 0 as
    "no cap"; per-member rows still respect 0 as an explicit disable."""
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    # No per-member row -> falls through to team default.
    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id=None,
        litellm_budget_table=None,
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    # Team default budget row with max_budget=0.0 (the regression trigger).
    fake_default_row = MagicMock()
    fake_default_row.max_budget = 0.0
    fake_default_row.dict = MagicMock(return_value={"budget_id": "budget-default", "max_budget": 0.0})

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=fake_default_row)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 0.0
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        # No raise: 0.0 cap is treated as "no cap configured".
        await _check_team_member_budget(
            team_object=team_object,
            user_object=user_object,
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=proxy_logging_obj,
        )


@pytest.mark.asyncio
async def test_team_member_budget_check_zero_per_member_row_still_blocks(rust_auth_stores: RustAuthStores):
    """A per-member row with max_budget=0.0 is treated as an explicit admin
    disable - enforcement still blocks. Only the team-default fallback
    path treats 0 as no cap."""
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(
        team_id="test-team",
        metadata={"team_member_budget_id": "budget-default"},
    )
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    # Per-member row with max_budget=0.0 - admin intent: disable this user.
    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-disable",
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=0.0),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 0.0
        return fallback_spend

    with (
        patch("litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend),
        patch(
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=UserApiKeyCache(),
                proxy_logging_obj=proxy_logging_obj,
            )
    assert exc_info.value.max_budget == 0.0


# --- resolve_and_validate_end_user_id ---------------------------------------


@pytest.fixture
def _validate_flag_on(monkeypatch):
    """Enable opt-in DB validation for the duration of a test."""
    import litellm

    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)


def _validation_cache():
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    cache.async_set_cache = AsyncMock()
    return cache


def _patch_validation_helpers(monkeypatch, *, end_user=None, user=None):
    """Stub out the DB helpers resolve_and_validate_end_user_id delegates to."""
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(auth_checks, "get_end_user_object", AsyncMock(return_value=end_user))
    monkeypatch.setattr(auth_checks, "get_user_object", AsyncMock(return_value=user))


@pytest.mark.asyncio
async def test_resolve_end_user_returns_none_for_none_input(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()
    assert (
        await resolve_and_validate_end_user_id(
            raw_end_user_id=None,
            prisma_client=MagicMock(),
            user_api_key_cache=cache,
        )
        is None
    )


@pytest.mark.asyncio
async def test_resolve_end_user_passes_through_when_flag_disabled(monkeypatch):
    """Default behaviour: flag is off, arbitrary ids pass through untouched."""
    import litellm
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)
    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="codex-session-abc",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "codex-session-abc"
    cache.async_set_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_end_user_passes_through_when_no_prisma_client(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="alice@example.com",
        prisma_client=None,
        user_api_key_cache=cache,
    )
    assert result == "alice@example.com"


@pytest.mark.asyncio
async def test_resolve_end_user_matches_end_user_table(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch, end_user=MagicMock())
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="customer-123",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "customer-123"
    cache.async_set_cache.assert_awaited_once()
    kwargs = cache.async_set_cache.await_args.kwargs
    assert kwargs["key"] == AuthObject.end_user_validation("customer-123")
    assert kwargs["value"] == "valid"


@pytest.mark.asyncio
async def test_resolve_end_user_matches_user_table_by_user_id(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch, user=MagicMock())
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="user-xyz",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "user-xyz"
    # email fallback should not run for a non-email input


@pytest.mark.asyncio
async def test_resolve_end_user_matches_user_table_by_email(_validate_flag_on, monkeypatch):
    """Email-shaped ids route through get_user_object with user_email set.

    The fuzzy lookup must happen inside get_user_object so it shares the
    _should_check_db throttle and user_api_key_cache — no direct raw
    Prisma calls on the auth path.
    """
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch, user=MagicMock())
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="Alice@Example.com",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "Alice@Example.com"
    auth_checks.get_user_object.assert_awaited_once()
    user_kwargs = auth_checks.get_user_object.await_args.kwargs
    assert user_kwargs["user_id"] == "Alice@Example.com"
    assert user_kwargs["user_email"] == "Alice@Example.com"


@pytest.mark.asyncio
async def test_resolve_end_user_non_email_id_does_not_pass_user_email(_validate_flag_on, monkeypatch):
    """Non-email ids skip the email fuzzy path to avoid a pointless DB hit."""
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch, user=MagicMock())
    cache = _validation_cache()

    await resolve_and_validate_end_user_id(
        raw_end_user_id="user-xyz",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    auth_checks.get_user_object.assert_awaited_once()
    user_kwargs = auth_checks.get_user_object.await_args.kwargs
    assert user_kwargs["user_email"] is None


@pytest.mark.asyncio
async def test_resolve_end_user_drops_codex_opaque_identifier(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)  # all helpers return None
    cache = _validation_cache()

    codex_id = (
        "user_8a4a360c36621665b341e06fb76041d9b6def732bb183eea148d4abc9d97c1de"
        "_account__session_a2bce4a5-8887-44ef-b491-fbf0a55c6569"
    )
    result = await resolve_and_validate_end_user_id(
        raw_end_user_id=codex_id,
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result is None
    cache.async_set_cache.assert_awaited_once()
    kwargs = cache.async_set_cache.await_args.kwargs
    assert kwargs["value"] == "invalid"


@pytest.mark.asyncio
async def test_resolve_end_user_preserves_id_when_default_budget_configured(_validate_flag_on, monkeypatch):
    """Don't drop unregistered ids when litellm.max_end_user_budget_id is set.

    The default end-user budget is applied downstream when the id is present
    but not found in the db — dropping the id here would bypass those limits.
    """
    import litellm
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "default-budget")
    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="new-customer",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "new-customer"


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_verdict", [None, "invalid"])
async def test_resolve_end_user_preserves_id_when_only_the_key_default_budget_is_configured(
    _validate_flag_on, monkeypatch, cached_verdict
):
    """With no proxy-wide default, a key-level end_user_budget_id still keeps an unregistered id
    alive so the key's budget can be applied to that new customer downstream."""
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()
    cache.async_get_cache = AsyncMock(return_value=cached_verdict)

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="new-customer",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
        key_end_user_budget_id="svc-a-budget",
    )
    assert result == "new-customer"


@pytest.mark.asyncio
async def test_resolve_end_user_drops_unknown_email(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="stranger@example.com",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result is None


@pytest.mark.asyncio
async def test_resolve_end_user_uses_cached_valid_result(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch)
    cache = _validation_cache()
    cache.async_get_cache = AsyncMock(return_value="valid")

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="alice@example.com",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "alice@example.com"
    auth_checks.get_end_user_object.assert_not_awaited()
    auth_checks.get_user_object.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_end_user_uses_cached_invalid_result(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    _patch_validation_helpers(monkeypatch, end_user=MagicMock())
    cache = _validation_cache()
    cache.async_get_cache = AsyncMock(return_value="invalid")

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="bogus",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result is None
    # Despite a matching row configured, helpers aren't called — cache wins.
    auth_checks.get_end_user_object.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_end_user_swallows_db_errors_and_returns_none(_validate_flag_on, monkeypatch):
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    monkeypatch.setattr(
        auth_checks,
        "get_end_user_object",
        AsyncMock(side_effect=Exception("db down")),
    )
    monkeypatch.setattr(
        auth_checks,
        "get_user_object",
        AsyncMock(side_effect=Exception("db down")),
    )
    cache = _validation_cache()

    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="alice@example.com",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    # DB errors shouldn't raise through the auth path — treat as unknown.
    assert result is None


@pytest.mark.asyncio
async def test_resolve_end_user(_validate_flag_on, monkeypatch):
    """Verify that resolve_and_validate_end_user_id does NOT raise BudgetExceededError.

    Note: As of the refactor that moved _check_end_user_budget out of
    get_end_user_object, budget enforcement now happens in common_checks().

    The end-user validation path should return the user ID regardless of budget status.
    Budget enforcement for end users happens later in common_checks() via
    _check_end_user_budget(), which respects skip_budget_checks for zero-cost models.

    This test verifies that even when get_end_user_object returns a user with a budget,
    resolve_and_validate_end_user_id does not block the request - budget enforcement
    is deferred to common_checks() where skip_budget_checks logic can be applied.
    """
    from litellm.proxy.auth import auth_checks
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    # Mock get_end_user_object to return a user with budget info
    # (simulating a user who may have exceeded their budget)
    mock_end_user = MagicMock()
    mock_end_user.user_id = "customer-over-budget"
    monkeypatch.setattr(
        auth_checks,
        "get_end_user_object",
        AsyncMock(return_value=mock_end_user),
    )
    cache = _validation_cache()

    # resolve_and_validate_end_user_id should return the user ID without raising
    # BudgetExceededError - budget enforcement happens in common_checks()
    result = await resolve_and_validate_end_user_id(
        raw_end_user_id="customer-over-budget",
        prisma_client=MagicMock(),
        user_api_key_cache=cache,
    )
    assert result == "customer-over-budget"


@pytest.mark.asyncio
async def test_cache_team_object_writes_team_id_and_invalidates_team_alias():
    """
    Regression pin for LIT-3244 patch/1.86.0 follow-up.

    `_cache_team_object` is the canonical "refresh this team" primitive.
    Two cache keys are in play:
      - "team_id:<id>"    — used by `get_team_object(team_id=...)`,
                            i.e. API-key auth and JWT-with-team_id_jwt_field
      - "team_alias:<alias>" — used by `get_team_object_by_alias(team_alias=...)`,
                               i.e. JWT-with-team_alias_jwt_field

    Invariants this test pins:
      1. Writes the team_id-keyed entry with the refreshed object (team_id
         is the table PK — guaranteed unique, safe to write).
      2. DELETES (does NOT write) the team_alias-keyed entry. `team_alias`
         has no UNIQUE constraint in schema.prisma, so writing it from
         this generic refresh path would let a team admin who renames
         their team to collide with another team's alias silently
         overwrite the cached team for JWT-by-alias auth (veria-ai
         review on #28739). Deleting forces the next JWT-by-alias
         reader through `get_team_object_by_alias`, which enforces
         len(teams)==1 before populating the cache.
      3. When team_alias is None, NO alias-key operation happens (no
         delete of an empty-keyed entry, no spurious write).
      4. DELETES the team_id-keyed entry from the internal usage cache
         BEFORE the fresh write (LIT-4391). `_get_team_object_from_cache` no
         longer reads the internal usage cache (LIT-5944), but the delete
         protects mixed-version rolling deploys where older workers still do.
    """
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_team_object

    base_team_row = {
        "team_id": "team-1234",
        "team_alias": "H-Capacity",
        "models": ["openai/*", "bedrock-claude-sonnet-4"],
    }

    # ===== team_alias is set =====
    team_table = LiteLLM_TeamTableCachedObj(**base_team_row)
    cache = MagicMock()
    cache.async_set_cache = AsyncMock()
    cache.async_delete_cache = AsyncMock()
    cache.declare_delete = MagicMock(return_value=None)
    logging_obj = MagicMock()
    logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()

    await cache_team_object(
        team_id="team-1234",
        team_table=team_table,
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
    )

    # (1) team_id-keyed write fires with the refreshed object
    written_keys = [(c.kwargs.get("key") or c.args[0]) for c in cache.async_set_cache.await_args_list]
    assert written_keys == [AuthObject.team("team-1234")], (
        "Only the team_id-keyed write should fire; the alias key must be "
        "deleted, NOT written. "
        f"Got writes: {written_keys}"
    )
    written_value = cache.async_set_cache.await_args.kwargs.get("value") or cache.async_set_cache.await_args.args[1]
    assert written_value is team_table

    # (2) team_alias-keyed entry is deleted in BOTH the in-memory cache and the Redis dual cache, on the
    # async path: a Redis DEL must never run synchronously on the event loop.
    cache.async_delete_cache.assert_awaited_once_with(key="team_alias:H-Capacity")

    # (4) internal usage cache: team_id entry deleted BEFORE the fresh
    # write, alias entry deleted as before.
    internal_deleted_keys = [
        (c.kwargs.get("key") or c.args[0])
        for c in logging_obj.internal_usage_cache.dual_cache.async_delete_cache.await_args_list
    ]
    assert internal_deleted_keys == ["team_id:team-1234", "team_alias:H-Capacity"]

    # ===== team_alias is None: no alias-key operation =====
    aliasless = LiteLLM_TeamTableCachedObj(**{**base_team_row, "team_alias": None})
    cache2 = MagicMock()
    cache2.async_set_cache = AsyncMock()
    cache2.async_delete_cache = AsyncMock()
    logging_obj2 = MagicMock()
    logging_obj2.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()

    await cache_team_object(
        team_id="team-no-alias",
        team_table=aliasless,
        user_api_key_cache=cache2,
        proxy_logging_obj=logging_obj2,
    )

    cache2.async_delete_cache.assert_not_awaited()
    logging_obj2.internal_usage_cache.dual_cache.async_delete_cache.assert_awaited_once_with(
        key="team_id:team-no-alias"
    )
    written_keys_aliasless = [(c.kwargs.get("key") or c.args[0]) for c in cache2.async_set_cache.await_args_list]
    assert written_keys_aliasless == [AuthObject.team("team-no-alias")]


class _SharedFakeRedis(RedisCache):
    """Dict-backed stand-in for the single Redis that both
    ``user_api_key_cache`` (enable_redis_auth_cache) and
    ``proxy_logging_obj.internal_usage_cache.dual_cache`` share in the
    LIT-4391 deployment topology. Only the methods DualCache calls are
    implemented; ``super().__init__`` is skipped intentionally."""

    def __init__(self):
        self._store: dict = {}

    async def async_set_cache(self, key, value, **kwargs):
        self._store[key] = json.dumps(value)

    async def async_get_cache(self, key, **kwargs):
        raw = self._store.get(key)
        return json.loads(raw) if raw is not None else None

    async def async_delete_cache(self, key):
        self._store.pop(key, None)


@pytest.mark.asyncio
async def test_team_update_not_shadowed_by_internal_usage_cache_lit_4391():
    """
    Regression test for LIT-4391: keys with models=["all-team-models"] kept
    getting 403 team_model_access_denied for models added via /team/update.

    `_get_team_object_from_cache` used to consult the internal usage cache
    BEFORE `user_api_key_cache` (removed in LIT-5944; this test now also
    guards against reintroducing that read).
    When both share one Redis (enable_redis_auth_cache),
    any team read backfills the internal cache's in-memory tier with the team
    object. `_cache_team_object` (the /team/update refresh) only wrote
    `user_api_key_cache`, so that backfilled copy kept shadowing the update
    until its TTL expired — and the auth-time write-back then pushed the stale
    copy back into the shared Redis, making the staleness self-sustaining.

    Pins:
      1. After `_cache_team_object` writes an updated team, `get_team_object`
         returns the UPDATED model list even though the internal usage cache's
         in-memory tier was backfilled with the pre-update team.
      2. The shared Redis still holds the updated team afterwards — the
         internal-cache invalidation must happen BEFORE the fresh write, or it
         would wipe the value it just wrote.
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_team_object, get_team_object

    team_id = "team-lit-4391"
    shared_redis = _SharedFakeRedis()
    user_api_key_cache, auth_store = shared_cache()
    user_api_key_cache.attach_redis_cache(shared_redis)
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = DualCache(
        redis_cache=shared_redis,
        default_in_memory_ttl=300,
    )
    prisma_client = MagicMock()

    await cache_team_object(
        team_id=team_id,
        team_table=LiteLLM_TeamTableCachedObj(team_id=team_id, models=["model-a"]),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    primed = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    assert primed is not None and primed.models == ["model-a"]

    await cache_team_object(
        team_id=team_id,
        team_table=LiteLLM_TeamTableCachedObj(team_id=team_id, models=["model-a", "model-b"]),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    refreshed = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    assert refreshed is not None and refreshed.models == ["model-a", "model-b"], (
        "get_team_object served a stale team allowlist after _cache_team_object "
        f"refreshed it. Got models={refreshed.models if refreshed else None}"
    )

    redis_copy = auth_store.redis.get(f"team_id:{team_id}")
    assert isinstance(redis_copy, dict) and redis_copy["models"] == ["model-a", "model-b"], (
        "The shared Redis lost the refreshed team object — the internal-cache "
        "invalidation must run BEFORE the fresh write, not after. "
        f"Got: {redis_copy}"
    )
    assert f"team_id:{team_id}" not in shared_redis._store, "redis-py never touches the auth cache keyspace"


class _CountingFakeRedis(_SharedFakeRedis):
    """Counts per-key Redis round-trips so tests can pin the number of
    network operations a code path issues."""

    def __init__(self):
        super().__init__()
        self.get_calls: int = 0

    async def async_get_cache(self, key, **kwargs):
        self.get_calls += 1
        return await super().async_get_cache(key, **kwargs)


@pytest.mark.asyncio
async def test_warm_team_object_reads_issue_no_redis_ops_lit_5944():
    """
    Regression test for LIT-5944: project/team-scoped virtual-key requests
    paid ~4 awaited Redis GETs per request just to re-read the team object.

    `_get_team_object_from_cache` used to consult
    `proxy_logging_obj.internal_usage_cache.dual_cache` (in-memory TTL 1s,
    Redis-backed) BEFORE `user_api_key_cache`. Nothing writes team objects
    into that internal cache — `_cache_team_object` only DELETES the key
    there — so when `user_api_key_cache` has no Redis tier the shared Redis
    key stays absent forever and every team lookup in the auth hot path
    (4 call sites per chat-completion request) became a guaranteed-miss
    Redis round-trip, saturating the event loop at high TPS.

    Pins: once `_cache_team_object` has cached a team, repeated
    `get_team_object` reads are served from `user_api_key_cache`'s in-memory
    tier and issue ZERO Redis operations.
    """
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_team_object, get_team_object

    team_id = "team-lit-5944"
    counting_redis = _CountingFakeRedis()
    user_api_key_cache = UserApiKeyCache()
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = DualCache(
        redis_cache=counting_redis,
        default_in_memory_ttl=1,
    )
    prisma_client = MagicMock()

    await cache_team_object(
        team_id=team_id,
        team_table=LiteLLM_TeamTableCachedObj(team_id=team_id, models=["model-a"]),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )

    for _ in range(4):
        team_obj = await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        assert team_obj is not None and team_obj.models == ["model-a"]

    assert counting_redis.get_calls == 0, (
        "Warm team-object reads must be served from user_api_key_cache's "
        "in-memory tier without any Redis round-trips. "
        f"Got {counting_redis.get_calls} Redis GETs for 4 get_team_object calls."
    )


@pytest.mark.asyncio
async def test_cache_team_object_tolerates_cache_invalidation_failures():
    """
    Greptile review on the LIT-4391 fix: `_cache_team_object` runs after a
    successful DB fetch (inside `get_team_object`) and after every team
    mutation's DB write. A cache-backend error during the best-effort
    invalidations must NOT fail those operations — otherwise a Redis blip
    turns a healthy team lookup into a 404 and a committed /team/update into
    a 500. The authoritative team_id-keyed write must still happen.
    """
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import cache_team_object

    cache = MagicMock()
    cache.async_set_cache = AsyncMock()
    cache.delete_cache = MagicMock(side_effect=Exception("redis down"))
    logging_obj = MagicMock()
    logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock(side_effect=Exception("redis down"))

    await cache_team_object(
        team_id="team-cache-outage",
        team_table=LiteLLM_TeamTableCachedObj(
            team_id="team-cache-outage",
            team_alias="cache-outage-alias",
            models=["model-a"],
        ),
        user_api_key_cache=cache,
        proxy_logging_obj=logging_obj,
    )

    written_keys = [(c.kwargs.get("key") or c.args[0]) for c in cache.async_set_cache.await_args_list]
    assert written_keys == [AuthObject.team("team-cache-outage")]


MODEL_DISCOVERY_ROUTES = [
    "/v1/models",
    "/models",
    "/model/info",
    "/v1/model/info",
    "/v2/model/info",
    "/model_group/info",
]


@pytest.mark.parametrize("route", MODEL_DISCOVERY_ROUTES)
@pytest.mark.asyncio
async def test_model_discovery_route_bypasses_team_budget(route):
    """Regression for #27923: an exhausted team budget must not block model-discovery routes,
    otherwise OpenAI-compatible clients calling GET /v1/models at startup break."""
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    result = await common_checks(
        request_body={},
        team_object=team_object,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=None,
        proxy_logging_obj=AsyncMock(),
        valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
        request=MagicMock(),
    )

    assert result is True


@pytest.mark.asyncio
async def test_model_discovery_route_bypasses_user_budget():
    """Regression for #27923: an exhausted user budget must not block model discovery."""
    from litellm.proxy.auth.auth_checks import common_checks

    user_object = LiteLLM_UserTable(user_id="test-user", spend=100.0, max_budget=50.0)

    result = await common_checks(
        request_body={},
        team_object=None,
        user_object=user_object,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route="/v1/models",
        llm_router=None,
        proxy_logging_obj=AsyncMock(),
        valid_token=UserAPIKeyAuth(token="test-token", user_id="test-user"),
        request=MagicMock(),
    )

    assert result is True


@pytest.mark.parametrize(
    "method, route, expect_blocked",
    [
        ("GET", "/v1/videos/video_abc", False),
        ("GET", "/videos/video_abc/content", False),
        ("POST", "/v1/videos", True),
        ("POST", "/v1/videos/video_abc/remix", True),
        ("GET", "/v1/videos", True),
    ],
)
@pytest.mark.asyncio
async def test_exhausted_team_budget_spares_only_video_retrieval(method: str, route: str, expect_blocked: bool) -> None:
    from litellm.proxy.auth.auth_checks import common_checks

    request: Final = MagicMock()
    request.method = method

    async def run() -> bool:
        return await common_checks(
            request_body={},
            team_object=LiteLLM_TeamTable(team_id="test-team", spend=0.4, max_budget=0.3),
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
            request=request,
        )

    if expect_blocked:
        with pytest.raises(litellm.BudgetExceededError):
            await run()
    else:
        assert await run() is True


@pytest.mark.parametrize("route", ["/health/services", "/auto_router/test_routing"])
@pytest.mark.asyncio
async def test_side_effectful_info_route_still_enforces_budget(route: str) -> None:
    """#27923 keeps the bypass narrow: /health/services can fire Slack/email/webhook test
    messages, so an exhausted budget must still block it. Widening the exemption back to
    is_info_route() would regress this."""
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    with pytest.raises(litellm.BudgetExceededError):
        await common_checks(
            request_body={},
            team_object=team_object,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
            request=MagicMock(),
        )


@pytest.mark.asyncio
async def test_inference_route_still_enforces_team_budget():
    """Control for #27923: inference routes stay fully budget-enforced."""
    from litellm.proxy.auth.auth_checks import common_checks

    team_object = LiteLLM_TeamTable(team_id="test-team", spend=150.0, max_budget=100.0)

    with pytest.raises(litellm.BudgetExceededError):
        await common_checks(
            request_body={},
            team_object=team_object,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/chat/completions",
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=UserAPIKeyAuth(token="test-token", team_id="test-team"),
            request=MagicMock(),
        )


@pytest.mark.asyncio
async def test_virtual_key_max_budget_error_names_the_key():
    """BudgetExceededError for a virtual key must name the key (alias + masked key)
    so operators don't have to reverse-map a spend figure back to a key."""
    valid_token = UserAPIKeyAuth(
        token="hashed-token",
        key_alias="payments-prod",
        key_name="sk-...um_g",
        max_budget=10.0,
        spend=0.0,
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with patch(
        "litellm.proxy.proxy_server.get_current_spend",
        new=AsyncMock(return_value=25.0),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await virtual_key_max_budget_check(
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )

    message = str(exc_info.value)
    assert "payments-prod" in message
    assert "sk-...um_g" in message


@pytest.mark.asyncio
async def test_virtual_key_max_budget_not_exceeded_does_not_raise():
    """Spend below the configured budget must not raise."""
    valid_token = UserAPIKeyAuth(
        token="hashed-token",
        key_alias="payments-prod",
        max_budget=10.0,
        spend=0.0,
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with patch(
        "litellm.proxy.proxy_server.get_current_spend",
        new=AsyncMock(return_value=1.0),
    ):
        await virtual_key_max_budget_check(
            valid_token=valid_token,
            proxy_logging_obj=proxy_logging_obj,
        )


class TestManagementObjectTTLHonored:
    """
    Regression for LIT-3338. ``_cache_management_object`` is the central writer on
    the reported ``get_key_object -> _cache_key_object -> _cache_management_object``
    path. It must cache for the configured ``user_api_key_cache_ttl`` (propagated to
    ``default_in_memory_ttl``) rather than the hardcoded 60s management default.
    """

    @pytest.mark.asyncio
    async def test_uses_configured_user_api_key_cache_ttl(self):
        cache, auth_store = shared_cache(default_in_memory_ttl=300)

        await _cache_management_object(
            key=AuthObject.team("lit-3338"),
            value=UserAPIKeyAuth(token="hash-lit-3338"),
            user_api_key_cache=cache,
            proxy_logging_obj=None,
            model_type=UserAPIKeyAuth,
        )

        assert auth_store.memory[AuthObject.team("lit-3338").key][1] == 300

    @pytest.mark.asyncio
    async def test_falls_back_to_management_default_when_unconfigured(self):
        cache, auth_store = shared_cache()
        assert cache.default_in_memory_ttl is None

        await _cache_management_object(
            key=AuthObject.team("lit-3338-default"),
            value=UserAPIKeyAuth(token="hash-default"),
            user_api_key_cache=cache,
            proxy_logging_obj=None,
            model_type=UserAPIKeyAuth,
        )

        assert (
            auth_store.memory[AuthObject.team("lit-3338-default").key][1]
            == DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL
        )


class _BudgetSpendConcurrencyProbe:
    """Stand-in for get_current_spend that pins how many scope checks are in flight.

    Each call registers itself, records the peak simultaneous count, and blocks on
    ``release`` until the test lets it proceed. ``all_arrived`` only fires once
    ``expected`` distinct scope reads are suspended here at the same time, which can
    happen only if common_checks gathers the per-scope reads instead of awaiting
    them one after another.
    """

    def __init__(self, expected: int):
        self.expected = expected
        self.in_flight = 0
        self.max_in_flight = 0
        self.all_arrived = asyncio.Event()
        self.release = asyncio.Event()

    async def __call__(self, *args, **kwargs) -> float:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        if self.in_flight >= self.expected:
            self.all_arrived.set()
        try:
            await self.release.wait()
        finally:
            self.in_flight -= 1
        return 0.0


@pytest.mark.asyncio
async def test_common_checks_budget_reads_run_concurrently():
    """Independent per-scope budget reads in common_checks must run concurrently.

    team max, team window, key window, and end-user each read a distinct spend
    counter with no cross-scope dependency. With the gather they are all suspended
    in get_current_spend simultaneously; reverting to sequential awaits leaves only
    one in flight at a time, so ``all_arrived`` never fires and this test times out.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    team = LiteLLM_TeamTable(
        team_id="t1",
        spend=0.0,
        max_budget=100.0,
        budget_limits=[{"budget_duration": "1d", "max_budget": 100.0}],
    )
    token = UserAPIKeyAuth(
        token="k1",
        budget_limits=[{"budget_duration": "1d", "max_budget": 100.0}],
    )
    end_user = LiteLLM_EndUserTable(
        user_id="eu1",
        blocked=False,
        spend=0.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )

    probe = _BudgetSpendConcurrencyProbe(expected=4)

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", probe),
    ):
        task = asyncio.create_task(
            common_checks(
                request_body={"messages": [{"role": "user", "content": "hi"}]},
                team_object=team,
                user_object=None,
                end_user_object=end_user,
                global_proxy_spend=None,
                general_settings={},
                route="/chat/completions",
                llm_router=None,
                proxy_logging_obj=MagicMock(),
                valid_token=token,
                request=MagicMock(spec=Request),
            )
        )
        try:
            await asyncio.wait_for(probe.all_arrived.wait(), timeout=3.0)
            assert probe.max_in_flight == 4
        finally:
            probe.release.set()
        assert await task is True


@pytest.mark.asyncio
async def test_common_checks_budget_gather_raises_highest_priority_scope():
    """A gathered scope that is over budget must still raise BudgetExceededError.

    When more than one scope is over budget the error from the highest-priority
    scope (team, matching the previous sequential order) propagates; when only a
    lower-priority scope (end-user) is over budget its error still surfaces. This
    fails if any scope is dropped from the gather or if errors are swallowed.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team:t1":
            return _spend_by_counter.team
        if counter_key == "spend:end_user:eu1":
            return _spend_by_counter.end_user
        return 0.0

    team = LiteLLM_TeamTable(team_id="t1", spend=0.0, max_budget=100.0)
    end_user = LiteLLM_EndUserTable(
        user_id="eu1",
        blocked=False,
        spend=0.0,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )

    async def _run():
        return await common_checks(
            request_body={"messages": [{"role": "user", "content": "hi"}]},
            team_object=team,
            user_object=None,
            end_user_object=end_user,
            global_proxy_spend=None,
            general_settings={},
            route="/chat/completions",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=None,
            request=MagicMock(spec=Request),
        )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
    ):
        # Both team and end-user over budget: team wins on priority.
        _spend_by_counter.team = 999.0
        _spend_by_counter.end_user = 999.0
        with pytest.raises(litellm.BudgetExceededError) as both_over:
            await _run()
        assert "Team=t1" in str(both_over.value)

        # Only the lower-priority end-user scope over budget: its error still raises.
        _spend_by_counter.team = 0.0
        _spend_by_counter.end_user = 999.0
        with pytest.raises(litellm.BudgetExceededError) as end_user_over:
            await _run()
        assert "End User=eu1" in str(end_user_over.value)


@pytest.mark.asyncio
async def test_common_checks_personal_user_budget_blocks_in_gather():
    """The personal-key user budget scope is enforced inside the gather.

    For a personal key (no team) whose user is over budget, the gathered user
    check must raise BudgetExceededError. This guards the relocated personal
    user-budget read and fails if that scope is dropped from the gather.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    user = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=100.0)
    token = UserAPIKeyAuth(token="k1", user_id="u1")

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 999.0 if counter_key == "spend:user:u1" else 0.0

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
    ):
        with pytest.raises(litellm.BudgetExceededError) as over:
            await common_checks(
                request_body={"messages": [{"role": "user", "content": "hi"}]},
                team_object=None,
                user_object=user,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={},
                route="/chat/completions",
                llm_router=None,
                proxy_logging_obj=proxy_logging_obj,
                valid_token=token,
                request=MagicMock(spec=Request),
            )
        await asyncio.sleep(0)
    assert "User=u1" in str(over.value)


async def _common_checks_for_over_budget_personal_key(*, model: str) -> bool:
    from litellm import Router
    from litellm.proxy.auth.auth_checks import common_checks, is_model_cost_zero

    llm_router: Final = Router(
        model_list=[
            {
                "model_name": "free-model",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
                "model_info": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
            },
            {
                "model_name": "paid-model",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"},
            },
        ]
    )
    user: Final = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=1.0)
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 5.0 if counter_key == "spend:user:u1" else 0.0

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
    ):
        result: Final = await common_checks(
            request_body={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            team_object=None,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/chat/completions",
            llm_router=llm_router,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=token,
            request=MagicMock(spec=Request),
            skip_budget_checks=is_model_cost_zero(model=model, llm_router=llm_router),
        )
        await asyncio.sleep(0)
    return result


@pytest.mark.asyncio
async def test_common_checks_over_budget_user_can_still_call_zero_cost_model():
    """LIT-7464: an exhausted personal budget must not block a model priced at 0/0,
    while the same user is still rejected on a priced model."""
    assert await _common_checks_for_over_budget_personal_key(model="free-model") is True

    with pytest.raises(litellm.BudgetExceededError) as over:
        await _common_checks_for_over_budget_personal_key(model="paid-model")
    assert "ExceededBudget: User=u1" in str(over.value)


async def _run_internal_user_budget_alert(
    *,
    spend: float,
) -> tuple[AsyncMock, litellm.BudgetExceededError | None]:
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    user: Final = LiteLLM_UserTable(
        user_id="user-1",
        user_email="person@example.com",
        spend=0.0,
        max_budget=100.0,
    )
    token: Final = UserAPIKeyAuth(token="hashed-key-1", user_id="user-1")
    slack_alerting: Final = SlackAlerting(alerting=["webhook"])
    send_alert: Final = AsyncMock()
    alert_finished: Final = asyncio.Event()

    async def _get_spend(
        counter_key: str,
        fallback_spend: float,
        max_budget: float | None = None,
        **kwargs: object,
    ) -> float:
        assert counter_key == "spend:user:user-1"
        assert fallback_spend == 0.0
        assert max_budget == 100.0
        return spend

    async def _budget_alerts(
        *,
        type: Literal["user_budget"],
        user_info: CallInfo,
    ) -> None:
        assert type == "user_budget"
        try:
            await slack_alerting.budget_alerts(type=type, user_info=user_info)
        finally:
            alert_finished.set()

    proxy_logging_obj: Final = MagicMock(budget_alerts=_budget_alerts)

    async def _check() -> bool:
        return await common_checks(
            request_body={"messages": [{"role": "user", "content": "hi"}]},
            team_object=None,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/chat/completions",
            llm_router=None,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=token,
            request=MagicMock(spec=Request),
        )

    async def _check_for_error() -> litellm.BudgetExceededError | None:
        if spend < 100.0:
            assert await _check() is True
            return None

        with pytest.raises(litellm.BudgetExceededError) as raised:
            await _check()
        return raised.value

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),  # test-quality-ok: common_checks has no database seam
        patch(  # test-quality-ok: common_checks imports get_current_spend locally
            "litellm.proxy.proxy_server.get_current_spend", _get_spend
        ),
        patch.object(slack_alerting, "send_alert", send_alert),
    ):
        error: Final = await _check_for_error()
        await asyncio.wait_for(alert_finished.wait(), timeout=1.0)

    return send_alert, error


@pytest.mark.asyncio
async def test_common_checks_internal_user_budget_below_threshold_does_not_emit_alert():
    send_alert, error = await _run_internal_user_budget_alert(spend=84.0)

    assert error is None
    send_alert.assert_not_awaited()


@pytest.mark.asyncio
async def test_common_checks_internal_user_budget_emits_user_threshold_event():
    send_alert, error = await _run_internal_user_budget_alert(spend=85.0)

    assert error is None
    send_alert.assert_awaited_once()
    event: Final = send_alert.await_args.kwargs["user_info"]
    assert isinstance(event, WebhookEvent)
    assert event.event == "threshold_crossed"
    assert event.event_group == Litellm_EntityType.USER
    assert event.user_id == "user-1"
    assert event.user_email == "person@example.com"
    assert event.spend == 85.0
    assert event.max_budget == 100.0
    assert event.token is None
    assert event.key_alias is None
    assert event.team_id is None
    assert event.organization_id is None


@pytest.mark.asyncio
async def test_common_checks_internal_user_budget_emits_crossed_event_and_rejects():
    send_alert, error = await _run_internal_user_budget_alert(spend=100.0)

    assert error is not None
    assert error.current_cost == 100.0
    assert error.max_budget == 100.0
    send_alert.assert_awaited_once()
    event: Final = send_alert.await_args.kwargs["user_info"]
    assert isinstance(event, WebhookEvent)
    assert event.event == "budget_crossed"
    assert event.event_group == Litellm_EntityType.USER
    assert event.user_id == "user-1"
    assert event.user_email == "person@example.com"


@pytest.mark.asyncio
async def test_common_checks_personal_user_budget_skipped_for_team_key():
    """A user's personal max_budget does not apply to a team-scoped key.

    Team keys are governed by the team (and team-member) budgets only; the key
    owner's personal budget is deliberately out of scope. This asserts the read
    path lets a team key through even when the user is far over their personal
    budget, and fails if personal enforcement is reintroduced for team keys.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    user = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=100.0)
    team = LiteLLM_TeamTable(team_id="t1", spend=0.0, max_budget=1000.0)
    token = UserAPIKeyAuth(token="k1", user_id="u1", team_id="t1")

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 999.0 if counter_key == "spend:user:u1" else 0.0

    async def _no_membership(*args, **kwargs):
        return None

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
        patch("litellm.proxy.auth.auth_checks.get_team_membership", _no_membership),
    ):
        result = await common_checks(
            request_body={"messages": [{"role": "user", "content": "hi"}]},
            team_object=team,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/chat/completions",
            llm_router=None,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=token,
            request=MagicMock(spec=Request),
        )
    assert result is True
    proxy_logging_obj.budget_alerts.assert_not_awaited()


@pytest.mark.asyncio
async def test_common_checks_personal_user_budget_enforced_on_team_key_when_flag_enabled():
    """general_settings.apply_user_budget_to_team_keys opts a deployment into
    charging the key owner's personal budget on team-scoped keys too.

    Same fixture as the default-off test above, so a regression that ignores the
    flag lets this call through instead of raising.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    user = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=100.0)
    team = LiteLLM_TeamTable(team_id="t1", spend=0.0, max_budget=1000.0)
    token = UserAPIKeyAuth(token="k1", user_id="u1", team_id="t1")

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 999.0 if counter_key == "spend:user:u1" else 0.0

    async def _no_membership(*args, **kwargs):
        return None

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
        patch("litellm.proxy.auth.auth_checks.get_team_membership", _no_membership),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await common_checks(
                request_body={"messages": [{"role": "user", "content": "hi"}]},
                team_object=team,
                user_object=user,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={"apply_user_budget_to_team_keys": True},
                route="/chat/completions",
                llm_router=None,
                proxy_logging_obj=proxy_logging_obj,
                valid_token=token,
                request=MagicMock(spec=Request),
            )
        await asyncio.sleep(0)
    assert "ExceededBudget: User=u1" in str(exc_info.value)


@pytest.mark.asyncio
async def test_common_checks_personal_user_budget_still_enforced_on_personal_key_with_flag_enabled():
    """The flag only widens enforcement to team keys; personal keys keep blocking."""
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    user = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=100.0)
    token = UserAPIKeyAuth(token="k1", user_id="u1")

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 999.0 if counter_key == "spend:user:u1" else 0.0

    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with (
        patch("litellm.proxy.proxy_server.prisma_client", None),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
    ):
        with pytest.raises(litellm.BudgetExceededError):
            await common_checks(
                request_body={"messages": [{"role": "user", "content": "hi"}]},
                team_object=None,
                user_object=user,
                end_user_object=None,
                global_proxy_spend=None,
                general_settings={"apply_user_budget_to_team_keys": True},
                route="/chat/completions",
                llm_router=None,
                proxy_logging_obj=proxy_logging_obj,
                valid_token=token,
                request=MagicMock(spec=Request),
            )
        await asyncio.sleep(0)


@pytest.mark.parametrize(
    "scope, route, expect_blocked",
    [
        ("user", "/chat/completions", True),
        ("user", "/key/list", False),
        ("team", "/chat/completions", True),
        ("team", "/key/list", False),
        ("org", "/chat/completions", True),
        ("org", "/key/list", False),
    ],
)
@pytest.mark.asyncio
async def test_budget_checks_only_run_on_llm_api_routes(scope, route, expect_blocked):
    """Budgets cap spend, so they must only gate routes that can spend.

    Enforcing them on management routes locked an over-budget caller out of the
    Admin UI, which authenticates with a normal virtual key, leaving no way to
    reach the page that raises the limit.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    over_budget_counter = {"user": "spend:user:u1", "team": "spend:team:t1", "org": "spend:org:o1"}[scope]

    async def _spend_by_counter(counter_key, fallback_spend, max_budget=None, **kwargs):
        return 999.0 if counter_key == over_budget_counter else 0.0

    async def _no_membership(*a, **kw):
        return None

    org_table = MagicMock()
    org_table.spend = 999.0
    org_table.litellm_budget_table = MagicMock()
    org_table.litellm_budget_table.max_budget = 10.0

    async def _get_org(*a, **kw):
        return org_table

    user = LiteLLM_UserTable(user_id="u1", spend=0.0, max_budget=10.0 if scope == "user" else None)
    team = LiteLLM_TeamTable(team_id="t1", max_budget=10.0) if scope == "team" else None
    token = UserAPIKeyAuth(
        token="k1",
        user_id="u1",
        team_id="t1" if scope == "team" else None,
        org_id="o1" if scope == "org" else None,
    )
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    async def _run():
        return await common_checks(
            request_body={"messages": [{"role": "user", "content": "hi"}]},
            team_object=team,
            user_object=user,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=token,
            request=MagicMock(spec=Request),
        )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", MagicMock()),
        patch("litellm.proxy.proxy_server.get_current_spend", _spend_by_counter),
        patch("litellm.proxy.auth.auth_checks.get_team_membership", _no_membership),
        patch("litellm.proxy.auth.auth_checks.get_org_object", _get_org),
    ):
        if expect_blocked:
            with pytest.raises(litellm.BudgetExceededError):
                await _run()
        else:
            assert await _run() is True


@pytest.mark.asyncio
async def test_organization_budget_check_carries_org_state_on_the_token():
    """The org row auth already fetched is pinned on the token so the response path
    (Prometheus org budget gauges) reads it from request metadata instead of calling
    get_org_object again."""
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth.auth_checks import organization_max_budget_check
    from litellm.types.proxy.carried_budget_state import OrgBudgetSnapshot

    org_table = LiteLLM_OrganizationTable(
        organization_id="o1",
        organization_alias="platform-org",
        budget_id="b1",
        created_by="admin",
        updated_by="admin",
        spend=12.5,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=100.0),
    )
    token = UserAPIKeyAuth(token="k1", org_id="o1")
    user_api_key_cache = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.org_with_budget("o1"), value=org_table, model_type=LiteLLM_OrganizationTable
    )

    await organization_max_budget_check(
        valid_token=token,
        team_object=None,
        prisma_client=MagicMock(),
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=MagicMock(),
    )

    assert token.organization_alias == "platform-org"
    assert token.org_budget_snapshot == OrgBudgetSnapshot(spend=12.5, max_budget=100.0)


@pytest.mark.parametrize("warmed_by_auth_prefetch", [False, True])
@pytest.mark.asyncio
async def test_get_org_object_for_request_serves_last_known_org_through_db_outage(warmed_by_auth_prefetch):
    """A JWT whose team sits in an org resolves the org on every request, and the org row
    is cached for only DEFAULT_IN_MEMORY_TTL seconds while the team and user rows ride the
    60s management-object TTL. Without a last-known copy, a DB outage a few seconds old
    turned that traffic into 503s while the same request through a virtual key kept
    succeeding on its cached team. The copy must exist whoever filled the short-lived entry:
    this lookup's own DB read, or the virtual-key auth prefetch warming it for the same org."""
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth.auth_checks import get_org_object_for_request

    org_columns = {
        "organization_id": "org-1",
        "organization_alias": "platform-org",
        "budget_id": "b1",
        "created_by": "admin",
        "updated_by": "admin",
        "litellm_budget_table": {"budget_id": "b1", "max_budget": 50.0, "tpm_limit": 700, "rpm_limit": 7},
    }
    org_row = LiteLLM_OrganizationTable.model_validate(org_columns).model_dump_json()
    db_outage = ConnectionRefusedError("db unavailable")
    org_store = _SplitStore(AsyncMock(side_effect=[db_outage] if warmed_by_auth_prefetch else [org_row, db_outage]))
    prisma_client = MagicMock()
    user_api_key_cache = UserApiKeyCache()
    if warmed_by_auth_prefetch:
        await user_api_key_cache.async_set_cache(
            key=AuthObject.org_with_budget("org-1"),
            value=LiteLLM_OrganizationTable.model_validate(org_columns),
            model_type=LiteLLM_OrganizationTable,
        )

    async def _lookup():
        return await get_org_object_for_request(
            org_id="org-1",
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=None,
            proxy_logging_obj=None,
        )

    with (
        patch(
            "litellm.proxy.proxy_server.general_settings", {}
        ),  # test-quality-ok: the outage fallback reads this module global; no dependency injection seam exists
        patch.object(rust_database, "repository", lambda kind: org_store),
    ):
        warm = await _lookup()
        assert warm is not None and warm.organization_alias == "platform-org"
        await user_api_key_cache.async_delete_cache(AuthObject.org_with_budget("org-1").key)

        during_outage = await _lookup()

    assert org_store.reader.await_count == (1 if warmed_by_auth_prefetch else 2)
    assert during_outage is not None
    assert during_outage.organization_alias == "platform-org"
    assert during_outage.litellm_budget_table is not None
    assert during_outage.litellm_budget_table.rpm_limit == 7
    assert during_outage.litellm_budget_table.max_budget == 50.0


@pytest.mark.asyncio
async def test_get_org_object_for_request_writes_the_last_known_org_only_when_absent():
    """The last-known copy is written when this worker holds none, never per request:
    with Redis attached, a write on every cached org hit would cost one SET per JWT request."""
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth.auth_checks import get_org_object_for_request

    class _WriteRecordingCache(UserApiKeyCache):
        def __init__(self):
            super().__init__()
            self.written_keys = []

        async def async_set_cache(self, key, value, local_only=False, **kwargs):
            self.written_keys.append(key)
            return await super().async_set_cache(key=key, value=value, local_only=local_only, **kwargs)

    user_api_key_cache = _WriteRecordingCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.org_with_budget("org-1"),
        value=LiteLLM_OrganizationTable(
            organization_id="org-1",
            organization_alias="platform-org",
            budget_id="b1",
            created_by="admin",
            updated_by="admin",
        ),
        model_type=LiteLLM_OrganizationTable,
    )

    for _ in range(3):
        org = await get_org_object_for_request(
            org_id="org-1",
            prisma_client=MagicMock(),
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=None,
            proxy_logging_obj=None,
        )
        assert org is not None and org.organization_alias == "platform-org"

    assert user_api_key_cache.written_keys.count(AuthObject.org_with_budget_last_known("org-1")) == 1


@pytest.mark.parametrize(
    "max_budget, spend, expect_blocked",
    [
        (0.0, 0.0, True),  # explicit zero budget blocks even a fresh org with no spend
        (0.0, 7.4e-06, True),  # any spend at all against a zero budget blocks
        (None, 999.0, False),  # unlimited (None) never blocks, regardless of spend
        (5.0, 4.99, False),  # a positive budget under its cap still passes
    ],
)
@pytest.mark.asyncio
async def test_organization_zero_max_budget_is_enforced(max_budget, spend, expect_blocked):
    """An explicit organization max_budget of 0 must mean zero allowance, matching
    key/team/user semantics, not unlimited.

    Regression for LIT-7797: `_organization_max_budget_check` returned early
    whenever `org_max_budget <= 0`, so an org configured with max_budget=0 could
    spend without limit.
    """
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth.auth_checks import organization_max_budget_check

    org_table = LiteLLM_OrganizationTable(
        organization_id="o1",
        organization_alias="zero-budget-org",
        budget_id="b1",
        created_by="admin",
        updated_by="admin",
        spend=spend,
        litellm_budget_table=LiteLLM_BudgetTable(max_budget=max_budget) if max_budget is not None else None,
    )
    token = UserAPIKeyAuth(token="k1", org_id="o1")
    user_api_key_cache = UserApiKeyCache()
    await user_api_key_cache.async_set_cache(
        key=AuthObject.org_with_budget("o1"), value=org_table, model_type=LiteLLM_OrganizationTable
    )

    async def _spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        return spend

    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with patch(  # test-quality-ok: _organization_max_budget_check imports get_current_spend locally
        "litellm.proxy.proxy_server.get_current_spend", _spend
    ):
        if expect_blocked:
            with pytest.raises(litellm.BudgetExceededError) as exc_info:
                await organization_max_budget_check(
                    valid_token=token,
                    team_object=None,
                    prisma_client=MagicMock(),
                    user_api_key_cache=user_api_key_cache,
                    proxy_logging_obj=proxy_logging_obj,
                )
            assert exc_info.value.max_budget == max_budget
        else:
            await organization_max_budget_check(
                valid_token=token,
                team_object=None,
                prisma_client=MagicMock(),
                user_api_key_cache=user_api_key_cache,
                proxy_logging_obj=proxy_logging_obj,
            )


@pytest.mark.parametrize("route", ["/health", "/health/services", "/health/test_connection"])
@pytest.mark.asyncio
async def test_spend_capable_non_llm_routes_still_enforce_budget(route):
    """These routes are not LLM API routes but still reach a provider or an
    external service: /health and /health/test_connection run litellm.ahealth_check
    against real deployments, and /health/services fires Slack/email/webhook sends.
    Exempting them with the other management routes would let an exhausted budget
    keep spending.
    """
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    team = LiteLLM_TeamTable(team_id="t1", spend=150.0, max_budget=100.0)

    with pytest.raises(litellm.BudgetExceededError):
        await common_checks(
            request_body={},
            team_object=team,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route=route,
            llm_router=None,
            proxy_logging_obj=AsyncMock(),
            valid_token=UserAPIKeyAuth(token="k1", team_id="t1"),
            request=MagicMock(spec=Request),
        )


@pytest.mark.asyncio
async def test_get_default_end_user_budget_db_fetch_returns_validated_budget(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    from litellm.proxy.auth.auth_checks import get_default_end_user_budget

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "budget-default-1")

    budget_row = MagicMock()
    budget_row.dict = lambda: {"budget_id": "budget-default-1", "max_budget": 12.5, "tpm_limit": 100}

    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=budget_row)

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_default_end_user_budget(
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_BudgetTable)
    assert result.max_budget == 12.5
    assert result.tpm_limit == 100
    mock_cache.async_set_cache.assert_awaited_once()
    assert mock_cache.async_set_cache.call_args.kwargs["value"] is result


@pytest.mark.asyncio
async def test_get_team_member_default_budget_caches_json_safe_payload(rust_auth_stores: RustAuthStores):
    """The Redis layer json.dumps() the cached value, so datetime columns on the budget row
    must be dumped to ISO strings before the write, and the read side must give back a model.
    """
    from litellm.proxy.auth.auth_checks import get_team_member_default_budget

    budget_row = MagicMock()
    budget_row.dict = lambda: {
        "budget_id": "tm-budget-1",
        "max_budget": 25.0,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 2, tzinfo=timezone.utc),
    }

    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=budget_row)

    cache, auth_store = shared_cache()

    budget = await get_team_member_default_budget(
        budget_id="tm-budget-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
    )

    assert isinstance(budget, LiteLLM_BudgetTable)
    assert budget.max_budget == 25.0
    assert [command[:2] for command in auth_store.commands if command[0] == "SET"] == [
        ("SET", "team_member_default_budget:tm-budget-1")
    ]
    written_payload = json.dumps(auth_store.redis["team_member_default_budget:tm-budget-1"])
    assert json.loads(written_payload)["max_budget"] == 25.0

    cached = await get_team_member_default_budget(
        budget_id="tm-budget-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
    )

    assert isinstance(cached, LiteLLM_BudgetTable)
    assert cached.max_budget == 25.0
    mock_prisma_client.db.litellm_budgettable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_team_member_default_budget_reraises_lookup_error_when_requested(
    rust_auth_stores: RustAuthStores,
) -> None:
    from litellm.proxy.auth.auth_checks import get_team_member_default_budget

    lookup_error: Final = RuntimeError("budget database unavailable")
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    prisma_client: Final = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(side_effect=lookup_error)

    with pytest.raises(RuntimeError) as exc_info:
        await get_team_member_default_budget(
            budget_id="default-budget",
            prisma_client=prisma_client,
            user_api_key_cache=cache,
            raise_on_lookup_error=True,
        )

    assert exc_info.value is lookup_error


@pytest.mark.asyncio
async def test_get_team_member_default_budget_returns_none_on_lookup_error_by_default(
    rust_auth_stores: RustAuthStores,
) -> None:
    from litellm.proxy.auth.auth_checks import get_team_member_default_budget

    prisma_client: Final = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(
        side_effect=RuntimeError("budget database unavailable")
    )
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)

    budget: Final = await get_team_member_default_budget(
        budget_id="default-budget",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
    )

    assert budget is None


@pytest.mark.asyncio
async def test_get_end_user_object_db_fetch_returns_validated_end_user(rust_auth_stores: RustAuthStores):
    from litellm.proxy.auth.auth_checks import get_end_user_object

    end_user_row = MagicMock()
    end_user_row.dict = lambda: {"user_id": "eu-1", "blocked": False, "spend": 3.0}

    mock_prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma_client)
    mock_prisma_client.db.litellm_endusertable.find_unique = AsyncMock(return_value=end_user_row)

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_end_user_object(
        end_user_id="eu-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_EndUserTable)
    assert result.user_id == "eu-1"
    assert result.blocked is False
    assert result.spend == 3.0


def _end_user_registry_row(user_id: str):
    """A row as the restricted-id registry query sees it: only ``user_id`` is read off it."""
    return SimpleNamespace(user_id=user_id)


def _end_user_db_row(user_id: str, **fields):
    row = MagicMock()
    row.user_id = user_id
    row.dict = lambda: {"user_id": user_id, "blocked": False, "spend": 0.0, **fields}
    return row


@pytest.fixture
def end_user_registry_skip_enabled(monkeypatch):
    """Both bypass gates off: the default deployment, and the only state the registry skip runs in."""
    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)


@pytest.mark.asyncio
async def test_get_end_user_object_never_queries_db_for_unrestricted_end_users(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """
    Regression: an end user carrying no restriction must not cost a DB read per request.

    Spend tracking auto-creates a row for every distinct caller-supplied ``user`` id with every
    restriction field null, so a high-cardinality deployment misses the per-pod cache on virtually
    every request. Before the cached registry each miss ran its own Postgres find_unique, twice per
    request, and under Prisma pool contention those queued for minutes inside user_api_key_auth.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[_end_user_registry_row("eu-blocked")])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1"))
    cache = UserApiKeyCache()

    assert (
        await get_end_user_object(
            end_user_id="eu-anon-1",
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        is None
    )
    mock_prisma.db.litellm_endusertable.find_unique.assert_not_awaited()

    mock_prisma.db.litellm_endusertable.find_many.assert_awaited_once()
    registry_call = mock_prisma.db.litellm_endusertable.find_many.call_args
    assert registry_call.kwargs["take"] == END_USER_RESTRICTED_REGISTRY_MAX_SIZE + 1

    mock_prisma.db.litellm_endusertable.find_many.reset_mock()
    assert (
        await get_end_user_object(
            end_user_id="eu-anon-2",
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        is None
    )
    # A second, different unknown id inside the TTL costs nothing: no rebuild, no row fetch.
    mock_prisma.db.litellm_endusertable.find_many.assert_not_awaited()
    mock_prisma.db.litellm_endusertable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_still_fetches_restricted_end_user(
    rust_auth_stores: RustAuthStores, end_user_registry_skip_enabled
):
    """An id in the registry keeps today's path: fetched, TTL-bounded in cache, then served cached."""
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[_end_user_registry_row("eu-blocked")])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(
        return_value=_end_user_db_row("eu-blocked", blocked=True)
    )
    cache = _TtlRecordingCache()

    blocked = await get_end_user_object(
        end_user_id="eu-blocked",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert isinstance(blocked, LiteLLM_EndUserTable)
    assert blocked.blocked is True
    mock_prisma.db.litellm_endusertable.find_unique.assert_awaited_once()
    # Without a ttl the Redis entry never expires, so a later unblock would never be picked up.
    assert (AuthObject.end_user("eu-blocked"), DEFAULT_MANAGEMENT_OBJECT_IN_MEMORY_CACHE_TTL) in cache.writes

    mock_prisma.db.litellm_endusertable.find_unique.reset_mock()
    again = await get_end_user_object(
        end_user_id="eu-blocked",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert again is not None and again.blocked is True
    mock_prisma.db.litellm_endusertable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_caches_empty_restricted_registry(
    rust_auth_stores: RustAuthStores, end_user_registry_skip_enabled
):
    """No restricted end users at all is a valid answer and must be cached, not re-queried."""
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1"))
    cache = UserApiKeyCache()

    assert (
        await get_end_user_object(
            end_user_id="eu-anon-1",
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        is None
    )
    # "Nobody is restricted" is a cached answer, not a cache miss (which would read back as None).
    cached_registry = await cache.async_get_cache(key=AuthObject.end_user_restricted_registry())
    assert cached_registry is not None
    assert tuple(cached_registry) == ()

    assert (
        await get_end_user_object(
            end_user_id="eu-anon-2",
            prisma_client=mock_prisma,
            user_api_key_cache=cache,
        )
        is None
    )
    mock_prisma.db.litellm_endusertable.find_many.assert_awaited_once()
    mock_prisma.db.litellm_endusertable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_registry_db_error_negative_caches_and_keeps_per_id_fetch(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """
    A degraded database must not be re-asked for the registry on every request.

    Restrictions keep being enforced through the per-id fetch, exactly as before the registry
    existed, but the failing scan is suppressed for the negative-cache window instead of running
    again on every request on top of that fetch. It is retried once the window closes.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(side_effect=Exception("registry query failed"))
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(
        side_effect=lambda **kwargs: _end_user_db_row(kwargs["where"]["user_id"], blocked=True)
    )
    cache = _TtlRecordingCache()

    first = await get_end_user_object(
        end_user_id="eu-blocked-1",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert first is not None and first.blocked is True
    assert (
        await cache.async_get_cache(key=AuthObject.end_user_restricted_registry())
        == END_USER_RESTRICTED_REGISTRY_OVERFLOW_SENTINEL
    )
    assert (AuthObject.end_user_restricted_registry(), REGISTRY_ERROR_NEGATIVE_CACHE_TTL) in cache.writes

    second = await get_end_user_object(
        end_user_id="eu-blocked-2",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert second is not None and second.blocked is True
    mock_prisma.db.litellm_endusertable.find_many.assert_awaited_once()

    # The window closing (here: the entry expiring) puts the registry back in play.
    await cache.async_delete_cache(key=AuthObject.end_user_restricted_registry().key)
    third = await get_end_user_object(
        end_user_id="eu-blocked-3",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert third is not None and third.blocked is True
    assert mock_prisma.db.litellm_endusertable.find_many.await_count == 2


@pytest.mark.asyncio
async def test_registry_db_error_is_logged_at_warning(rust_auth_stores: RustAuthStores, end_user_registry_skip_enabled):
    """
    A registry that stops loading is a silent enforcement degradation, so seeing it must not
    require debug logging: per-id lookups still enforce restrictions, but an operator has no other
    signal that the database is failing the scan and that every request is paying for it.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(side_effect=Exception("registry query failed"))
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-1", blocked=True))

    with patch("litellm.proxy.auth.auth_checks.verbose_proxy_logger") as mock_logger:
        await get_end_user_object(
            end_user_id="eu-1",
            prisma_client=mock_prisma,
            user_api_key_cache=UserApiKeyCache(),
        )

    warnings = [_rendered_log_message(call) for call in mock_logger.warning.call_args_list]
    assert any(
        AuthObject.end_user_restricted_registry().key in message and "registry query failed" in message
        for message in warnings
    )


@pytest.mark.asyncio
async def test_end_user_registry_load_is_single_flighted_across_concurrent_requests(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """
    A cold registry under load must run one scan, not one per in-flight request.

    The registry query is an unindexed scan over the end-user table, which for the deployments this
    exists for holds hundreds of thousands of rows; a TTL expiry on a busy worker would otherwise
    fan it out across every concurrent request.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    async def fake_find_many(**kwargs):
        await asyncio.sleep(0)
        return [_end_user_registry_row("eu-blocked")]

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(side_effect=fake_find_many)
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1"))
    cache = UserApiKeyCache()

    results = await asyncio.gather(
        *(
            get_end_user_object(
                end_user_id="eu-anon-1",
                prisma_client=mock_prisma,
                user_api_key_cache=cache,
            )
            for _ in range(8)
        )
    )

    assert all(result is None for result in results)
    mock_prisma.db.litellm_endusertable.find_many.assert_awaited_once()
    mock_prisma.db.litellm_endusertable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_oversized_registry_falls_back_and_stops_refetching(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """Past the cap the registry is unusable: keep the per-id path, but stop rebuilding the set."""
    from litellm.proxy.auth.auth_checks import get_end_user_object

    oversized = [_end_user_registry_row(f"eu-{index}") for index in range(END_USER_RESTRICTED_REGISTRY_MAX_SIZE + 1)]
    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=oversized)
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(
        side_effect=lambda **kwargs: _end_user_db_row(kwargs["where"]["user_id"], blocked=True)
    )
    cache = UserApiKeyCache()

    first = await get_end_user_object(
        end_user_id="eu-anon-1",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert first is not None and first.blocked is True
    assert (
        await cache.async_get_cache(key=AuthObject.end_user_restricted_registry())
        == END_USER_RESTRICTED_REGISTRY_OVERFLOW_SENTINEL
    )

    second = await get_end_user_object(
        end_user_id="eu-anon-2",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )
    assert second is not None and second.blocked is True
    mock_prisma.db.litellm_endusertable.find_many.assert_awaited_once()
    assert mock_prisma.db.litellm_endusertable.find_unique.await_count == 2


@pytest.mark.asyncio
async def test_get_end_user_object_default_budget_gate_keeps_fetching_unrestricted_end_users(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    """
    With ``max_end_user_budget_id`` set, an existing unrestricted row is not equivalent to a missing
    one: the default budget is grafted onto whatever row exists and is then enforced, so the skip
    has to stay off entirely.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "default-eu-budget")
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)

    budget_row = MagicMock()
    budget_row.dict = lambda: {"budget_id": "default-eu-budget", "max_budget": 25.0}

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1"))
    mock_prisma.db.litellm_budgettable.find_unique = AsyncMock(return_value=budget_row)

    result = await get_end_user_object(
        end_user_id="eu-anon-1",
        prisma_client=mock_prisma,
        user_api_key_cache=UserApiKeyCache(),
    )

    assert result is not None
    assert result.litellm_budget_table is not None
    assert result.litellm_budget_table.max_budget == 25.0
    mock_prisma.db.litellm_endusertable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_token_budget_gate_keeps_fetching_unrestricted_end_users(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """
    A token-supplied end-user budget is enforced against the row's recorded spend, so the row has
    to be loaded even though nothing on it is restricted.

    A ``user_custom_auth`` callable can set ``end_user_max_budget`` on the returned token for an
    end user whose row carries no budget of its own, which keeps it out of the registry.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1", spend=100.0))
    cache = UserApiKeyCache()

    result = await get_end_user_object(
        end_user_id="eu-anon-1",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
        token_end_user_max_budget=50.0,
    )

    assert result is not None
    assert result.spend == 100.0
    mock_prisma.db.litellm_endusertable.find_unique.assert_awaited_once()
    mock_prisma.db.litellm_endusertable.find_many.assert_not_awaited()


def _budget_lookup_by_id(budgets: Mapping[str, float]) -> AsyncMock:
    """A ``litellm_budgettable.find_unique`` double that serves the given budgets by id."""

    async def _find_unique(where: Mapping[str, str]) -> MagicMock | None:
        budget_id = where["budget_id"]
        if budget_id not in budgets:
            return None
        row = MagicMock()
        row.dict = lambda: {"budget_id": budget_id, "max_budget": budgets[budget_id]}
        return row

    return AsyncMock(side_effect=_find_unique)


@pytest.mark.asyncio
async def test_get_end_user_object_key_default_budget_beats_global_default_without_leaking_across_keys(
    rust_auth_stores: RustAuthStores,
    monkeypatch,
):
    """Two service-account keys with different ``end_user_budget_id`` values must each see their
    own default on the same unknown-but-existing end user, and the proxy-wide default must lose
    to both. The row is cached after the first call, so the second call exercises the cache path.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "global-eu-budget")
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-shared"))
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id(
        {"global-eu-budget": 100.0, "svc-a-budget": 0.5, "svc-b-budget": 7.0}
    )
    cache = UserApiKeyCache()

    for_key_a = await get_end_user_object(
        end_user_id="eu-shared",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
        key_end_user_budget_id="svc-a-budget",
    )
    for_key_b = await get_end_user_object(
        end_user_id="eu-shared",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
        key_end_user_budget_id="svc-b-budget",
    )
    for_plain_key = await get_end_user_object(
        end_user_id="eu-shared",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )

    assert for_key_a is not None and for_key_a.litellm_budget_table is not None
    assert for_key_a.litellm_budget_table.max_budget == 0.5
    assert for_key_b is not None and for_key_b.litellm_budget_table is not None
    assert for_key_b.litellm_budget_table.max_budget == 7.0
    assert for_plain_key is not None and for_plain_key.litellm_budget_table is not None
    assert for_plain_key.litellm_budget_table.max_budget == 100.0
    mock_prisma.db.litellm_endusertable.find_unique.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_end_user_object_cached_row_does_not_carry_another_keys_default_budget(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    """A key without a default must see the end user unrestricted even after a key with a default
    populated the shared per-end-user cache entry for the same id."""
    from litellm.proxy.auth.auth_checks import get_end_user_object

    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-shared"))
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id({"svc-a-budget": 0.5})
    cache = UserApiKeyCache()

    for_key_a = await get_end_user_object(
        end_user_id="eu-shared",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
        key_end_user_budget_id="svc-a-budget",
    )
    for_plain_key = await get_end_user_object(
        end_user_id="eu-shared",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
    )

    assert for_key_a is not None and for_key_a.litellm_budget_table is not None
    assert for_key_a.litellm_budget_table.max_budget == 0.5
    assert for_plain_key is not None
    assert for_plain_key.litellm_budget_table is None


@pytest.mark.asyncio
async def test_get_end_user_object_caches_row_with_global_default_but_never_a_key_default(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    """The cached row is what post-request readers (Prometheus customer gauges) see: it must keep
    the proxy-wide default exactly as before, while a key default stays on the request copy."""
    from litellm.proxy.auth.auth_checks import get_end_user_object

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "global-budget")
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-cached"))
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id({"svc-a-budget": 0.5, "global-budget": 7.0})
    cache = UserApiKeyCache()

    for_key_a = await get_end_user_object(
        end_user_id="eu-cached",
        prisma_client=mock_prisma,
        user_api_key_cache=cache,
        key_end_user_budget_id="svc-a-budget",
    )
    cached = await cache.async_get_cache(key=AuthObject.end_user("eu-cached"), model_type=LiteLLM_EndUserTable)

    assert for_key_a is not None and for_key_a.litellm_budget_table is not None
    assert for_key_a.litellm_budget_table.max_budget == 0.5
    assert cached is not None and cached.litellm_budget_table is not None
    assert cached.litellm_budget_table.max_budget == 7.0


@pytest.mark.asyncio
async def test_get_end_user_object_key_default_budget_loads_unrestricted_row_without_global_default(
    rust_auth_stores: RustAuthStores,
    end_user_registry_skip_enabled,
):
    """With no proxy-wide default, a key default alone must keep the registry skip off, otherwise
    the unrestricted row is never loaded and the key default is never enforced.
    """
    from litellm.proxy.auth.auth_checks import get_end_user_object

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-anon-1", spend=3.0))
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id({"svc-a-budget": 2.0})

    result = await get_end_user_object(
        end_user_id="eu-anon-1",
        prisma_client=mock_prisma,
        user_api_key_cache=UserApiKeyCache(),
        key_end_user_budget_id="svc-a-budget",
    )

    assert result is not None
    assert result.spend == 3.0
    assert result.litellm_budget_table is not None
    assert result.litellm_budget_table.max_budget == 2.0
    mock_prisma.db.litellm_endusertable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_end_user_object_explicit_end_user_budget_beats_key_default(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    from litellm.proxy.auth.auth_checks import get_end_user_object

    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", False)

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(
        return_value=_end_user_db_row(
            "eu-vip",
            budget_id="vip-budget",
            litellm_budget_table={"budget_id": "vip-budget", "max_budget": 500.0},
        )
    )
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id({"svc-a-budget": 0.5})

    result = await get_end_user_object(
        end_user_id="eu-vip",
        prisma_client=mock_prisma,
        user_api_key_cache=UserApiKeyCache(),
        key_end_user_budget_id="svc-a-budget",
    )

    assert result is not None and result.litellm_budget_table is not None
    assert result.litellm_budget_table.max_budget == 500.0
    mock_prisma.db.litellm_budgettable.find_unique.assert_not_awaited()


@pytest.mark.asyncio
async def test_resolve_default_end_user_budget_falls_back_to_global_when_key_budget_is_missing(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    from litellm.proxy.auth.auth_checks import resolve_default_end_user_budget

    monkeypatch.setattr(litellm, "max_end_user_budget_id", "global-eu-budget")

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_budgettable.find_unique = _budget_lookup_by_id({"global-eu-budget": 100.0})

    resolved = await resolve_default_end_user_budget(
        prisma_client=mock_prisma,
        user_api_key_cache=UserApiKeyCache(),
        key_end_user_budget_id="deleted-budget",
    )

    assert resolved is not None
    assert resolved.budget_id == "global-eu-budget"
    assert resolved.max_budget == 100.0


@pytest.mark.asyncio
async def test_end_user_id_validation_gate_still_resolves_unrestricted_end_users(
    rust_auth_stores: RustAuthStores, monkeypatch
):
    """
    With ``validate_end_user_id_in_db`` on, existence itself is the answer, so the skip stays off.

    Skipping here would turn every unrestricted customer into an unknown id and drop it from the
    request, which for a deployment with no default budget means the id silently stops being tracked.
    """
    from litellm.proxy.auth.auth_checks import resolve_and_validate_end_user_id

    monkeypatch.setattr(litellm, "max_end_user_budget_id", None)
    monkeypatch.setattr(litellm, "validate_end_user_id_in_db", True)

    mock_prisma = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, mock_prisma)
    mock_prisma.db.litellm_endusertable.find_many = AsyncMock(return_value=[])
    mock_prisma.db.litellm_endusertable.find_unique = AsyncMock(return_value=_end_user_db_row("eu-known-1"))
    mock_prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
    mock_prisma.db.litellm_usertable.find_first = AsyncMock(return_value=None)

    resolved = await resolve_and_validate_end_user_id(
        raw_end_user_id="eu-known-1",
        prisma_client=mock_prisma,
        user_api_key_cache=UserApiKeyCache(),
    )

    assert resolved == "eu-known-1"
    mock_prisma.db.litellm_endusertable.find_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_team_membership_db_fetch_returns_validated_membership(monkeypatch):
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.auth.auth_checks import get_team_membership

    _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(return_value=_membership_json(user_id="u-1", team_id="t-1", spend=1.5)),
    )
    mock_prisma_client = MagicMock()

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_team_membership(
        user_id="u-1",
        team_id="t-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_TeamMembership)
    assert result.user_id == "u-1"
    assert result.team_id == "t-1"
    assert result.spend == 1.5


@pytest.mark.asyncio
async def test_get_team_membership_check_db_only_bypasses_stale_cache(monkeypatch):
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.auth.auth_checks import get_team_membership

    cache: Final = UserApiKeyCache()
    cache_key: Final = AuthObject.team_membership_reservation(user_id="u-fresh", team_id="t-fresh")
    stale_membership: Final = LiteLLM_TeamMembership(user_id="u-fresh", team_id="t-fresh", spend=1.0)
    await cache.async_set_cache(key=cache_key, value=stale_membership, model_type=LiteLLM_TeamMembership)

    database_row: Final = _membership_json(user_id="u-fresh", team_id="t-fresh", spend=9.0)
    store: Final = _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(return_value=database_row),
        AsyncMock(return_value=database_row),
    )
    prisma: Final = MagicMock()

    cached: Final = await get_team_membership(
        user_id="u-fresh",
        team_id="t-fresh",
        prisma_client=prisma,
        user_api_key_cache=cache,
    )
    fresh: Final = await get_team_membership(
        user_id="u-fresh",
        team_id="t-fresh",
        prisma_client=prisma,
        user_api_key_cache=cache,
        check_db_only=True,
    )

    assert cached is not None and cached.spend == 1.0
    assert fresh is not None and fresh.spend == 9.0
    store.reader.assert_not_awaited()
    store.writer.assert_awaited_once()
    with pytest.raises(Exception, match=r"^No db connected$"):
        await get_team_membership(
            user_id="u-fresh",
            team_id="t-fresh",
            prisma_client=None,
            user_api_key_cache=cache,
            check_db_only=True,
        )


@pytest.mark.asyncio
async def test_get_team_membership_cache_miss_reads_replica_and_check_db_only_reads_writer(monkeypatch):
    from litellm.proxy.auth.auth_checks import get_team_membership

    store: Final = _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(return_value=_membership_json(user_id="u-read", team_id="t-read", spend=2.0)),
        AsyncMock(return_value=_membership_json(user_id="u-read", team_id="t-read", spend=9.0)),
    )
    prisma_client: Final = MagicMock()
    cache: Final = UserApiKeyCache()

    reader_membership: Final = await get_team_membership(
        user_id="u-read",
        team_id="t-read",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
    )
    writer_membership: Final = await get_team_membership(
        user_id="u-read",
        team_id="t-read",
        prisma_client=prisma_client,
        user_api_key_cache=cache,
        check_db_only=True,
    )

    assert reader_membership is not None and reader_membership.spend == 2.0
    assert writer_membership is not None and writer_membership.spend == 9.0
    store.reader.assert_awaited_once()
    store.writer.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_team_membership_negative_caches_a_missing_row(monkeypatch):
    """
    Regression (LIT-7358): a member with no LiteLLM_TeamMembership row is the common lite-login case,
    and the session-token refresh reads this loader on every request. Before the fix a missing row
    returned None without caching, so every request re-queried the DB. The miss must be cached so the
    second request serves from cache and never touches the DB.
    """
    from litellm.proxy.auth.auth_checks import get_team_membership
    from litellm.proxy.common_utils.user_api_key_cache import (
        NO_TEAM_MEMBERSHIP_SENTINEL,
    )

    store = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(return_value=None))
    mock_prisma_client = MagicMock()

    cache = UserApiKeyCache()

    first = await get_team_membership(
        user_id="u-1", team_id="t-1", prisma_client=mock_prisma_client, user_api_key_cache=cache
    )
    second = await get_team_membership(
        user_id="u-1", team_id="t-1", prisma_client=mock_prisma_client, user_api_key_cache=cache
    )

    assert first is None
    assert second is None
    store.reader.assert_awaited_once()
    cached = await cache.async_get_cache(key=AuthObject.team_membership_reservation(user_id="u-1", team_id="t-1"))
    assert cached == NO_TEAM_MEMBERSHIP_SENTINEL


@pytest.mark.asyncio
async def test_get_team_membership_reads_sentinel_as_no_membership_not_a_model(monkeypatch: pytest.MonkeyPatch):
    """
    The negative-cache sentinel is a plain string sharing the key a serialized membership uses.
    A pre-seeded sentinel must read back as None (no DB read), never be mistaken for a membership.
    """
    from litellm.proxy.auth.auth_checks import get_team_membership
    from litellm.proxy.common_utils.user_api_key_cache import (
        NO_TEAM_MEMBERSHIP_SENTINEL,
    )

    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id="u-1", team_id="t-1"),
        value=NO_TEAM_MEMBERSHIP_SENTINEL,
    )

    store = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(return_value=None))

    result = await get_team_membership(
        user_id="u-1", team_id="t-1", prisma_client=MagicMock(), user_api_key_cache=cache
    )

    assert result is None
    store.reader.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_team_membership_coalesces_parallel_db_fetches(monkeypatch):
    from litellm.proxy.auth.auth_checks import get_team_membership

    started = asyncio.Event()
    release = asyncio.Event()
    membership_row = _membership_json(user_id="u-parallel", team_id="t-parallel", spend=1.0)

    async def _slow_find_unique(*args, **kwargs):
        started.set()
        await release.wait()
        return membership_row

    store = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(side_effect=_slow_find_unique))
    mock_prisma_client = MagicMock()
    cache = UserApiKeyCache()

    async def _load():
        return await get_team_membership(
            user_id="u-parallel",
            team_id="t-parallel",
            prisma_client=mock_prisma_client,
            user_api_key_cache=cache,
        )

    first = asyncio.create_task(_load())
    second = asyncio.create_task(_load())
    await started.wait()
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, second)

    assert results[0] is not None and results[1] is not None
    assert results[0].user_id == "u-parallel"
    assert results[1].user_id == "u-parallel"
    store.reader.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_team_membership_invalidation_waits_for_in_flight_load_then_evicts_it(monkeypatch):
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.auth.auth_checks import get_team_membership, invalidate_team_member_spend_state
    from litellm.proxy.common_utils.cache_pydantic_utils import CacheCodec

    started = asyncio.Event()
    release_stale = asyncio.Event()
    rows = iter(("budget-old", "budget-new"))

    async def _find_unique(*args, **kwargs):
        budget_id = next(rows)
        row = _membership_json(user_id="u-inv", team_id="t-inv", spend=1.0, budget_id=budget_id)
        if budget_id == "budget-old":
            started.set()
            await release_stale.wait()
        return row

    store = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(side_effect=_find_unique))
    mock_prisma_client = MagicMock()
    cache = UserApiKeyCache()
    _key = AuthObject.team_membership_reservation(user_id="u-inv", team_id="t-inv")

    async def _load():
        return await get_team_membership(
            user_id="u-inv", team_id="t-inv", prisma_client=mock_prisma_client, user_api_key_cache=cache
        )

    stale = asyncio.create_task(_load())
    await asyncio.wait_for(started.wait(), timeout=2)
    invalidation = asyncio.create_task(
        invalidate_team_member_spend_state(user_id="u-inv", team_id="t-inv", user_api_key_cache=cache)
    )
    for _ in range(5):
        await asyncio.sleep(0)
    assert not invalidation.done()

    release_stale.set()
    await asyncio.wait_for(invalidation, timeout=2)
    stale_result = await stale
    assert stale_result is not None and stale_result.budget_id == "budget-old"
    assert await cache.async_get_cache(key=_key) is None

    fresh_result = await _load()
    assert fresh_result is not None and fresh_result.budget_id == "budget-new"
    assert store.reader.await_count == 2
    cached = CacheCodec.deserialize(await cache.async_get_cache(key=_key), model_type=LiteLLM_TeamMembership)
    assert cached is not None and cached.budget_id == "budget-new"
    again = await _load()
    assert again is not None and again.budget_id == "budget-new"
    assert store.reader.await_count == 2


@pytest.mark.asyncio
async def test_get_team_membership_invalidation_during_cache_write_evicts_stale_entry(monkeypatch):
    from litellm.proxy.auth.auth_checks import get_team_membership, invalidate_team_member_spend_state

    write_started = asyncio.Event()
    release_write = asyncio.Event()

    class _SlowWriteCache(UserApiKeyCache):
        async def async_set_cache(self, key, value, local_only=False, **kwargs):
            write_started.set()
            await release_write.wait()
            return await super().async_set_cache(key, value, local_only=local_only, **kwargs)

    _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(return_value=_membership_json(user_id="u-w", team_id="t-w", spend=1.0, budget_id="budget-old")),
    )
    mock_prisma_client = MagicMock()
    cache = _SlowWriteCache()

    stale = asyncio.create_task(
        get_team_membership(user_id="u-w", team_id="t-w", prisma_client=mock_prisma_client, user_api_key_cache=cache)
    )
    await asyncio.wait_for(write_started.wait(), timeout=2)
    invalidation = asyncio.create_task(
        invalidate_team_member_spend_state(user_id="u-w", team_id="t-w", user_api_key_cache=cache)
    )
    for _ in range(5):
        await asyncio.sleep(0)
    assert not invalidation.done()

    release_write.set()
    await asyncio.wait_for(invalidation, timeout=2)
    stale_result = await stale

    assert stale_result is not None and stale_result.budget_id == "budget-old"
    assert await cache.async_get_cache(key=AuthObject.team_membership_reservation(user_id="u-w", team_id="t-w")) is None


@pytest.mark.asyncio
async def test_common_checks_calls_get_team_membership_once_per_request():
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    team = LiteLLM_TeamTable(team_id="t-once")
    token = UserAPIKeyAuth(token="k-once", user_id="u-once", team_id="t-once", models=["gpt-4o-mini"])
    membership = MagicMock()
    membership.litellm_budget_table = None
    membership.spend = 0.0

    with (
        patch(  # test-quality-ok: common_checks imports prisma_client from proxy_server
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: common_checks imports user_api_key_cache from proxy_server
            "litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()
        ),
        patch(  # test-quality-ok: counts membership loads; common_checks has no membership seam
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=membership,
        ) as load_membership,
        patch(  # test-quality-ok: common_checks imports get_current_spend locally
            "litellm.proxy.proxy_server.get_current_spend", new_callable=AsyncMock, return_value=0.0
        ),
    ):
        result = await common_checks(
            request_body={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]},
            team_object=team,
            user_object=LiteLLM_UserTable(user_id="u-once"),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/chat/completions",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=token,
            request=MagicMock(spec=Request),
        )

    assert result is True
    assert load_membership.await_count == 1


@pytest.mark.asyncio
async def test_common_checks_skips_membership_load_when_no_check_reads_it():
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    team = LiteLLM_TeamTable(team_id="t-lazy")
    token = UserAPIKeyAuth(token="k-lazy", user_id="u-lazy", team_id="t-lazy")

    with (
        patch(  # test-quality-ok: common_checks imports prisma_client from proxy_server
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: common_checks imports user_api_key_cache from proxy_server
            "litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()
        ),
        patch(  # test-quality-ok: counts membership loads; common_checks has no membership seam
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
        ) as load_membership,
    ):
        result = await common_checks(
            request_body={},
            team_object=team,
            user_object=LiteLLM_UserTable(user_id="u-lazy"),
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/key/info",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=token,
            request=MagicMock(spec=Request),
        )

    assert result is True
    load_membership.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_team_membership_db_error_surfaces_and_retries_next_call(monkeypatch):
    from litellm.proxy.auth.auth_checks import get_team_membership

    membership_row = _membership_json(user_id="u-fail", team_id="t-fail", spend=1.0)
    store = _install_store(
        monkeypatch, RustTeamMembershipRepository, AsyncMock(side_effect=[RuntimeError("db down"), membership_row])
    )
    mock_prisma_client = MagicMock()
    cache = UserApiKeyCache()

    with pytest.raises(RuntimeError, match="db down"):
        await get_team_membership(
            user_id="u-fail",
            team_id="t-fail",
            prisma_client=mock_prisma_client,
            user_api_key_cache=cache,
        )
    cached_after_failure = await cache.async_get_cache(
        key=AuthObject.team_membership_reservation(user_id="u-fail", team_id="t-fail")
    )
    recovered = await get_team_membership(
        user_id="u-fail",
        team_id="t-fail",
        prisma_client=mock_prisma_client,
        user_api_key_cache=cache,
    )

    assert cached_after_failure is None
    assert recovered is not None
    assert recovered.user_id == "u-fail"
    assert store.reader.await_count == 2


class _RestrictedMemberCheckDeps(TypedDict):
    team_object: ReadOnly[LiteLLM_TeamTable]
    valid_token: ReadOnly[UserAPIKeyAuth]
    prisma_client: ReadOnly[MagicMock]
    user_api_key_cache: ReadOnly[UserApiKeyCache]
    proxy_logging_obj: ReadOnly[ProxyLogging]


def _restricted_member_check_deps(monkeypatch: pytest.MonkeyPatch) -> _RestrictedMemberCheckDeps:
    _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(side_effect=httpx.ConnectError("All connection attempts failed")),
    )
    cache = UserApiKeyCache()
    return {
        "team_object": LiteLLM_TeamTable(team_id="team-outage", models=["claude-sonnet-5"]),
        "valid_token": UserAPIKeyAuth(token="hashed-fake", user_id="bob", team_id="team-outage"),
        "prisma_client": MagicMock(),
        "user_api_key_cache": cache,
        "proxy_logging_obj": ProxyLogging(user_api_key_cache=cache),
    }


@pytest.mark.asyncio
async def test_check_team_member_model_access_fails_closed_when_the_membership_read_hits_a_db_outage(monkeypatch):
    from litellm.proxy.auth.auth_checks import check_team_member_model_access
    from litellm.proxy.auth.auth_exception_handler import _as_proxy_exception

    with pytest.raises(httpx.ConnectError) as raised:
        await check_team_member_model_access(
            model="claude-sonnet-5", llm_router=None, **_restricted_member_check_deps(monkeypatch)
        )

    surfaced = _as_proxy_exception(raised.value)
    assert (surfaced.code, surfaced.type) == ("503", ProxyErrorTypes.no_db_connection)


@pytest.mark.asyncio
async def test_check_team_member_budget_fails_closed_when_the_membership_read_hits_a_db_outage(monkeypatch):
    with pytest.raises(httpx.ConnectError):
        await _check_team_member_budget(user_object=None, **_restricted_member_check_deps(monkeypatch))


@pytest.mark.asyncio
async def test_get_team_membership_waiter_cancel_does_not_cancel_shared_load(monkeypatch):
    from litellm.proxy.auth.auth_checks import get_team_membership

    started = asyncio.Event()
    release = asyncio.Event()
    membership_row = _membership_json(user_id="u-shield", team_id="t-shield", spend=1.0)

    async def _slow_find_unique(*args, **kwargs):
        started.set()
        await release.wait()
        return membership_row

    store = _install_store(monkeypatch, RustTeamMembershipRepository, AsyncMock(side_effect=_slow_find_unique))
    mock_prisma_client = MagicMock()
    cache = UserApiKeyCache()

    async def _load():
        return await get_team_membership(
            user_id="u-shield",
            team_id="t-shield",
            prisma_client=mock_prisma_client,
            user_api_key_cache=cache,
        )

    owner = asyncio.create_task(_load())
    await started.wait()
    waiter = asyncio.create_task(_load())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    result = await owner

    assert result is not None
    assert result.user_id == "u-shield"
    store.reader.assert_awaited_once()


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_evicts_the_negative_cache_sentinel(monkeypatch):
    """
    A member who later gains a per-member budget writes a membership row and calls
    invalidate_team_member_spend_state. That must drop a cached "no membership" sentinel so the next
    request re-reads the DB and honors the new budget instead of serving the stale miss until TTL.
    """
    from litellm.proxy.auth.auth_checks import get_team_membership, invalidate_team_member_spend_state

    cache = UserApiKeyCache()
    store = _install_store(
        monkeypatch,
        RustTeamMembershipRepository,
        AsyncMock(side_effect=[None, _membership_json(user_id="u-1", team_id="t-1", spend=0.0)]),
    )
    mock_prisma_client = MagicMock()

    before = await get_team_membership(
        user_id="u-1", team_id="t-1", prisma_client=mock_prisma_client, user_api_key_cache=cache
    )
    assert before is None

    await invalidate_team_member_spend_state(user_id="u-1", team_id="t-1", user_api_key_cache=cache)
    assert await cache.async_get_cache(key=AuthObject.team_membership_reservation(user_id="u-1", team_id="t-1")) is None

    after = await get_team_membership(
        user_id="u-1", team_id="t-1", prisma_client=mock_prisma_client, user_api_key_cache=cache
    )
    assert after is not None
    assert after.user_id == "u-1"
    assert store.reader.await_count == 2


@pytest.mark.asyncio
async def test_get_access_object_db_fetch_returns_validated_access_group(rust_auth_stores: RustAuthStores):
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import get_access_object

    access_row = LiteLLM_AccessGroupTable(
        access_group_id="ag-1",
        access_group_name="group one",
        access_model_names=["gpt-4"],
    )

    mock_prisma_client = MagicMock()
    rust_auth_stores.access_group.seed("ag-1", access_row)

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_access_object(
        access_group_id="ag-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
        proxy_logging_obj=None,
    )

    assert isinstance(result, LiteLLM_AccessGroupTable)
    assert result.access_group_id == "ag-1"
    assert result.access_model_names == ["gpt-4"]


@pytest.mark.asyncio
async def test_get_access_object_distinguishes_absent_group_from_unreadable_row(rust_auth_stores: RustAuthStores):
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import AccessGroupNotFoundError, get_access_object

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)

    absent_client = MagicMock()
    with pytest.raises(AccessGroupNotFoundError) as absent_info:
        await get_access_object("typo-group", absent_client, mock_cache)
    assert absent_info.value.status_code == 404
    assert "Access group doesn't exist in db" in str(absent_info.value.detail)

    unreadable_client = MagicMock()
    rust_auth_stores.access_group.reader["real-group"] = ConnectionError("db unreachable")
    with pytest.raises(HTTPException) as unreadable_info:
        await get_access_object("real-group", unreadable_client, mock_cache)
    assert unreadable_info.value.status_code == 404
    assert not isinstance(unreadable_info.value, AccessGroupNotFoundError)


@pytest.mark.asyncio
async def test_get_team_object_by_alias_db_fetch_returns_cached_obj(monkeypatch):
    from litellm.proxy._types import LiteLLM_TeamTableCachedObj
    from litellm.proxy.auth.auth_checks import get_team_object_by_alias

    install_rust_auth_stores(
        monkeypatch,
        RustAuthStores(
            team=FakeTeamStore(rows={"t-9": {"team_id": "t-9", "team_alias": "alias-9", "models": ["gpt-4"]}})
        ),
    )
    mock_prisma_client = MagicMock()

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_team_object_by_alias(
        team_alias="alias-9",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_TeamTableCachedObj)
    assert result.team_id == "t-9"
    assert result.team_alias == "alias-9"
    assert result.models == ["gpt-4"]


@pytest.mark.asyncio
async def test_get_team_object_by_alias_loads_model_aliases_relation(monkeypatch):
    """LIT-5858: same regression as `test_get_team_object_loads_model_aliases_relation`, for the
    `team_alias_jwt_field` lookup."""
    from litellm.proxy.auth.auth_checks import get_team_object_by_alias
    from litellm.proxy.auth.team_grants import team_model_aliases

    team: Final = {
        "team_id": "team-aliases",
        "team_alias": "aliases",
        "models": ["gpt-4o"],
        "litellm_model_table": _TEAM_ALIAS_TABLE_ROW,
    }
    install_rust_auth_stores(monkeypatch, RustAuthStores(team=FakeTeamStore(rows={"team-aliases": team})))
    mock_prisma_client = MagicMock()

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    team = await get_team_object_by_alias(
        team_alias="aliases",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert team_model_aliases(team) == {"fast": "gpt-4o"}


@pytest.mark.asyncio
async def test_get_org_object_by_alias_db_fetch_returns_validated_org(monkeypatch):
    from litellm.proxy._types import LiteLLM_OrganizationTable
    from litellm.proxy.auth.auth_checks import get_org_object_by_alias

    org: Final = {
        "organization_id": "org-1",
        "organization_alias": "org-alias",
        "budget_id": "b-1",
        "created_by": "admin",
        "updated_by": "admin",
        "models": [],
    }
    install_rust_auth_stores(monkeypatch, RustAuthStores(organization=FakeOrganizationStore(rows={"org-1": org})))
    mock_prisma_client = MagicMock()

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_org_object_by_alias(
        org_alias="org-alias",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_OrganizationTable)
    assert result.organization_id == "org-1"
    assert result.budget_id == "b-1"


@pytest.mark.asyncio
async def test_get_object_permission_db_fetch_returns_validated_permission(rust_auth_stores: RustAuthStores):
    from litellm.proxy.auth.auth_checks import get_object_permission

    perm_row = LiteLLM_ObjectPermissionTable(object_permission_id="op-1", vector_stores=["vs-1"])

    mock_prisma_client = MagicMock()
    rust_auth_stores.object_permission.seed("op-1", perm_row)

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_object_permission(
        object_permission_id="op-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_ObjectPermissionTable)
    assert result.object_permission_id == "op-1"
    assert result.vector_stores == ["vs-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("grants", [None, {}, {"server": "Build"}])
async def test_a_grant_column_read_uses_the_writer_and_is_reused_until_eviction(
    rust_auth_stores: RustAuthStores, grants: Mapping[str, str] | None
) -> None:
    cache: Final = UserApiKeyCache()
    prisma: Final = MagicMock()
    key: Final = AuthObject.object_permission("linked")
    rows: Final = rust_auth_stores.object_permission
    rows.writer["linked"] = LiteLLM_ObjectPermissionTable(object_permission_id="linked", mcp_auth_profiles=grants)
    await cache.async_set_cache(key, LiteLLM_ObjectPermissionTable(object_permission_id="linked"))

    for fresh in (True, False):
        row = await auth_checks.get_object_permission(
            "linked", prisma, cache, check_db_only=fresh, require_profile_grants=True
        )
        assert row is not None and "mcp_auth_profiles" in row.model_fields_set
        assert (row.mcp_auth_profiles or {}) == (grants or {})
    assert rows.lookups == [("linked", True)]

    await cache.async_delete_cache(key.key)
    rows.writer["linked"] = LiteLLM_ObjectPermissionTable(object_permission_id="linked", mcp_auth_profiles={"s": "Ops"})
    current: Final = await auth_checks.get_object_permission("linked", prisma, cache, require_profile_grants=True)
    assert current is not None and current.mcp_auth_profiles == {"s": "Ops"}


@pytest.mark.asyncio
async def test_permission_read_finishing_after_eviction_leaves_the_cache_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    cache: Final = UserApiKeyCache()
    key: Final = AuthObject.object_permission("fixture")

    async def read_fixture(object_permission_id: str, *, use_writer: bool) -> str:
        await cache.async_delete_cache(key.key)
        return LiteLLM_ObjectPermissionTable(object_permission_id=object_permission_id).model_dump_json()

    def repository(kind: object) -> SimpleNamespace | None:
        if kind is RustObjectPermissionRepository:
            return SimpleNamespace(find_by_object_permission_id=read_fixture)
        return None

    monkeypatch.setattr(rust_database, "repository", repository)
    row: Final = await auth_checks.get_object_permission("fixture", MagicMock(), cache, require_profile_grants=True)
    assert row is not None and row.object_permission_id == "fixture"
    assert cache.get_local(key) is None


@pytest.mark.asyncio
async def test_get_managed_vector_store_rows_by_uuids_db_fetch_validates_rows():
    from litellm.proxy._types import LiteLLM_ManagedVectorStoresTable
    from litellm.proxy.auth.auth_checks import get_managed_vector_store_rows_by_uuids

    vs_row = MagicMock()
    vs_row.model_dump = lambda: {"vector_store_id": "vs-7", "custom_llm_provider": "openai"}

    mock_prisma_client = MagicMock()
    mock_prisma_client.db.litellm_managedvectorstorestable.find_many = AsyncMock(return_value=[vs_row])

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_managed_vector_store_rows_by_uuids(
        uuids=["vs-7"],
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert len(result) == 1
    assert isinstance(result[0], LiteLLM_ManagedVectorStoresTable)
    assert result[0].vector_store_id == "vs-7"
    assert result[0].custom_llm_provider == "openai"


@pytest.mark.asyncio
async def test_get_project_object_db_fetch_returns_cached_obj(rust_auth_stores: RustAuthStores):
    from litellm.proxy._types import LiteLLM_ProjectTable, LiteLLM_ProjectTableCachedObj
    from litellm.proxy.auth.auth_checks import get_project_object

    project_row = LiteLLM_ProjectTable(project_id="p-1", project_alias="proj", team_id="t-1")

    mock_prisma_client = MagicMock()
    rust_auth_stores.project.seed("p-1", project_row)

    mock_cache = MagicMock()
    mock_cache.async_get_cache = AsyncMock(return_value=None)
    mock_cache.async_set_cache = AsyncMock()

    result = await get_project_object(
        project_id="p-1",
        prisma_client=mock_prisma_client,
        user_api_key_cache=mock_cache,
    )

    assert isinstance(result, LiteLLM_ProjectTableCachedObj)
    assert result.project_id == "p-1"
    assert result.project_alias == "proj"


@pytest.mark.asyncio
async def test_project_allowlist_enforced_when_key_models_empty():
    """
    LIT-3803: a project-bound key with models=[] has no key-level restriction,
    but the project allowlist must still 403 team models outside it.
    """
    from litellm.proxy._types import (
        LiteLLM_ProjectTableCachedObj,
        ProxyErrorTypes,
        ProxyException,
    )
    from litellm.proxy.auth.auth_checks import _run_project_checks, can_key_call_model

    valid_token = UserAPIKeyAuth(
        api_key="hashed-key",
        project_id="p-1",
        team_id="t-1",
        models=[],
    )
    project = LiteLLM_ProjectTableCachedObj(
        project_id="p-1",
        team_id="t-1",
        models=["gemini-2.5-flash-image", "gemini-3.1-flash-lite-preview"],
    )

    assert (
        await can_key_call_model(
            model="gemini-2.5-flash",
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )
        is True
    )

    await _run_project_checks(
        project_object=project,
        _model="gemini-2.5-flash-image",
        llm_router=None,
        skip_budget_checks=True,
        valid_token=valid_token,
        proxy_logging_obj=MagicMock(),
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_project_checks(
            project_object=project,
            _model="gemini-2.5-flash",
            llm_router=None,
            skip_budget_checks=True,
            valid_token=valid_token,
            proxy_logging_obj=MagicMock(),
        )
    assert exc_info.value.type == ProxyErrorTypes.project_model_access_denied
    assert exc_info.value.code == "403"


def _project_with_budget(spend: float, max_budget: float | None):
    from litellm.proxy._types import LiteLLM_BudgetTable, LiteLLM_ProjectTableCachedObj

    return LiteLLM_ProjectTableCachedObj(
        project_id="p-budget",
        team_id="t-1",
        budget_id="b-1",
        spend=spend,
        litellm_budget_table=LiteLLM_BudgetTable(budget_id="b-1", max_budget=max_budget),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "counter_spend, db_spend, max_budget, blocks",
    [
        pytest.param(5.0, 0.0, 5.0, True, id="counter-at-budget-blocks-despite-stale-db-row"),
        pytest.param(4.99, 0.0, 5.0, False, id="counter-under-budget-admits"),
        pytest.param(None, 5.0, 5.0, True, id="no-counter-falls-back-to-persisted-spend"),
        pytest.param(None, 0.0, 5.0, False, id="no-counter-and-no-persisted-spend-admits"),
        pytest.param(None, 0.0, 0.0, True, id="zero-budget-blocks-before-any-spend"),
        pytest.param(12.5, 12.5, 0.0, True, id="zero-budget-blocks-with-spend"),
        pytest.param(12.5, 12.5, None, False, id="null-budget-is-unlimited"),
    ],
)
async def test_project_max_budget_check_blocks_when_live_spend_reaches_the_budget(
    counter_spend, db_spend, max_budget, blocks
):
    from litellm.proxy.auth.auth_checks import _project_max_budget_check

    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    if counter_spend is not None:
        real_spend_counter_store.set_local("spend:project:p-budget", counter_spend)
    valid_token = UserAPIKeyAuth(api_key="hashed-key", project_id="p-budget", team_id="t-1", user_id="u-1")
    proxy_logging_obj = MagicMock()
    proxy_logging_obj.budget_alerts = AsyncMock()

    with patch(  # test-quality-ok: injects a real store for the module global, not a behavior mock
        "litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store
    ):
        if not blocks:
            await _project_max_budget_check(
                project_object=_project_with_budget(spend=db_spend, max_budget=max_budget),
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )
            await asyncio.sleep(0)
            proxy_logging_obj.budget_alerts.assert_not_awaited()
            return
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _project_max_budget_check(
                project_object=_project_with_budget(spend=db_spend, max_budget=max_budget),
                valid_token=valid_token,
                proxy_logging_obj=proxy_logging_obj,
            )
        await asyncio.sleep(0)

    assert exc_info.value.entity_type == Litellm_EntityType.PROJECT.value
    assert exc_info.value.entity_id == "p-budget"
    assert exc_info.value.current_cost == (db_spend if counter_spend is None else counter_spend)
    proxy_logging_obj.budget_alerts.assert_awaited_once()
    assert proxy_logging_obj.budget_alerts.await_args.kwargs["type"] == "project_budget"


def test_is_user_proxy_admin_rejects_view_only_admin():
    """This predicate skips `non_proxy_admin_allowed_routes_check` entirely, so an
    Admin Viewer answering True here would gain every write route. Read parity for
    that role belongs in the route checks, never here."""
    from litellm.proxy.auth.auth_checks import is_user_proxy_admin

    viewer = LiteLLM_UserTable(
        user_id="viewer_user",
        user_email="viewer@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    )
    admin = LiteLLM_UserTable(
        user_id="admin_user",
        user_email="admin@example.com",
        user_role=LitellmUserRoles.PROXY_ADMIN.value,
    )

    assert is_user_proxy_admin(user_obj=viewer) is False
    assert is_user_proxy_admin(user_obj=admin) is True
    assert is_user_proxy_admin(user_obj=None) is False


def _make_wildcard_access_group_router():
    """
    `openai/*` tagged into an access group, plus an untagged `azure/*`, mirroring a
    proxy that fronts a whole provider behind one wildcard deployment.
    """
    from litellm import Router

    return Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {
                    "id": "wildcard-openai",
                    "access_groups": ["default-models"],
                },
            },
            {
                "model_name": "azure/*",
                "litellm_params": {"model": "azure/*", "api_key": "fake"},
                "model_info": {"id": "wildcard-azure"},
            },
        ]
    )


def test_can_object_call_model_access_group_wildcard_accepts_bare_model_name():
    """
    Regression: a key holding only the access group name was denied for `gpt-4o`
    while `openai/gpt-4o` was allowed, because group membership resolved through the
    pattern router's raw regex and skipped the `{provider}/{model}` retry that both
    routing and the direct-wildcard grant already perform.
    """
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_wildcard_access_group_router()

    assert (
        can_object_call_model(
            model="gpt-4o",
            llm_router=router,
            models=["default-models"],
            object_type="key",
        )
        is True
    )


def test_can_object_call_model_access_group_wildcard_accepts_prefixed_model_name():
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_wildcard_access_group_router()

    assert (
        can_object_call_model(
            model="openai/gpt-4o",
            llm_router=router,
            models=["default-models"],
            object_type="key",
        )
        is True
    )


@pytest.mark.parametrize(
    "model",
    [
        "totally-made-up-model-zzz",  # no provider can be inferred
        "azure/some-deployment",  # wildcard exists but carries no access group
    ],
)
def test_can_object_call_model_access_group_wildcard_does_not_over_grant(model):
    """The bare-name retry must not turn an access group into a blanket grant."""
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = _make_wildcard_access_group_router()

    with pytest.raises(ProxyException):
        can_object_call_model(
            model=model,
            llm_router=router,
            models=["default-models"],
            object_type="key",
        )


def test_can_object_call_model_access_group_rejects_unconsumed_namespace():
    """
    `bedrockz/...` infers provider `bedrock` from a fragment of the name, so
    re-prefixing would smuggle an unrecognized namespace through a `bedrock/*` group.
    """
    from litellm import Router
    from litellm.proxy._types import ProxyException
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = Router(
        model_list=[
            {
                "model_name": "bedrock/*",
                "litellm_params": {"model": "bedrock/*"},
                "model_info": {
                    "id": "wildcard-bedrock",
                    "access_groups": ["bedrock-models"],
                },
            }
        ]
    )

    assert (
        can_object_call_model(
            model="anthropic.claude-3-5-sonnet-20240620-v1:0",
            llm_router=router,
            models=["bedrock-models"],
            object_type="key",
        )
        is True
    )

    with pytest.raises(ProxyException):
        can_object_call_model(
            model="bedrockz/anthropic.claude-3-5-sonnet-20240620-v1:0",
            llm_router=router,
            models=["bedrock-models"],
            object_type="key",
        )


def test_can_object_call_model_team_scoped_wildcard_accepts_bare_model_name():
    """
    Same regression as the proxy-wide wildcard, but for a team-scoped deployment
    whose public name is a wildcard: those live in a separate per-team pattern
    index that needed the same `{provider}/{model}` retry.
    """
    from litellm import Router
    from litellm.proxy.auth.auth_checks import can_object_call_model

    router = Router(
        model_list=[
            {
                "model_name": "openai/*_team-a_abc",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {
                    "id": "team-byok-wildcard",
                    "team_id": "team-a",
                    "team_public_model_name": "openai/*",
                    "access_groups": ["team-models"],
                },
            }
        ]
    )

    for model in ("gpt-4o", "openai/gpt-4o"):
        assert (
            can_object_call_model(
                model=model,
                llm_router=router,
                models=["team-models"],
                object_type="team",
                team_id="team-a",
            )
            is True
        )


UNPRICED_UNDERLYING_MODEL = "openai/unpriced-model-lit4984-xyz"


def _router_with_priced_and_unpriced_models() -> "Router":
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": "priced-group",
                "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "sk-test"},
            },
            {
                "model_name": "unpriced-group",
                "litellm_params": {"model": UNPRICED_UNDERLYING_MODEL, "api_key": "sk-test"},
            },
        ]
    )


def test_model_has_no_cost_mapping_priced_model_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping

    router = _router_with_priced_and_unpriced_models()

    assert model_has_no_cost_mapping(model="priced-group", llm_router=router) is False


def test_model_has_no_cost_mapping_unpriced_model_is_true():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping

    router = _router_with_priced_and_unpriced_models()

    assert model_has_no_cost_mapping(model="unpriced-group", llm_router=router) is True


def test_model_has_no_cost_mapping_resolves_model_group_alias():
    """This helper and the zero-cost budget predicate share one explicit-cost check, so the
    alias resolution it depends on has to keep working for both."""
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping
    from litellm.router import Router

    router = Router(
        model_list=[
            {
                "model_name": "priced-group",
                "litellm_params": {"model": "gpt-3.5-turbo", "api_key": "sk-test"},
            },
            {
                "model_name": "unpriced-group",
                "litellm_params": {"model": UNPRICED_UNDERLYING_MODEL, "api_key": "sk-test"},
            },
        ],
        model_group_alias={"priced-alias": "priced-group", "unpriced-alias": "unpriced-group"},
    )

    assert model_has_no_cost_mapping(model="priced-alias", llm_router=router) is False
    assert model_has_no_cost_mapping(model="unpriced-alias", llm_router=router) is True


def _flagged_watsonx_router(model_name: str, model: str) -> "Router":
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": model, "api_key": "k", "use_in_pass_through": True, "project_id": "p-a"},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "model", "route", "request_body"),
    [
        pytest.param(
            "watsonx/*",
            "watsonx/*",
            "/chat/completions",
            {"model": "watsonx/*", "messages": [{"role": "user", "content": "hi"}]},
            id="chat-route-sends-the-wildcard-name",
        ),
        pytest.param(
            "watsonx/*",
            "watsonx/*",
            "/watsonx/ml/v1/text/generation",
            {"model_id": "not-a-model/for-pricing-tests", "project_id": "p-a", "input": "hi"},
            id="watsonx-route-names-a-served-model",
        ),
        pytest.param(
            "internal/*",
            "watsonx/not-a-model-for-pricing-tests",
            "/watsonx/ml/v1/foundation_model_specs",
            {"project_id": "p-a"},
            id="watsonx-route-wildcard-name-serving-one-fixed-model",
        ),
    ],
)
async def test_common_checks_blocks_an_unpriced_wildcard_group_outside_a_watsonx_wildcard_pick(
    monkeypatch, model_name, model, route, request_body
):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)

    with pytest.raises(ProxyException) as exc_info:
        await _run_common_checks(
            model=None, llm_router=_flagged_watsonx_router(model_name, model), route=route, request_body=request_body
        )

    assert exc_info.value.type == ProxyErrorTypes.model_cost_map_missing


@pytest.mark.asyncio
async def test_common_checks_lets_a_watsonx_call_without_model_id_through_an_unpriced_wildcard_deployment(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)

    assert (
        await _run_common_checks(
            model=None,
            llm_router=_flagged_watsonx_router("watsonx/*", "watsonx/*"),
            route="/watsonx/ml/v1/foundation_model_specs",
            request_body={"project_id": "p-a"},
            valid_token=UserAPIKeyAuth(token="test-token", metadata={"allowed_passthrough_routes": ["/watsonx"]}),
        )
        is True
    )


def test_model_has_no_cost_mapping_no_model_or_router_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping

    router = _router_with_priced_and_unpriced_models()

    assert model_has_no_cost_mapping(model=None, llm_router=router) is False
    assert model_has_no_cost_mapping(model="unpriced-group", llm_router=None) is False


@pytest.mark.parametrize(
    "underlying_model",
    [
        "azure/speech/azure-tts",
        "mistral/mistral-ocr-latest",
        "dashscope/qwen-flash",
    ],
)
def test_model_has_no_cost_mapping_non_token_priced_model_is_false(underlying_model):
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping
    from litellm.router import Router

    router = Router(
        model_list=[
            {
                "model_name": "non-token-priced-group",
                "litellm_params": {"model": underlying_model, "api_key": "sk-test"},
            }
        ]
    )

    assert model_has_no_cost_mapping(model="non-token-priced-group", llm_router=router) is False


def test_model_has_no_cost_mapping_non_token_price_from_litellm_params_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping
    from litellm.router import Router

    router = Router(
        model_list=[
            {
                "model_name": "custom-tts",
                "litellm_params": {
                    "model": f"{UNPRICED_UNDERLYING_MODEL}-per-second",
                    "api_key": "sk-test",
                    "input_cost_per_second": 0.0001,
                },
            }
        ]
    )

    assert model_has_no_cost_mapping(model="custom-tts", llm_router=router) is False


@pytest.mark.parametrize("cost_field", ["cost_per_second", "input_cost_per_second", "input_cost_per_token"])
def test_model_has_no_cost_mapping_explicit_zero_price_is_false(cost_field):
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping
    from litellm.router import Router

    router = Router(
        model_list=[
            {
                "model_name": "free-group",
                "litellm_params": {
                    "model": f"{UNPRICED_UNDERLYING_MODEL}-{cost_field}",
                    "api_key": "sk-test",
                    cost_field: 0,
                },
            }
        ]
    )

    assert model_has_no_cost_mapping(model="free-group", llm_router=router) is False


def test_model_has_no_cost_mapping_tiered_pricing_only_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping
    from litellm.router import Router

    router = Router(
        model_list=[
            {
                "model_name": "tiered-group",
                "litellm_params": {
                    "model": f"{UNPRICED_UNDERLYING_MODEL}-tiered",
                    "api_key": "sk-test",
                    "tiered_pricing": [
                        {"range": [0, 128000], "input_cost_per_token": 2e-7, "output_cost_per_token": 6e-7},
                        {"range": [128000, 256000], "input_cost_per_token": 4e-7, "output_cost_per_token": 12e-7},
                    ],
                },
            }
        ]
    )

    assert model_has_no_cost_mapping(model="tiered-group", llm_router=router) is False


async def _run_common_checks(
    model: str | None,
    llm_router: Optional["Router"],
    route: str = "/chat/completions",
    request_body: Mapping[str, object] | None = None,
    valid_token: UserAPIKeyAuth | None = None,
) -> bool:
    from fastapi import Request

    from litellm.proxy.auth.auth_checks import common_checks

    return await common_checks(
        request_body=(
            dict(request_body)
            if request_body is not None
            else {"model": model, "messages": [{"role": "user", "content": "hi"}]}
        ),
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route=route,
        llm_router=llm_router,
        proxy_logging_obj=MagicMock(),
        valid_token=valid_token or UserAPIKeyAuth(token="test-token"),
        request=MagicMock(spec=Request),
    )


async def _common_checks_for_customer_model(
    *,
    model: str,
    customer_models: list[str],
    request_overrides: Mapping[str, object] | None = None,
    team_model_aliases: dict[str, str] | None = None,
    key_model_aliases: dict[str, str] | None = None,
    team_id: str | None = None,
    llm_router: "Router | None" = None,
) -> bool:
    from litellm.proxy.auth.auth_checks import common_checks

    return await common_checks(
        request_body={
            "model": model,
            "messages": [{"role": "user", "content": "hi"}],
            **(request_overrides or {}),
        },
        team_object=None,
        user_object=None,
        end_user_object=LiteLLM_EndUserTable(user_id="customer-1", blocked=False, models=customer_models),
        global_proxy_spend=None,
        general_settings={},
        route="/chat/completions",
        llm_router=llm_router,
        proxy_logging_obj=MagicMock(),
        valid_token=UserAPIKeyAuth(
            token="test-token",
            team_id=team_id,
            team_model_aliases=team_model_aliases,
            aliases=key_model_aliases or {},
        ),
        request=MagicMock(spec=Request),
        skip_budget_checks=True,
    )


@pytest.mark.asyncio
async def test_common_checks_allows_model_in_customer_allowlist() -> None:
    assert await _common_checks_for_customer_model(model="A", customer_models=["A"]) is True


@pytest.mark.asyncio
async def test_common_checks_denies_model_outside_customer_allowlist() -> None:
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks_for_customer_model(model="B", customer_models=["A"])

    assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied


@pytest.mark.asyncio
async def test_common_checks_denies_request_fallback_outside_customer_allowlist() -> None:
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks_for_customer_model(
            model="A",
            customer_models=["A"],
            request_overrides={"fallbacks": ["B"]},
        )

    assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied


@pytest.mark.asyncio
async def test_common_checks_allows_model_with_empty_customer_allowlist() -> None:
    assert await _common_checks_for_customer_model(model="B", customer_models=[]) is True


@pytest.mark.asyncio
async def test_common_checks_matches_team_alias_target_against_customer_allowlist() -> None:
    team_model_aliases: Final = {"fast": "m1", "slow": "gpt-4o"}

    for customer_models in (["m1"], ["fast"]):
        assert (
            await _common_checks_for_customer_model(
                model="fast", customer_models=customer_models, team_model_aliases=team_model_aliases
            )
            is True
        )
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks_for_customer_model(
            model="slow", customer_models=["m1"], team_model_aliases=team_model_aliases
        )

    assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied
    with pytest.raises(ModelAccessDeniedProxyException):
        await _common_checks_for_customer_model(
            model="m1", customer_models=["fast"], team_model_aliases=team_model_aliases
        )


@pytest.mark.asyncio
async def test_common_checks_prefers_team_alias_over_same_named_key_alias_for_customer() -> None:
    team_model_aliases: Final = {"fast": "m1"}
    key_model_aliases: Final = {"fast": "m2"}

    for customer_models in (["fast"], ["m1"]):
        assert (
            await _common_checks_for_customer_model(
                model="fast",
                customer_models=customer_models,
                team_model_aliases=team_model_aliases,
                key_model_aliases=key_model_aliases,
            )
            is True
        )
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks_for_customer_model(
            model="fast",
            customer_models=["m2"],
            team_model_aliases=team_model_aliases,
            key_model_aliases=key_model_aliases,
        )

    assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied


@pytest.mark.asyncio
async def test_common_checks_applies_key_alias_for_customer_when_team_alias_target_is_deleted() -> None:
    from litellm import Router

    llm_router: Final = Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-api-key"}}
            for name in ("m1", "m2")
        ]
    )
    team_model_aliases: Final = {"fast": "model_name_team-1_deleted"}
    key_model_aliases: Final = {"fast": "m2"}

    assert (
        await _common_checks_for_customer_model(
            model="fast",
            customer_models=["m2"],
            team_model_aliases=team_model_aliases,
            key_model_aliases=key_model_aliases,
            team_id="team-1",
            llm_router=llm_router,
        )
        is True
    )
    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks_for_customer_model(
            model="fast",
            customer_models=["fast"],
            team_model_aliases=team_model_aliases,
            key_model_aliases=key_model_aliases,
            team_id="team-1",
            llm_router=llm_router,
        )

    assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied


@pytest.mark.parametrize(
    ("model", "customer_models", "denied"),
    (
        ("A", ["A"], False),
        ("B", ["A"], True),
        ("B", [], False),
    ),
)
@pytest.mark.asyncio
async def test_can_key_call_resolved_model_checks_customer_allowlist(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    customer_models: list[str],
    denied: bool,
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    customer_lookup: Final = AsyncMock(
        return_value=LiteLLM_EndUserTable(user_id="customer-1", blocked=False, models=customer_models)
    )
    monkeypatch.setattr(auth_checks, "get_end_user_object", customer_lookup)
    valid_token: Final = UserAPIKeyAuth(end_user_id="customer-1", models=[])

    if denied:
        with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
            await auth_checks.can_key_call_resolved_model(
                model=model,
                llm_model_list=None,
                valid_token=valid_token,
                llm_router=None,
            )
        assert exc_info.value.type == ProxyErrorTypes.customer_model_access_denied
    else:
        await auth_checks.can_key_call_resolved_model(
            model=model,
            llm_model_list=None,
            valid_token=valid_token,
            llm_router=None,
        )

    customer_lookup.assert_awaited_once()


@pytest.mark.asyncio
async def test_can_key_call_resolved_model_skips_customer_lookup_without_customer_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth import auth_checks

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    customer_lookup: Final = AsyncMock()
    monkeypatch.setattr(auth_checks, "get_end_user_object", customer_lookup)

    await auth_checks.can_key_call_resolved_model(
        model="B",
        llm_model_list=None,
        valid_token=UserAPIKeyAuth(models=[]),
        llm_router=None,
    )

    customer_lookup.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/chat/completions", "/queue/chat/completions"])
async def test_common_checks_blocks_unpriced_model_when_enabled(monkeypatch, route):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = _router_with_priced_and_unpriced_models()

    with pytest.raises(ProxyException) as exc_info:
        await _run_common_checks(model="unpriced-group", llm_router=router, route=route)

    assert exc_info.value.code == "403"
    assert exc_info.value.type == ProxyErrorTypes.model_cost_map_missing
    assert exc_info.value.param == "model"
    assert "unpriced-group" in exc_info.value.message
    assert "pricing" in exc_info.value.message.lower()


@pytest.mark.asyncio
async def test_common_checks_allows_unpriced_model_when_disabled(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", False)
    router = _router_with_priced_and_unpriced_models()

    result = await _run_common_checks(model="unpriced-group", llm_router=router)

    assert result is True


@pytest.mark.asyncio
async def test_common_checks_allows_priced_model_when_enabled(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = _router_with_priced_and_unpriced_models()

    result = await _run_common_checks(model="priced-group", llm_router=router)

    assert result is True


@pytest.mark.asyncio
async def test_common_checks_ignores_non_llm_route_when_enabled(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = _router_with_priced_and_unpriced_models()

    result = await _run_common_checks(model="unpriced-group", llm_router=router, route="/model/new")

    assert result is True


@pytest.mark.asyncio
async def test_common_checks_blocks_alias_resolving_to_unpriced_model(monkeypatch):
    from litellm.router import Router

    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = Router(
        model_list=[
            {
                "model_name": "billed-underlying-group",
                "litellm_params": {"model": UNPRICED_UNDERLYING_MODEL, "api_key": "sk-test"},
            }
        ],
        model_group_alias={"public-alias": "billed-underlying-group"},
    )

    with pytest.raises(ProxyException) as exc_info:
        await _run_common_checks(model="public-alias", llm_router=router)

    assert exc_info.value.code == "403"
    assert exc_info.value.type == ProxyErrorTypes.model_cost_map_missing
    assert "public-alias" in exc_info.value.message


@pytest.mark.asyncio
async def test_common_checks_blocks_comma_separated_request_carrying_an_unpriced_model(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = _router_with_priced_and_unpriced_models()

    with pytest.raises(ProxyException) as exc_info:
        await _run_common_checks(model="priced-group,unpriced-group", llm_router=router)

    assert exc_info.value.code == "403"
    assert exc_info.value.type == ProxyErrorTypes.model_cost_map_missing
    assert "'unpriced-group'" in exc_info.value.message
    assert "'priced-group'" not in exc_info.value.message


@pytest.mark.asyncio
async def test_common_checks_allows_comma_separated_request_when_every_model_is_priced(monkeypatch):
    monkeypatch.setattr(litellm, "block_requests_for_models_without_pricing", True)
    router = _router_with_priced_and_unpriced_models()

    result = await _run_common_checks(model="priced-group,priced-group", llm_router=router)

    assert result is True


def _router_with_a_group_priced_through_model_info() -> "Router":
    from litellm.router import Router

    return Router(
        model_list=[
            {
                "model_name": "model-info-priced-group",
                "litellm_params": {"model": f"{UNPRICED_UNDERLYING_MODEL}-model-info", "api_key": "sk-test"},
                "model_info": {"input_cost_per_token": 0, "output_cost_per_token": 0},
            }
        ],
        model_group_alias={"model-info-priced-alias": "model-info-priced-group"},
    )


def test_model_has_no_cost_mapping_group_priced_through_model_info_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping

    router = _router_with_a_group_priced_through_model_info()

    assert model_has_no_cost_mapping(model="model-info-priced-group", llm_router=router) is False


def test_model_has_no_cost_mapping_alias_to_a_group_priced_through_model_info_is_false():
    from litellm.proxy.auth.auth_checks import model_has_no_cost_mapping

    router = _router_with_a_group_priced_through_model_info()

    assert model_has_no_cost_mapping(model="model-info-priced-alias", llm_router=router) is False


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_sets_the_spend_counter_and_clears_both_membership_cache_keys():
    """A team-member budget reset (new_spend passed) must SET the spend counter to the reset
    value, clear its DB-floor marker, AND invalidate both independently-keyed membership caches
    (user_api_key_auth.py's admission check writes one key format, budget_reservation.py and
    auth_checks.py's own get_team_membership() write the other) or a stale read keeps 429ing
    after the reset. Asserted against real cache reads, not mock call args, so a change that
    keeps the call but drops its effect still fails."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    real_cache = UserApiKeyCache()
    membership: Final = AuthObject.team_membership(team_id="team-1", user_id="user-1")
    reservation: Final = AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1")
    await real_cache.async_set_cache(key=membership, value="stale-membership")
    await real_cache.async_set_cache(key=reservation, value="stale-membership")

    real_spend_counter_cache = DualCache()
    real_spend_counter_cache.in_memory_cache.set_cache(
        key="spend_db_floor:spend:team_member:user-1:team-1", value=999.0
    )
    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:user-1:team-1", 999.0)

    with (
        patch(  # test-quality-ok: injects a real DualCache for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_cache", real_spend_counter_cache
        ),
        patch(  # test-quality-ok: injects a real store for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store
        ),
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=real_cache,
            new_spend=0.0,
        )

    assert await real_cache.async_get_cache(key=membership) is None
    assert await real_cache.async_get_cache(key=reservation) is None
    assert real_spend_counter_store.get_local("spend:team_member:user-1:team-1") == 0.0
    assert (
        real_spend_counter_cache.in_memory_cache.get_cache(key="spend_db_floor:spend:team_member:user-1:team-1") == 0.0
    ), "the DB-floor marker kept the pre-reset value; a stale-floor read can raise the counter right back up"


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_leaves_the_live_spend_counter_alone_without_new_spend():
    """team_member_update only changes the budget cap, not the tracked spend, so it calls
    invalidate_team_member_spend_state with no new_spend. Deleting the live spend counter in that
    case would force the next read to reseed from the DB's own spend column, which lags the live
    counter via periodic batch writes, briefly UNDER-enforcing the raised cap against a spend
    value lower than what was actually tracked (regression: PR #37971 Bugbot finding)."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    real_cache = UserApiKeyCache()
    membership: Final = AuthObject.team_membership(team_id="team-1", user_id="user-1")
    await real_cache.async_set_cache(key=membership, value="stale-membership")

    real_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    real_spend_counter_store.set_local("spend:team_member:user-1:team-1", 999.0)

    with patch(  # test-quality-ok: injects a real store for the module global, not a behavior mock
        "litellm.proxy.proxy_server.spend_counter_store", real_spend_counter_store
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=real_cache,
        )

    assert await real_cache.async_get_cache(key=membership) is None
    assert real_spend_counter_store.get_local("spend:team_member:user-1:team-1") == 999.0


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_sets_new_spend_instead_of_deleting():
    """/key/{key}/reset_spend SETs its counter to the reset value rather than deleting it, so a
    worker's next read reflects it directly instead of falling back through a DB reseed. A reset
    caller passing new_spend must match that precedent, not merely delete the counter."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    real_cache = UserApiKeyCache()
    spend = FakeSpendCounters()

    with patch(  # test-quality-ok: injects a store over a fake handle for the module global
        "litellm.proxy.proxy_server.spend_counter_store", spend.store()
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=real_cache,
            new_spend=2.5,
        )

    assert spend.memory == {"spend:team_member:user-1:team-1": 2.5}
    assert spend.commands == ["SET spend:team_member:user-1:team-1 2.5 60"]


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_deletes_redis_counter_when_set_fails():  # test-quality-ok: only observable effect is the fallback call on the same fake client
    """Redis reads take priority over the local in-memory copy (get_current_spend reads Redis
    first), so a failed Redis SET would otherwise leave the OLD pre-reset value authoritative
    for every worker even though the reset reported success. On a failed SET, the stale Redis
    entry must be deleted instead, so the next read clean-misses and reseeds from the DB."""
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    real_cache = UserApiKeyCache()
    spend = FakeSpendCounters(redis={"spend:team_member:user-1:team-1": 9.0}, failing=frozenset({"set"}))

    with patch(  # test-quality-ok: injects a store over a fake handle for the module global
        "litellm.proxy.proxy_server.spend_counter_store", spend.store()
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=real_cache,
            new_spend=2.5,
        )

    assert spend.commands == ["DEL spend:team_member:user-1:team-1"]
    assert spend.redis == {}
    assert spend.memory == {"spend:team_member:user-1:team-1": 2.5}


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_raises_503_when_both_redis_writes_fail():
    """If the Redis SET fails AND the fallback DELETE fails, the stale pre-reset counter is still
    authoritative in Redis for every worker. Reporting success would silently keep 429ing the
    member, so the reset must surface a 503 instead (regression: PR #37971 Greptile finding)."""
    from fastapi import HTTPException

    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    real_cache = UserApiKeyCache()
    spend = FakeSpendCounters(failing=frozenset({"set", "delete"}))

    with (
        patch(  # test-quality-ok: injects a store over a fake handle for the module global
            "litellm.proxy.proxy_server.spend_counter_store", spend.store()
        ),
        pytest.raises(HTTPException) as exc_info,
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=real_cache,
            new_spend=2.5,
        )

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_broadcasts_the_spend_counter_to_remote_workers(
    monkeypatch: pytest.MonkeyPatch,
):
    """The test above only proves the handling worker's own spend counter is
    cleared. A remote worker's spend counter is a separate cache; if the reset
    never reaches it, that worker keeps enforcing the pre-reset spend the moment
    its own Redis read for the counter fails and it falls back to its own
    (now-stale) in-memory copy. Drives every message published onto the
    invalidation channel through a peer worker, rather than asserting on the
    publish call args."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.cache_invalidation import PythonCaches
    from tests.unit.redis.stores.cache_invalidation_double import Worker, channel

    remote_spend_counter_in_memory_cache = InMemoryCache()
    remote_spend_counter_in_memory_cache.set_cache("spend_db_floor:spend:team_member:user-1:team-1", 999.0)
    invalidation, fake = channel(
        Worker(UserApiKeyCache(), PythonCaches(copies=(remote_spend_counter_in_memory_cache,)))
    )
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", invalidation)

    with (
        patch(  # test-quality-ok: injects a real DualCache for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_cache", DualCache()
        ),
        patch(  # test-quality-ok: injects a real store for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_store", SpendCounterStore(connect(None).spend_counters())
        ),
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=UserApiKeyCache(),
            new_spend=0.0,
        )

    assert fake.published == [
        ("spend:team_member:user-1:team-1", 0.0, 60),
        ("spend_db_floor:spend:team_member:user-1:team-1", 0.0, 5),
        (AuthObject.team_membership(team_id="team-1", user_id="user-1").key, None, None),
        (AuthObject.team_membership_reservation(user_id="user-1", team_id="team-1").key, None, None),
    ]
    assert remote_spend_counter_in_memory_cache.get_cache("spend_db_floor:spend:team_member:user-1:team-1") == 0.0, (
        "the DB-floor marker was not broadcast; a remote worker can re-raise the counter off its stale floor"
    )


@pytest.mark.asyncio
async def test_invalidate_team_member_spend_state_self_delivered_broadcast_does_not_erase_the_reset(
    monkeypatch: pytest.MonkeyPatch,
):
    """The handling worker subscribes to the same invalidation channel it publishes on, so it
    receives its own reset message. A delete-style broadcast would erase the post-reset counter
    and floor marker the handler just wrote, reopening the stale-floor race the reset closed
    (regression: PR #37971 Greptile finding). The broadcast carries the reset value as a SET, so
    applying the self-delivered message must leave both keys at the post-reset value."""
    from litellm.caching.dual_cache import DualCache
    from litellm.proxy import proxy_server
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.redis.stores.cache_invalidation import PythonCaches
    from tests.unit.redis.stores.cache_invalidation_double import Worker, channel

    local_spend_counter_cache = DualCache()
    local_spend_counter_store = SpendCounterStore(connect(None).spend_counters())
    local_user_api_key_cache = UserApiKeyCache()
    invalidation, _ = channel(
        Worker(local_user_api_key_cache, PythonCaches(copies=(local_spend_counter_cache.in_memory_cache,)))
    )
    monkeypatch.setattr(proxy_server.proxy_config, "cache_invalidation", invalidation)

    with (
        patch(  # test-quality-ok: injects a real DualCache for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_cache", local_spend_counter_cache
        ),
        patch(  # test-quality-ok: injects a real store for the module global, not a behavior mock
            "litellm.proxy.proxy_server.spend_counter_store", local_spend_counter_store
        ),
    ):
        await invalidate_team_member_spend_state(
            user_id="user-1",
            team_id="team-1",
            user_api_key_cache=local_user_api_key_cache,
            new_spend=0.0,
        )

    assert local_spend_counter_store.get_local("spend:team_member:user-1:team-1") == 0.0, (
        "the handler's self-delivered broadcast erased the post-reset spend counter"
    )
    assert (
        local_spend_counter_cache.in_memory_cache.get_cache("spend_db_floor:spend:team_member:user-1:team-1") == 0.0
    ), "the handler's self-delivered broadcast erased the post-reset floor marker, reopening the stale-floor race"


@pytest.mark.asyncio
async def test_delete_cache_key_object_is_best_effort_when_the_cache_backend_fails(caplog):
    """
    LIT-5898: `_delete_cache_key_object` must not propagate a cache-backend error.

    Every caller runs it after its own write has committed, so a raise here turned a persisted
    `/key/update` into `400 Authentication Error` (and `/key/block`, `/key/regenerate` into 500s)
    for operators whose Redis ACL denies `DEL` on LiteLLM's unprefixed token-hash keys. The
    in-memory entry is already dropped by then, so raising never made the cache less stale.
    """
    import logging
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy.auth.auth_checks import delete_cache_key_object

    hashed_token = "a" * 64
    caplog.set_level(logging.WARNING, logger="LiteLLM Proxy")

    token_object: Final = AuthObject.virtual_key(hashed_token)
    resource_key: Final = AuthObject.customer_app_key_resource(hashed_token)
    failing_cache: Final = UserApiKeyCache()
    failing_cache.set_cache(key=token_object, value=UserAPIKeyAuth(token=hashed_token))
    failing_cache.set_cache(key=resource_key, value={"team_id": "team-1"})
    failing_logging_obj = MagicMock()
    failing_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock(
        side_effect=Exception("No permissions to access a key")
    )

    await delete_cache_key_object(
        hashed_token=hashed_token,
        user_api_key_cache=failing_cache,
        proxy_logging_obj=failing_logging_obj,
    )

    assert failing_cache.get_cache(key=token_object) is None
    assert failing_cache.get_cache(key=resource_key) is None
    failing_logging_obj.internal_usage_cache.dual_cache.async_delete_cache.assert_awaited_once_with(key=hashed_token)
    assert any("Failed to invalidate cached key entry" in record.getMessage() for record in caplog.records), (
        "a swallowed cache-eviction failure must still be logged, or a stale auth entry goes unnoticed"
    )

    caplog.clear()
    healthy_cache: Final = UserApiKeyCache()
    healthy_cache.set_cache(key=token_object, value=UserAPIKeyAuth(token=hashed_token))
    healthy_cache.set_cache(key=resource_key, value={"team_id": "team-1"})
    healthy_logging_obj = MagicMock()
    healthy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache = AsyncMock()

    await delete_cache_key_object(
        hashed_token=hashed_token,
        user_api_key_cache=healthy_cache,
        proxy_logging_obj=healthy_logging_obj,
    )

    assert healthy_cache.get_cache(key=token_object) is None
    assert healthy_cache.get_cache(key=resource_key) is None
    healthy_logging_obj.internal_usage_cache.dual_cache.async_delete_cache.assert_awaited_once_with(key=hashed_token)
    assert caplog.records == [], "a healthy eviction must stay silent, and must still reach both caches"


# ---------------------------------------------------------------------------
# Budget-exceeded error text must not carry a raw virtual key (LIT-5909)
# ---------------------------------------------------------------------------


class _BudgetAlertRecorder:
    async def budget_alerts(self, type, user_info):
        return None


async def _run_key_budget_check(key_name: str) -> str:
    """Drive the over-budget key path and return the raised message."""
    valid_token = UserAPIKeyAuth(
        token="hashed-token",
        key_name=key_name,
        key_alias="prod-key",
        spend=10.0,
        max_budget=1.0,
    )
    with pytest.raises(litellm.BudgetExceededError, match="Budget has been exceeded") as exc_info:
        await virtual_key_max_budget_check(
            valid_token=valid_token,
            proxy_logging_obj=_BudgetAlertRecorder(),
        )
    await asyncio.sleep(0)
    return exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_name",
    [
        "sk-mx5ous1o9Iezz5fj3pkLuA",
        "my-company-key-2026",
        "sk-...5LuA-but-longer",
        # /key/generate takes a custom key ending in an escape sequence, and this
        # message reaches a terminal and a log viewer
        "sk-...\x1b[2J",
        "sk-...a\x9bm",
    ],
)
async def test_key_budget_error_does_not_carry_a_raw_key_name(key_name):
    """key_name is written masked, but the column has no enforced shape (a direct DB
    write bypasses abbreviate_api_key) and this message is returned to the caller."""
    message = await _run_key_budget_check(key_name)
    assert key_name not in message
    assert "Key=prod-key Current cost" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("key_name", ["sk-...5LuA", "sk-...", "sk-...ke.!", "sk-...café"])
async def test_key_budget_error_keeps_the_masked_key_name(key_name):
    """The masked form is the whole point of naming the key, so it must survive.

    abbreviate_api_key takes the last four characters of the key verbatim, and a
    custom key may end in punctuation or a non-ASCII character, so those masked
    names are just as valid as the alphanumeric ones."""
    message = await _run_key_budget_check(key_name)
    assert f"Key=prod-key ({key_name}) Current cost" in message


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["team", "key"])
async def test_access_group_model_fallback_uses_the_injected_database(
    channel: str, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.models.access_group import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import can_key_call_model, can_team_access_model
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    group: Final = LiteLLM_AccessGroupTable(
        access_group_id="group-a", access_group_name="allowed-models", access_model_names=["allowed"]
    )
    rust_auth_stores.access_group.seed("group-a", group)
    client: Final = MagicMock()
    with (
        patch(
            "litellm.proxy.proxy_server.prisma_client", None
        ),  # test-quality-ok: [TQ008] prove reads stay on the injected connection
        patch(
            "litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache()
        ),  # test-quality-ok: [TQ008] isolate the process cache
    ):
        if channel == "team":
            assert (
                await can_team_access_model(
                    model="allowed",
                    team_object=LiteLLM_TeamTable(team_id="team-a", models=["other"], access_group_ids=["group-a"]),
                    llm_router=None,
                    prisma_client=client,
                )
                is True
            )
        else:
            assert (
                await can_key_call_model(
                    model="allowed",
                    llm_model_list=None,
                    valid_token=UserAPIKeyAuth(models=["other"], access_group_ids=["group-a"]),
                    llm_router=None,
                    prisma_client=client,
                )
                is True
            )
    assert rust_auth_stores.access_group.lookups == [("group-a", False)]


def test_route_skips_budget_checks_marks_only_spend_free_routes() -> None:
    assert route_skips_budget_checks(route="/v1/models") is True
    assert route_skips_budget_checks(route="/spend/logs") is True
    assert route_skips_budget_checks(route="/utils/model_info") is True
    assert RouteChecks.is_llm_api_route(route="/utils/model_info") is True
    assert route_skips_budget_checks(route="/health") is False
    assert route_skips_budget_checks(route="/v1/chat/completions") is False
    assert route_skips_budget_checks(route="/queue/chat/completions") is False


@pytest.mark.parametrize(
    "route, request_body, model, expected",
    [
        ("/v1/models", None, None, True),
        ("/v1/models", None, "paid", True),
        ("/v1/chat/completions", None, None, False),
        ("/v1/chat/completions", None, "free", True),
        ("/v1/chat/completions", None, "paid", False),
        ("/mcp", {"method": "tools/list"}, "paid", True),
        ("/mcp", {"method": "tools/call"}, "paid", True),
        ("/mcp", None, "paid", False),
        ("/mcp/tools/call", {"method": "initialize"}, "paid", True),
        ("/health/services", None, "paid", False),
    ],
)
def test_request_skips_budget_checks_for_non_spending_requests(
    route: str, request_body: Mapping[str, object] | None, model: str | None, expected: bool
) -> None:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "free",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "input_cost_per_token": 0,
                    "output_cost_per_token": 0,
                },
            },
            {
                "model_name": "paid",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "input_cost_per_token": 1,
                    "output_cost_per_token": 1,
                },
            },
        ]
    )
    assert (
        request_skips_budget_checks(route=route, model=model, llm_router=router, request_body=request_body) is expected
    )


@pytest.mark.parametrize(
    "route, http_method, expected",
    [
        ("/v1/videos/video_abc", "GET", True),
        ("/videos/video_abc", "GET", True),
        ("/v1/videos/video_abc/content", "GET", True),
        ("/videos/video_abc/content", "GET", True),
        ("/v1/videos/video_abc", "POST", False),
        ("/v1/videos/video_abc/content", None, False),
        ("/v1/videos", "GET", False),
        ("/v1/videos", "POST", False),
        ("/v1/videos/video_abc/remix", "POST", False),
        ("/v1/videos/edits", "POST", False),
        ("/v1/videos/video_abc/remix", "GET", False),
        ("/v1/chat/completions", "GET", False),
    ],
)
def test_request_skips_budget_checks_only_for_paid_video_retrieval(
    route: str, http_method: str | None, expected: bool, free_and_paid_router: litellm.Router
) -> None:
    assert (
        request_skips_budget_checks(
            route=route, model="paid-model", llm_router=free_and_paid_router, http_method=http_method
        )
        is expected
    )


def _agent_model_ceiling_resolver(
    models: frozenset[str] | None,
) -> tuple[CeilingResolver, list[str]]:
    """Resolver that records the agent ids it was asked about and answers with a fixed model
    ceiling, or None when the agent has no access groups attached."""
    asked: Final[list[str]] = []

    async def resolve(agent_id: str) -> AgentAccessGroupCeiling | None:
        asked.append(agent_id)
        if models is None:
            return None
        return AgentAccessGroupCeiling(
            access_group_ids=("ag-1",), models=models, mcp_server_ids=frozenset(), agent_ids=frozenset()
        )

    return resolve, asked


@pytest.mark.asyncio
async def test_agent_access_groups_cap_models_even_when_key_allows_them():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=["gpt-5", "claude-sonnet"])
    resolve, asked = _agent_model_ceiling_resolver(frozenset({"gpt-5"}))

    assert await _check_agent_access_group_model_access("gpt-5", agent_key, None, resolve) is True

    with pytest.raises(ProxyException) as exc_info:
        await _check_agent_access_group_model_access("claude-sonnet", agent_key, None, resolve)

    assert exc_info.value.type == ProxyErrorTypes.agent_model_access_denied
    assert exc_info.value.code == str(status.HTTP_403_FORBIDDEN)
    assert asked == ["agent-1", "agent-1"]


@pytest.mark.asyncio
async def test_agent_access_group_ceiling_admits_the_key_alias_target():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=["gpt-5"])
    agent_key.aliases = {"fast": "gpt-5"}
    resolve, asked = _agent_model_ceiling_resolver(frozenset({"gpt-5"}))

    assert await _check_agent_access_group_model_access("fast", agent_key, None, resolve) is True
    assert asked == ["agent-1"]


@pytest.mark.asyncio
async def test_agent_access_group_ceiling_checks_the_team_alias_target():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", team_id="team-1", models=["gpt-5"])
    agent_key.team_model_aliases = {"foo": "gpt-5"}
    resolve, asked = _agent_model_ceiling_resolver(frozenset({"gpt-5"}))

    assert await _check_agent_access_group_model_access("foo", agent_key, None, resolve) is True
    assert asked == ["agent-1"]


@pytest.mark.asyncio
async def test_agent_access_group_ceiling_denies_a_team_alias_outside_the_ceiling():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", team_id="team-1", models=["gpt-5"])
    agent_key.team_model_aliases = {"foo": "claude-sonnet-4-5"}
    resolve, _ = _agent_model_ceiling_resolver(frozenset({"gpt-5"}))

    with pytest.raises(ModelAccessDeniedProxyException) as exc:
        await _check_agent_access_group_model_access("foo", agent_key, None, resolve)
    assert exc.value.type == ProxyErrorTypes.agent_model_access_denied


@pytest.mark.asyncio
async def test_agent_access_group_ceiling_keeps_the_name_for_a_deleted_team_deployment():
    from litellm.router import Router

    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", team_id="team-1", models=["foo"])
    agent_key.team_model_aliases = {"foo": "model_name_team-1_deadbeef"}
    router: Final = Router(model_list=[])
    resolve, asked = _agent_model_ceiling_resolver(frozenset({"foo"}))

    assert await _check_agent_access_group_model_access("foo", agent_key, router, resolve) is True
    assert asked == ["agent-1"]


@pytest.mark.asyncio
async def test_agent_access_groups_naming_no_model_deny_every_model():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=[])
    resolve, _ = _agent_model_ceiling_resolver(frozenset())

    with pytest.raises(ProxyException) as exc_info:
        await _check_agent_access_group_model_access("gpt-5", agent_key, None, resolve)

    assert exc_info.value.type == ProxyErrorTypes.agent_model_access_denied


@pytest.mark.asyncio
async def test_agent_model_grants_names_every_model_the_agents_access_groups_allow():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=[])
    resolve, asked = _agent_model_ceiling_resolver(frozenset({"gpt-5", "openai/gpt-5.6"}))

    assert await agent_model_grants(agent_key, resolve) == frozenset({"gpt-5", "openai/gpt-5.6"})
    assert asked == ["agent-1"]


@pytest.mark.asyncio
async def test_agent_without_access_groups_adds_no_model_ceiling():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=["gpt-5", "claude-sonnet"])
    resolve, asked = _agent_model_ceiling_resolver(None)

    assert await _check_agent_access_group_model_access("gpt-5", agent_key, None, resolve) is True
    assert await _check_agent_access_group_model_access("claude-sonnet", agent_key, None, resolve) is True
    assert asked == ["agent-1", "agent-1"]


@pytest.mark.asyncio
async def test_key_without_agent_never_consults_agent_access_groups():
    plain_key: Final = UserAPIKeyAuth(token="plain-token", models=["gpt-5"])
    resolve, asked = _agent_model_ceiling_resolver(frozenset())

    assert await _check_agent_access_group_model_access("gpt-5", plain_key, None, resolve) is True
    assert asked == []


@pytest.mark.asyncio
async def test_team_member_budget_check_temp_budget_increase_extends_cap(rust_auth_stores: RustAuthStores):
    """Spend above max_budget but below max_budget + active temp increase
    must not raise; once the increase expires the same spend must raise."""
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    team_object = LiteLLM_TeamTable(team_id="test-team", metadata={})
    user_object = LiteLLM_UserTable(user_id="test-user")
    valid_token = UserAPIKeyAuth(
        token="test-token",
        user_id="test-user",
        team_id="test-team",
    )

    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-1",
        litellm_budget_table=LiteLLM_BudgetTable(
            max_budget=100.0,
            temp_budget_increase=100.0,
            temp_budget_expiry=datetime.now(timezone.utc) + timedelta(hours=1),
        ),
    )

    proxy_logging_obj = ProxyLogging(user_api_key_cache=None)

    prisma_client = MagicMock()
    _rust_stores_over_prisma(rust_auth_stores, prisma_client)
    prisma_client.db.litellm_budgettable.find_unique = AsyncMock(return_value=None)

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        if counter_key == "spend:team_member:test-user:test-team":
            return 150.0
        return fallback_spend

    with (
        patch(
            "litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend
        ),  # test-quality-ok: [TQ008] no seam on the cross-pod spend counter
        patch(  # test-quality-ok: [TQ008] isolates the check from the DB fetch
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        await _check_team_member_budget(
            team_object=team_object,
            user_object=user_object,
            valid_token=valid_token,
            prisma_client=prisma_client,
            user_api_key_cache=UserApiKeyCache(),
            proxy_logging_obj=proxy_logging_obj,
        )

    expired_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=0.0,
        budget_id="budget-1",
        litellm_budget_table=LiteLLM_BudgetTable(
            max_budget=100.0,
            temp_budget_increase=100.0,
            temp_budget_expiry=datetime.now(timezone.utc) - timedelta(hours=1),
        ),
    )
    with (
        patch(
            "litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend
        ),  # test-quality-ok: [TQ008] no seam on the cross-pod spend counter
        patch(  # test-quality-ok: [TQ008] isolates the check from the DB fetch
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=expired_membership,
        ),
    ):
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=user_object,
                valid_token=valid_token,
                prisma_client=prisma_client,
                user_api_key_cache=UserApiKeyCache(),
                proxy_logging_obj=proxy_logging_obj,
            )
    assert exc_info.value.current_cost == 150.0
    assert exc_info.value.max_budget == 100.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_cap, expiry_offset, spend, expected_cap",
    [
        (0.4, timedelta(hours=1), 1.0, None),
        (0.4, timedelta(hours=-1), 1.0, 0.4),
        (0.0, timedelta(hours=1), 0.5, None),
        (0.0, timedelta(hours=1), 1.0, 1.0),
        (0.0, timedelta(hours=-1), 0.0, 0.0),
    ],
)
async def test_team_member_budget_check_adds_temp_increase_to_live_team_default(
    default_cap: float, expiry_offset: timedelta, spend: float, expected_cap: float | None
):
    """A member row that carries only the temporary pair inherits the team default
    cap live: the increase is added to it while active, the default alone applies
    once it expires, and under a zero default the increase alone is the cap."""
    from litellm.proxy._types import LiteLLM_TeamMembership
    from litellm.proxy.utils import ProxyLogging

    cache = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team_member_default_budget("default-budget-1"),
        value=LiteLLM_BudgetTable(budget_id="default-budget-1", max_budget=default_cap),
    )
    team_object = LiteLLM_TeamTable(team_id="test-team", metadata={"team_member_budget_id": "default-budget-1"})
    valid_token = UserAPIKeyAuth(token="test-token", user_id="test-user", team_id="test-team")
    team_membership = LiteLLM_TeamMembership(
        user_id="test-user",
        team_id="test-team",
        spend=spend,
        budget_id="budget-1",
        litellm_budget_table=LiteLLM_BudgetTable(
            max_budget=None,
            temp_budget_increase=1.0,
            temp_budget_expiry=datetime.now(timezone.utc) + expiry_offset,
        ),
    )

    async def mock_get_current_spend(counter_key, fallback_spend, max_budget=None, **kwargs):
        return fallback_spend

    with (
        patch(
            "litellm.proxy.proxy_server.get_current_spend", mock_get_current_spend
        ),  # test-quality-ok: [TQ008] no seam on the cross-pod spend counter
        patch(  # test-quality-ok: [TQ008] isolates the check from the DB fetch
            "litellm.proxy.auth.auth_checks.get_team_membership",
            new_callable=AsyncMock,
            return_value=team_membership,
        ),
    ):
        if expected_cap is None:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=LiteLLM_UserTable(user_id="test-user"),
                valid_token=valid_token,
                prisma_client=MagicMock(),
                user_api_key_cache=cache,
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
            )
            return
        with pytest.raises(litellm.BudgetExceededError) as exc_info:
            await _check_team_member_budget(
                team_object=team_object,
                user_object=LiteLLM_UserTable(user_id="test-user"),
                valid_token=valid_token,
                prisma_client=MagicMock(),
                user_api_key_cache=cache,
                proxy_logging_obj=ProxyLogging(user_api_key_cache=None),
            )
    assert exc_info.value.max_budget == expected_cap


def _agent_key_acting_for(user_id: str | None, team_id: str | None) -> UserAPIKeyAuth:
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=["gpt-5", "claude-sonnet"])
    agent_key.agent_caller = AgentCaller(user_id=user_id, team_id=team_id)
    return agent_key


def _caller_loaders(
    team: LiteLLM_TeamTable | None,
    user: LiteLLM_UserTable | None,
) -> tuple[CallerTeamLoader, CallerUserLoader, list[str]]:
    """Loaders that hand back fixed caller rows and record the agent_caller they were asked about."""
    asked: Final[list[str]] = []

    async def load_team(valid_token: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
        asked.append(f"team:{valid_token.agent_caller.team_id if valid_token.agent_caller else None}")
        return team

    async def load_user(valid_token: UserAPIKeyAuth) -> LiteLLM_UserTable | None:
        asked.append(f"user:{valid_token.agent_caller.user_id if valid_token.agent_caller else None}")
        return user

    return load_team, load_user, asked


async def _cache_with_membership(user_id: str, team_id: str, allowed_models: list[str] | None) -> UserApiKeyCache:
    from litellm.proxy._types import LiteLLM_TeamMembership

    cache: Final = UserApiKeyCache()
    await cache.async_set_cache(
        key=AuthObject.team_membership_reservation(user_id=user_id, team_id=team_id),
        value=LiteLLM_TeamMembership(
            user_id=user_id,
            team_id=team_id,
            litellm_budget_table=LiteLLM_BudgetTable(allowed_models=allowed_models) if allowed_models else None,
        ),
        model_type=LiteLLM_TeamMembership,
    )
    return cache


async def _check_caller_models(
    agent_key: UserAPIKeyAuth,
    model: str,
    load_team: CallerTeamLoader,
    load_user: CallerUserLoader,
    cache: UserApiKeyCache | None = None,
) -> None:
    await _check_agent_caller_model_access(
        model=model,
        valid_token=agent_key,
        llm_router=None,
        prisma_client=None,
        user_api_key_cache=cache or UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
        load_team=load_team,
        load_user=load_user,
    )


@pytest.mark.asyncio
async def test_agent_key_acting_for_a_team_is_capped_at_that_teams_models():
    """LIT-8014: the invoking team may only call gpt-5, so the agent's own claude grant does not help."""
    agent_key: Final = _agent_key_acting_for(user_id="alice", team_id="team-a")
    load_team, load_user, asked = _caller_loaders(LiteLLM_TeamTable(team_id="team-a", models=["gpt-5"]), None)
    cache: Final = await _cache_with_membership("alice", "team-a", allowed_models=None)

    await _check_caller_models(agent_key, "gpt-5", load_team, load_user, cache)
    with pytest.raises(ProxyException) as exc_info:
        await _check_caller_models(agent_key, "claude-sonnet", load_team, load_user, cache)

    assert exc_info.value.type == ProxyErrorTypes.team_model_access_denied
    assert exc_info.value.code == str(status.HTTP_403_FORBIDDEN)
    assert asked == ["team:team-a", "team:team-a"]


def _router_with_only_team_bs_deployment_in(group: str) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": "model_name_team-b_1",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "k"},
                "model_info": {"team_id": "team-b", "access_groups": [group]},
            }
        ]
    )


async def _check_teamless_user_through_agent(user_role: str) -> list[str]:
    load_team, load_user, asked = _caller_loaders(
        None, LiteLLM_UserTable(user_id="u-1", user_role=user_role, models=["team-group"])
    )
    await _check_agent_caller_model_access(
        model="model_name_team-b_1",
        valid_token=_agent_key_acting_for(user_id="u-1", team_id=None),
        llm_router=_router_with_only_team_bs_deployment_in("team-group"),
        prisma_client=None,
        user_api_key_cache=UserApiKeyCache(),
        proxy_logging_obj=MagicMock(),
        load_team=load_team,
        load_user=load_user,
    )
    return asked


@pytest.mark.asyncio
async def test_agent_key_acting_for_a_teamless_proxy_admin_reaches_another_teams_deployment_through_a_group():
    asked: Final = await _check_teamless_user_through_agent(LitellmUserRoles.PROXY_ADMIN.value)

    assert asked == ["team:None", "user:u-1"]


@pytest.mark.asyncio
async def test_agent_key_acting_for_a_teamless_internal_user_is_refused_another_teams_deployment():
    with pytest.raises(ProxyException) as refused:
        await _check_teamless_user_through_agent(LitellmUserRoles.INTERNAL_USER.value)

    assert refused.value.code == str(status.HTTP_403_FORBIDDEN)


@pytest.mark.asyncio
async def test_agent_key_acting_for_a_team_member_is_capped_at_the_members_scope():
    agent_key: Final = _agent_key_acting_for(user_id="alice", team_id="team-a")
    load_team, load_user, _ = _caller_loaders(
        LiteLLM_TeamTable(team_id="team-a", models=["gpt-5", "claude-sonnet"]), None
    )
    cache: Final = await _cache_with_membership("alice", "team-a", allowed_models=["gpt-5"])

    await _check_caller_models(agent_key, "gpt-5", load_team, load_user, cache)
    with pytest.raises(ProxyException) as exc_info:
        await _check_caller_models(agent_key, "claude-sonnet", load_team, load_user, cache)

    assert "User=alice, Team=team-a" in exc_info.value.internal_message


@pytest.mark.asyncio
async def test_agent_key_acting_for_a_teamless_user_is_capped_at_that_users_models():
    agent_key: Final = _agent_key_acting_for(user_id="alice", team_id=None)
    load_team, load_user, asked = _caller_loaders(None, LiteLLM_UserTable(user_id="alice", models=["gpt-5"]))

    await _check_caller_models(agent_key, "gpt-5", load_team, load_user)
    with pytest.raises(ProxyException) as exc_info:
        await _check_caller_models(agent_key, "claude-sonnet", load_team, load_user)

    assert exc_info.value.type == ProxyErrorTypes.user_model_access_denied
    assert asked == ["team:None", "user:alice", "team:None", "user:alice"]


@pytest.mark.asyncio
async def test_agent_key_alias_resolves_against_the_echoed_teams_models():
    agent_key: Final = _agent_key_acting_for(user_id="alice", team_id="team-a")
    agent_key.aliases = {"foo": "bar"}
    load_team, load_user, asked = _caller_loaders(LiteLLM_TeamTable(team_id="team-a", models=["bar"]), None)
    cache: Final = await _cache_with_membership("alice", "team-a", allowed_models=None)

    await _check_caller_models(agent_key, "foo", load_team, load_user, cache)

    assert asked == ["team:team-a"]


@pytest.mark.asyncio
async def test_agent_key_without_an_echoed_caller_keeps_its_own_models():
    agent_key: Final = UserAPIKeyAuth(token="agent-token", agent_id="agent-1", models=["gpt-5", "claude-sonnet"])
    load_team, load_user, asked = _caller_loaders(LiteLLM_TeamTable(team_id="team-a", models=[]), None)

    await _check_caller_models(agent_key, "claude-sonnet", load_team, load_user)

    assert asked == []


def test_can_object_call_model_allows_listed_model_for_key():
    result: Final = can_object_call_model(
        model="allowed-model",
        llm_router=None,
        models=["allowed-model"],
        object_type="key",
    )

    assert result is True


def _router_serving(model_names: list[str]) -> "Router":
    from litellm import Router

    return Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": f"openai/{name}", "api_key": "sk-test"}}
            for name in model_names
        ]
    )


def test_can_project_access_model_expands_all_team_models_sentinel():
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
    from litellm.proxy.auth.auth_checks import can_project_access_model

    project: Final = LiteLLM_ProjectTableCachedObj(project_id="p-1", team_id="t-1", models=["all-team-models"])
    result: Final = can_project_access_model(
        model="gpt-5.6-sol",
        project_object=project,
        llm_router=_router_serving(["gpt-5.6-sol"]),
    )

    assert result is True


def test_can_project_access_model_denies_model_outside_router_names():
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
    from litellm.proxy.auth.auth_checks import can_project_access_model

    project: Final = LiteLLM_ProjectTableCachedObj(project_id="p-1", team_id="t-1", models=["all-team-models"])
    with pytest.raises(ProxyException) as exc_info:
        can_project_access_model(
            model="gpt-5.6-sol-eu",
            project_object=project,
            llm_router=_router_serving(["gpt-5.6-sol"]),
        )

    assert exc_info.value.type == ProxyErrorTypes.project_model_access_denied


def test_can_project_access_model_keeps_sentinel_denied_without_team_id():
    from litellm.proxy._types import LiteLLM_ProjectTableCachedObj
    from litellm.proxy.auth.auth_checks import can_project_access_model

    project: Final = LiteLLM_ProjectTableCachedObj(project_id="p-1", team_id=None, models=["all-team-models"])
    with pytest.raises(ProxyException) as exc_info:
        can_project_access_model(
            model="gpt-5.6-sol",
            project_object=project,
            llm_router=_router_serving(["gpt-5.6-sol"]),
        )

    assert exc_info.value.type == ProxyErrorTypes.project_model_access_denied


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_authoritative_access_group_reads_writer_despite_stale_allow_cache(
    allowed: bool, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy._types import LiteLLM_AccessGroupTable
    from litellm.proxy.auth.auth_checks import get_access_object

    stale: Final = LiteLLM_AccessGroupTable(
        access_group_id="group", access_group_name="Policy", access_model_names=["old"]
    )
    current: Final = stale.model_copy(update={"access_model_names": ["new"] if allowed else []})
    client: Final = MagicMock()
    rust_auth_stores.access_group.writer["group"] = current
    rust_auth_stores.access_group.reader["group"] = stale
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=stale)
    cache.async_set_cache = AsyncMock()
    result: Final = await get_access_object("group", client, cache, check_db_only=True)
    assert result.access_model_names == (["new"] if allowed else [])
    cache.async_get_cache.assert_not_awaited()
    assert rust_auth_stores.access_group.lookups == [("group", True)]


@pytest.mark.asyncio
async def test_authoritative_access_group_outage_does_not_use_cached_grants(rust_auth_stores: RustAuthStores) -> None:
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import get_access_object

    client: Final = MagicMock()
    rust_auth_stores.access_group.writer["group"] = RuntimeError("writer unavailable")
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock()
    with pytest.raises(HTTPException) as failure:
        await get_access_object("group", client, cache, check_db_only=True)
    assert failure.value.status_code == 503
    assert failure.value.detail == "Access group policy is unavailable"
    cache.async_get_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_authoritative_team_permission_outage_cannot_drop_the_teams_restrictions(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import get_team_object

    row: Final = LiteLLM_TeamTable(team_id="team-policy-outage", object_permission_id="team-permission")
    _install_store(monkeypatch, RustTeamRepository, AsyncMock(), AsyncMock(return_value=row.model_dump_json()))
    client: Final = MagicMock()
    rust_auth_stores.object_permission.writer["team-permission"] = RuntimeError("unavailable")
    cache: Final = MagicMock()
    cache.async_get_cache = AsyncMock()
    cache.async_set_cache = AsyncMock()
    with pytest.raises(HTTPException) as failure:
        await get_team_object(row.team_id, client, cache, check_db_only=True)
    assert failure.value.status_code == 503
    assert rust_auth_stores.object_permission.lookups == [("team-permission", True)]
    cache.async_set_cache.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("missing", [True, False])
async def test_referenced_permission_failures_preserve_legacy_behavior_and_deny_strict_reads(
    strict, missing, rust_auth_stores: RustAuthStores
):
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import get_object_permission

    client = MagicMock()
    if not missing:
        rust_auth_stores.object_permission.seed("referenced", RuntimeError("unavailable"))
    cache = MagicMock()
    cache.async_get_cache = AsyncMock(return_value=None)
    if strict:
        with pytest.raises(HTTPException if missing else RuntimeError):
            await get_object_permission("referenced", client, cache, check_db_only=True)
        cache.async_get_cache.assert_not_awaited()
    else:
        assert await get_object_permission("referenced", client, cache) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "models,key_aliases,team_aliases,allowed",
    [
        (["fast"], {}, {}, True),
        ([], {}, {}, False),
        (["other"], {}, {}, False),
        (["target"], {"fast": "target"}, {}, True),
        (["target"], {}, {"fast": "target"}, True),
        (["fast"], {}, {"fast": "forbidden"}, False),
    ],
)
async def test_managed_agent_model_policy_checks_dispatched_model(
    models: list[str], key_aliases: dict[str, str], team_aliases: dict[str, str], allowed: bool
) -> None:
    from fastapi import HTTPException

    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.types.agents import AgentResponse

    agent: Final = AgentResponse(
        agent_id="managed", agent_name="Managed", agent_card_params={}, object_permission={"models": models}
    )
    auth: Final = UserAPIKeyAuth(
        token="test-token", team_id="team", aliases=key_aliases, team_model_aliases=team_aliases
    )
    auth.managed_agent_policy = agent
    checks: Final = common_checks(
        request_body={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
        team_object=None,
        user_object=None,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route="/chat/completions",
        llm_router=None,
        proxy_logging_obj=MagicMock(),
        valid_token=auth,
        request=MagicMock(spec=Request),
    )
    if allowed:
        assert await checks is True
    else:
        with pytest.raises((HTTPException, ModelAccessDeniedProxyException)) as failure:
            await checks
        assert str(getattr(failure.value, "status_code", getattr(failure.value, "code", None))) == "403"


@pytest.mark.asyncio
async def test_managed_agent_without_model_grants_is_refused_as_a_model_access_denial() -> None:
    from litellm.proxy.auth.auth_checks import common_checks
    from litellm.types.agents import AgentResponse

    auth: Final = UserAPIKeyAuth(token="test-token", team_id="team")
    auth.managed_agent_policy = AgentResponse(
        agent_id="managed", agent_name="Managed", agent_card_params={}, object_permission={"models": []}
    )

    with pytest.raises(ModelAccessDeniedProxyException) as failure:
        await common_checks(
            request_body={"model": "fast", "messages": [{"role": "user", "content": "hi"}]},
            team_object=None,
            user_object=None,
            end_user_object=None,
            global_proxy_spend=None,
            general_settings={},
            route="/v1/messages",
            llm_router=None,
            proxy_logging_obj=MagicMock(),
            valid_token=auth,
            request=MagicMock(spec=Request),
        )

    assert (failure.value.type, failure.value.code, failure.value.message) == (
        ProxyErrorTypes.agent_model_access_denied,
        "403",
        "This agent has no model grants",
    )


@pytest.mark.asyncio
async def test_authoritative_key_load_bypasses_warm_key_and_permission_caches(rust_auth_stores: RustAuthStores) -> None:
    permission: Final = LiteLLM_ObjectPermissionTable(object_permission_id="current", agents=["allowed"])
    stale: Final = UserAPIKeyAuth(token="hash", team_id="old-team", object_permission_id="old")
    cache: Final = UserApiKeyCache()
    cache.set_cache(AuthObject.virtual_key("hash"), stale)
    cache.set_cache(AuthObject.object_permission("current"), permission.model_copy(update={"agents": ["revoked"]}))
    rust_auth_stores.key.rows["hash"] = {"token": "hash", "team_id": "reader-team", "object_permission_id": "old"}
    rust_auth_stores.key.writer = {"hash": {"token": "hash", "team_id": "new-team", "object_permission_id": "current"}}
    database: Final = MagicMock()
    rust_auth_stores.object_permission.writer["current"] = permission
    fresh: Final = await get_key_object("hash", database, cache, check_db_only=True)
    assert fresh.team_id == "new-team"
    assert fresh.object_permission == permission
    assert rust_auth_stores.key.lookups == [("hash", True)]
    assert rust_auth_stores.object_permission.lookups == [("current", True)]
    cached: Final = await get_key_object("hash", database, cache)
    assert cached.team_id == "old-team"
    assert rust_auth_stores.key.lookups == [("hash", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", (False, True))
async def test_authoritative_key_cannot_keep_grants_when_permission_is_unavailable(
    missing: bool, rust_auth_stores: RustAuthStores
) -> None:
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    rust_auth_stores.key.writer = {
        "hash": {
            "token": "hash",
            "object_permission_id": "grant",
            "object_permission": LiteLLM_ObjectPermissionTable(object_permission_id="grant", agents=["allowed"]),
        }
    }
    database: Final = MagicMock()
    if not missing:
        rust_auth_stores.object_permission.writer["grant"] = RuntimeError("writer unavailable")
    with pytest.raises(Exception, match=r"does not exist|unavailable"):
        await get_key_object("hash", database, UserApiKeyCache(), check_db_only=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [False, True])
async def test_authoritative_group_grants_propagate_policy_outages(
    monkeypatch: pytest.MonkeyPatch, rust_auth_stores: RustAuthStores, strict: bool
) -> None:
    from unittest.mock import MagicMock

    from fastapi import HTTPException

    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_checks import get_agent_ids_from_access_groups
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache

    database: Final = MagicMock()
    rust_auth_stores.access_group.seed("group", RuntimeError("database unavailable"))
    monkeypatch.setattr(proxy_server, "prisma_client", database)
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    if strict:
        with pytest.raises(HTTPException):
            await get_agent_ids_from_access_groups(["group"], check_db_only=True)
    else:
        assert await get_agent_ids_from_access_groups(["group"]) == []


def _client_tag_request(client_tags, baggage):
    return Request(
        {
            "type": "http",
            "headers": [
                *([(b"baggage", b"service=a")] if baggage else []),
                *([(b"x-litellm-tags", b"app:a")] if client_tags == "header" else []),
            ],
        }
    )


def _client_tag_body(client_tags, client_slot):
    if client_tags is None or client_tags == "header":
        return {}
    return {client_slot: client_tags if isinstance(client_tags, str) else {"tags": client_tags}}


def _client_tag_rejection(route, data, request):
    from litellm.proxy.auth.auth_checks import _reject_clientside_metadata_tags_check

    try:
        _reject_clientside_metadata_tags_check({"reject_clientside_metadata_tags": True}, data, route, request)
    except ProxyException as error:
        return error.code
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("client_tags", [None, [], ["app:a"], '{"tags":["app:a"]}', "header"])
@pytest.mark.parametrize("client_slot", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize("baggage", [True, False])
async def test_baggage_mapping_rejects_exactly_the_client_tags_rejected_without_it(
    route, client_tags, client_slot, baggage
):
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup, strip_caller_system_tags

    unmapped_request = _client_tag_request(client_tags, baggage=False)
    unmapped = _client_tag_body(client_tags, client_slot)
    strip_caller_system_tags(unmapped)
    LiteLLMProxyRequestSetup.pre_seed_litellm_metadata_for_route(unmapped, route)
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
        unmapped_request, unmapped, UserAPIKeyAuth(api_key="qa-key")
    )

    mapped_request = _client_tag_request(client_tags, baggage=baggage)
    mapped = _client_tag_body(client_tags, client_slot)
    LiteLLMProxyRequestSetup.pre_seed_litellm_metadata_for_route(mapped, route)
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        mapped_request,
        mapped,
        {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:"}]},
        None,
        MagicMock(),
    )
    strip_caller_system_tags(mapped)
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(mapped_request, mapped, UserAPIKeyAuth(api_key="qa-key"))

    assert _client_tag_rejection(route, mapped, mapped_request) == _client_tag_rejection(
        route, unmapped, unmapped_request
    )
    if client_tags is None and baggage:
        assert "app:a" in mapped["metadata" if "chat/completions" in route else "litellm_metadata"]["tags"]


@pytest.mark.asyncio
async def test_baggage_mapping_still_rejects_client_metadata_tags():
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request = _client_tag_request(["app:b"], baggage=True)
    data = {"metadata": {"tags": ["app:b"]}}
    await LiteLLMProxyRequestSetup.apply_baggage_tag_mappings_pre_auth(
        request,
        data,
        {"request_tag_mappings": [{"key": "service", "tag_prefix": "app:"}]},
        None,
        MagicMock(),
    )
    assert _client_tag_rejection("/v1/chat/completions", data, request) == "400"
    from litellm.utils import get_request_guardrails

    assert get_request_guardrails(data) == []


@pytest.fixture
def fresh_user_lookups(rust_auth_stores: RustAuthStores) -> None:
    auth_checks.last_db_access_time.clear()
    auth_checks.email_in_use_checked_at.clear()


@pytest.fixture
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth_checks, "time", SimpleNamespace(time=lambda: 1_000_000.0, strftime=time.strftime))


async def _sign_in(
    table: UserTable,
    *,
    claim_id: str,
    email: str | None,
    email_verified: bool | None = None,
    upsert: bool = False,
    cache: UserApiKeyCache | None = None,
) -> LiteLLM_UserTable | None:
    result: Final = await get_user_object(
        user_id=claim_id,
        prisma_client=prisma_over(table),
        user_api_key_cache=cache or UserApiKeyCache(),
        user_id_upsert=upsert,
        sso_user_id=claim_id,
        user_email=email,
        email_verified=email_verified,
    )
    await asyncio.sleep(0)
    return result


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("email_verified", [None, True, False])
@pytest.mark.parametrize("email", ["owner@example.com", "OWNER@Example.com", "Owner@EXAMPLE.com"])
async def test_email_never_selects_a_row_linked_to_another_sso_id(email: str, email_verified: bool | None) -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com", sso_user_id="idp-owner"))
    claim_id: Final = "idp-new"

    with pytest.raises(UserNotFoundError):
        await _sign_in(table, claim_id=claim_id, email=email, email_verified=email_verified)

    assert table.row("owner").sso_user_id == "idp-owner"
    assert [r.user_id for r in table.rows] == ["owner"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_new_row_after_a_refused_email_carries_no_email() -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com", sso_user_id="idp-owner"))
    claim_id: Final = "idp-new"

    user: Final = await _sign_in(table, claim_id=claim_id, email="owner@example.com", upsert=True)

    assert user is not None and user.user_id == claim_id
    assert user.user_email is None
    assert table.with_email("owner@example.com") == ["owner"]
    assert table.row("owner").sso_user_id == "idp-owner"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_new_row_never_fills_in_the_refused_email_on_later_sign_ins() -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com", sso_user_id="idp-owner"))
    claim_id: Final = "idp-new"
    cache: Final = UserApiKeyCache()

    users: Final = [
        await _sign_in(table, claim_id=claim_id, email="owner@example.com", upsert=True, cache=cache) for _ in range(3)
    ]

    assert [getattr(user, "user_id", None) for user in users] == [claim_id] * 3
    assert table.with_email("owner@example.com") == ["owner"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("upsert", [False, True])
async def test_email_marked_unverified_never_selects_an_unlinked_row(upsert: bool) -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"))
    claim_id: Final = "idp-new"

    if upsert:
        user: Final = await _sign_in(
            table, claim_id=claim_id, email="owner@example.com", email_verified=False, upsert=True
        )
        assert user is not None and user.user_id == claim_id and user.user_email is None
    else:
        with pytest.raises(UserNotFoundError):
            await _sign_in(table, claim_id=claim_id, email="owner@example.com", email_verified=False)

    assert table.row("owner").sso_user_id is None
    assert table.with_email("owner@example.com") == ["owner"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("email_verified", [None, True, False])
async def test_owner_keeps_signing_in_by_user_id(email_verified: bool | None) -> None:
    table: Final = UserTable(user_row("owner", None))

    user: Final = await _sign_in(table, claim_id="owner", email="owner@example.com", email_verified=email_verified)

    assert user is not None and user.user_id == "owner"
    assert user.user_email == "owner@example.com"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_new_row_keeps_an_email_no_other_row_holds() -> None:
    table: Final = UserTable(user_row("someone-else", "other@example.com"))
    claim_id: Final = "idp-new"

    user: Final = await _sign_in(table, claim_id=claim_id, email="new@example.com", upsert=True)

    assert user is not None and user.user_email == "new@example.com"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_null_email_is_not_filled_with_an_email_another_row_holds() -> None:
    table: Final = UserTable(
        user_row("owner", "owner@example.com", sso_user_id="idp-owner"),
        user_row("second", None),
    )

    user: Final = await _sign_in(table, claim_id="second", email="OWNER@example.com")

    assert user is not None and user.user_id == "second" and user.user_email is None
    assert table.row("second").user_email is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_cached_row_is_not_filled_with_an_email_another_row_holds() -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None))
    cache: Final = UserApiKeyCache()
    await _sign_in(table, claim_id="second", email=None, cache=cache)

    user: Final = await _sign_in(table, claim_id="second", email="owner@example.com", cache=cache)

    assert user is not None and user.user_email is None
    assert table.row("second").user_email is None


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True),
        (False, False),
        ("true", True),
        ("false", False),
        ("FALSE", False),
        (" False ", False),
        ("True", True),
        ("yes", None),
        ("", None),
        (0, None),
        (1, None),
        (None, None),
    ],
)
def test_read_email_verified(value: object, expected: bool | None) -> None:
    assert read_email_verified(value) is expected


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("email_verified", [None, True])
async def test_a_user_the_sign_in_created_stays_with_its_id(email_verified: bool | None) -> None:
    table: Final = UserTable()
    await _sign_in(table, claim_id="idp-first", email="owner@example.com", upsert=True)

    later: Final = await _sign_in(
        table, claim_id="idp-second", email="owner@example.com", email_verified=email_verified, upsert=True
    )

    assert later is not None and later.user_id == "idp-second"
    assert table.row("idp-first").sso_user_id == "idp-first"
    assert table.with_email("owner@example.com") == ["idp-first"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_a_user_created_with_an_unverified_email_never_takes_a_later_sign_in() -> None:
    table: Final = UserTable()
    await _sign_in(table, claim_id="idp-first", email="owner@example.com", email_verified=False, upsert=True)

    later: Final = await _sign_in(
        table, claim_id="idp-owner", email="owner@example.com", email_verified=True, upsert=True
    )

    assert later is not None and later.user_id == "idp-owner"
    assert table.row("idp-first").sso_user_id == "idp-first"
    assert table.with_email("owner@example.com") == ["idp-first"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("sso_user_id", [None, "idp-other"])
async def test_a_user_is_linked_only_to_its_own_id(sso_user_id: str | None) -> None:
    table: Final = UserTable(user_row("key-owner", "owner@example.com"))

    await get_user_object(
        user_id="key-owner",
        prisma_client=prisma_over(table),
        user_api_key_cache=UserApiKeyCache(),
        user_id_upsert=False,
        sso_user_id=sso_user_id,
    )

    assert table.row("key-owner").sso_user_id is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_opt_out_leaves_an_existing_user_unlinked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_EMAIL_FALLBACK_LINKS_ANY_USER", "true")
    table: Final = UserTable(user_row("idp-first", "owner@example.com"))

    await _sign_in(table, claim_id="idp-first", email="owner@example.com")

    assert table.row("idp-first").sso_user_id is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize(
    "emails", [["owner@example.com"] * 3, ["owner@example.com", "OWNER@example.com", "Owner@Example.COM"]]
)
async def test_email_in_use_check_runs_once_per_window_on_cached_sign_ins(emails: list[str], fixed_clock: None) -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None))
    cache: Final = UserApiKeyCache()
    await _sign_in(table, claim_id="second", email=None, cache=cache)
    table.email_checks.clear()
    users: Final = [await _sign_in(table, claim_id="second", email=email, cache=cache) for email in emails]

    assert [getattr(user, "user_email", "missing") for user in users] == [None] * len(emails)
    assert len(table.email_checks) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_opt_out_restores_storing_an_email_another_row_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_EMAIL_FALLBACK_LINKS_ANY_USER", "true")
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None))

    user: Final = await _sign_in(table, claim_id="second", email="owner@example.com")

    assert user is not None and user.user_email == "owner@example.com"
    assert table.with_email("owner@example.com") == ["owner", "second"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_email_in_use_check_stays_once_per_window_while_other_users_load(fixed_clock: None) -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None))
    cache: Final = UserApiKeyCache()
    await _sign_in(table, claim_id="second", email=None, cache=cache)
    table.email_checks.clear()

    async def sign_in_after_other_users_load(round_number: int) -> LiteLLM_UserTable | None:
        for i in range(150):
            auth_checks.last_db_access_time[f"user_id:other-{round_number}-{i}"] = (None, 0.0)
        return await _sign_in(table, claim_id="second", email="owner@example.com", cache=cache)

    users: Final = [await sign_in_after_other_users_load(round_number) for round_number in range(3)]

    assert [getattr(user, "user_email", "missing") for user in users] == [None] * 3
    assert len(table.email_checks) == 1


async def _sign_in_outcome(table: UserTable, claim_id: str) -> Literal["admitted", "refused"]:
    try:
        await _sign_in(table, claim_id=claim_id, email=None)
    except UserNotFoundError:
        return "refused"
    return "admitted"


async def _ghost_sign_ins_around(
    table: UserTable, others: list[str], stores: RustAuthStores
) -> tuple[list[Literal["admitted", "refused"]], int]:
    outcomes: Final = [await _sign_in_outcome(table, claim_id) for claim_id in ["ghost", *others, "ghost"]]
    return outcomes, [lookup["user_id"] for lookup, _ in stores.user.sign_ins].count("ghost")


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_a_refused_user_is_not_read_again_while_more_users_than_the_memory_holds_sign_in(
    fixed_clock: None, rust_auth_stores: RustAuthStores
) -> None:
    others: Final = [f"user-{i}" for i in range(auth_checks.last_db_access_time.max_size + 50)]

    outcomes, ghost_reads = await _ghost_sign_ins_around(
        UserTable(*(user_row(other, None) for other in others)), others, rust_auth_stores
    )

    assert outcomes == ["refused", *["admitted"] * len(others), "refused"]
    assert ghost_reads == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_a_refused_user_is_not_read_again_while_150_other_refused_people_sign_in(
    fixed_clock: None, rust_auth_stores: RustAuthStores
) -> None:
    others: Final = [f"person-{i}" for i in range(150)]

    outcomes, ghost_reads = await _ghost_sign_ins_around(UserTable(), others, rust_auth_stores)

    assert outcomes == ["refused"] * (len(others) + 2)
    assert ghost_reads == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("other_email", ["ann.lee@example.com", "ann-lee@example.com", "annXlee@example.com"])
async def test_email_with_an_underscore_matches_only_itself(other_email: str) -> None:
    table: Final = UserTable(user_row("other", other_email, sso_user_id="idp-other"), user_row("own", None))

    linked: Final = await _sign_in(table, claim_id="idp-new", email="ann_lee@example.com", upsert=True)
    own: Final = await _sign_in(table, claim_id="own", email="ann_lee@example.com")

    assert linked is not None and linked.user_email == "ann_lee@example.com"
    assert table.row("other").sso_user_id == "idp-other"
    assert own is not None and own.user_email is None
    assert sorted(table.with_email("ann_lee@example.com")) == [linked.user_id]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_stale_cached_row_picks_up_the_email_its_own_row_already_holds() -> None:
    table: Final = UserTable(user_row("own", None))
    cache: Final = UserApiKeyCache()
    await _sign_in(table, claim_id="own", email=None, cache=cache)
    await table.update(where={"user_id": "own"}, data={"user_email": "own@example.com"})

    user: Final = await _sign_in(table, claim_id="own", email="own@example.com", cache=cache)

    assert user is not None and user.user_email == "own@example.com"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
@pytest.mark.parametrize("email", ["%@example.com", "own%@example.com", "_wn@example.com"])
async def test_email_with_a_wildcard_character_links_no_other_row(email: str) -> None:
    table: Final = UserTable(user_row("owner", "own@example.com"))
    claim_id: Final = "idp-new"

    user: Final = await _sign_in(table, claim_id=claim_id, email=email, upsert=True)

    assert user is not None and user.user_id == claim_id and user.user_email == email
    assert table.row("owner").sso_user_id is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_concurrent_cached_sign_ins_share_one_email_in_use_check(fixed_clock: None) -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None))
    cache: Final = UserApiKeyCache()
    await _sign_in(table, claim_id="second", email=None, cache=cache)
    table.email_checks.clear()

    users: Final = await asyncio.gather(
        *(_sign_in(table, claim_id="second", email="owner@example.com", cache=cache) for _ in range(8))
    )

    assert all(user is not None and user.user_email is None for user in users)
    assert len(table.email_checks) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("fresh_user_lookups")
async def test_one_rows_skipped_email_does_not_hold_back_another_rows_fill() -> None:
    table: Final = UserTable(user_row("owner", "owner@example.com"), user_row("second", None), user_row("third", None))
    second_cache, third_cache = UserApiKeyCache(), UserApiKeyCache()
    await _sign_in(table, claim_id="second", email=None, cache=second_cache)
    await _sign_in(table, claim_id="third", email=None, cache=third_cache)
    await _sign_in(table, claim_id="second", email="owner@example.com", cache=second_cache)
    await table.update(where={"user_id": "owner"}, data={"user_email": "moved@example.com"})

    third: Final = await _sign_in(table, claim_id="third", email="owner@example.com", cache=third_cache)

    assert third is not None and third.user_email == "owner@example.com"


_CLIENT_TAG_ROUTES: Final = ["/v1/chat/completions", "/v1/messages", "/v1/responses"]
_CLIENT_TAG_LOCATIONS_REFUSED: Final[Mapping[str, Mapping[str, object]]] = {
    "top-level": {"tags": ["usecase:a"]},
    "litellm_metadata": {"litellm_metadata": {"tags": ["usecase:a"]}},
    "metadata-json": {"metadata": '{"tags":["usecase:a"]}'},
    "litellm_metadata-json": {"litellm_metadata": '{"tags":["usecase:a"]}'},
    "fallback-target": {"fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]},
    "fallback-target-litellm_metadata": {"fallbacks": [{"model": "b", "litellm_metadata": {"tags": ["usecase:a"]}}]},
    "nested-fallback-target": {
        "fallbacks": [{"model": "b", "fallbacks": [{"model": "c", "metadata": {"tags": ["usecase:a"]}}]}]
    },
    "router-settings-override-fallback": {
        "router_settings_override": {"context_window_fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]}
    },
    "user-config-default-metadata": {"user_config": {"default_litellm_params": {"metadata": {"tags": ["usecase:a"]}}}},
    "user-config-default-top-level": {"user_config": {"default_litellm_params": {"tags": ["usecase:a"]}}},
    "user-config-default-litellm_metadata": {
        "user_config": {"default_litellm_params": {"litellm_metadata": {"tags": ["usecase:a"]}}}
    },
    "user-config-deployment-tags": {
        "user_config": {"model_list": [{"model_name": "b", "litellm_params": {"model": "b", "tags": ["usecase:a"]}}]}
    },
    "user-config-json": {"user_config": '{"default_litellm_params":{"metadata":{"tags":["usecase:a"]}}}'},
    "user-config-fallback-metadata": {
        "user_config": {"fallbacks": [{"a": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]}]}
    },
    "user-config-context-window-fallback-top-level": {
        "user_config": {"context_window_fallbacks": [{"a": [{"model": "b", "tags": ["usecase:a"]}]}]}
    },
    "default-fallbacks-metadata": {"default_fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]},
    "user-config-default-fallbacks-metadata": {
        "user_config": {"default_fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]}
    },
    "user-config-default-fallbacks-litellm_metadata": {
        "user_config": {"default_fallbacks": ["b", {"model": "c", "litellm_metadata": {"tags": ["usecase:a"]}}]}
    },
    "user-config-default-params-fallbacks": {
        "user_config": {"default_litellm_params": {"fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]}}
    },
}
_CLIENT_TAG_LOCATIONS_ALLOWED: Final[Mapping[str, Mapping[str, object]]] = {
    "no-tags": {},
    "top-level-empty-list": {"tags": []},
    "top-level-null": {"tags": None},
    "top-level-text": {"tags": "usecase:a"},
    "fallbacks-without-tags": {"fallbacks": ["b", {"model": "c"}, {"a": ["b"]}]},
    "metadata-other-keys": {"metadata": {"user_id": "u"}},
    "fallback-target-metadata-without-tags": {"fallbacks": [{"model": "b", "metadata": {"user_id": "u"}}]},
    "fallback-target-empty-tags": {"fallbacks": [{"model": "b", "metadata": {"tags": []}}]},
    "metadata-not-json": {"metadata": "not json"},
    "litellm_metadata-empty": {"litellm_metadata": {}},
    "litellm_metadata-empty-tags": {"litellm_metadata": {"tags": []}},
    "user-config-without-tags": {
        "user_config": {
            "default_litellm_params": {"metadata": {"user_id": "u"}},
            "model_list": [{"model_name": "b", "litellm_params": {"model": "b"}}],
        }
    },
    "user-config-default-empty-tags": {"user_config": {"default_litellm_params": {"metadata": {"tags": []}}}},
    "user-config-fallback-without-tags": {"user_config": {"fallbacks": [{"a": ["b", {"model": "c", "timeout": 5}]}]}},
    "user-config-default-fallbacks-without-tags": {"user_config": {"default_fallbacks": ["b", {"model": "c"}]}},
    "user-config-default-params-fallbacks-without-tags": {
        "user_config": {"default_litellm_params": {"fallbacks": [{"model": "b"}]}}
    },
}
_CLIENT_TAG_LOCATIONS_REFUSED_ON_THE_TIP: Final[Mapping[str, Mapping[str, object]]] = {
    "metadata": {"metadata": {"tags": ["usecase:a"]}},
    "metadata-empty-list": {"metadata": {"tags": []}},
    "metadata-json-empty-tags": {"metadata": '{"tags":[]}'},
    "metadata-json-null-tags": {"metadata": '{"tags":null}'},
}


def _client_tag_rejection_on_route(route: str, body: Mapping[str, object], header_tags: bool = False) -> int | None:
    from litellm.proxy.auth.auth_checks import _reject_clientside_metadata_tags_check
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request: Final = Request({"type": "http", "headers": [(b"x-litellm-tags", b"usecase:a")] if header_tags else []})
    request_data: Final = json.loads(json.dumps(body))
    LiteLLMProxyRequestSetup.pre_seed_litellm_metadata_for_route(request_data=request_data, route=route)
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(
        request=request, request_data=request_data, user_api_key_dict=UserAPIKeyAuth(api_key="qa-key")
    )
    try:
        _reject_clientside_metadata_tags_check({"reject_clientside_metadata_tags": True}, request_data, route)
    except ProxyException as error:
        return int(error.code)
    return None


@pytest.mark.parametrize("route", _CLIENT_TAG_ROUTES)
@pytest.mark.parametrize(
    ("body", "expected"),
    [
        *(pytest.param(body, 400, id=location) for location, body in _CLIENT_TAG_LOCATIONS_REFUSED.items()),
        *(pytest.param(body, 400, id=location) for location, body in _CLIENT_TAG_LOCATIONS_REFUSED_ON_THE_TIP.items()),
        *(pytest.param(body, None, id=location) for location, body in _CLIENT_TAG_LOCATIONS_ALLOWED.items()),  # pyright: ignore[reportUnknownArgumentType]  # mixed-shape literal table
    ],
)
def test_client_tags_get_the_metadata_tags_refusal_in_every_place_the_router_reads_them(
    route: str, body: Mapping[str, object], expected: int | None
) -> None:
    assert _client_tag_rejection_on_route(route, body) == expected


@pytest.mark.parametrize("route", _CLIENT_TAG_ROUTES)
def test_x_litellm_tags_header_is_refused_on_every_route_the_setting_covers(route: str) -> None:
    assert _client_tag_rejection_on_route(route, {}, header_tags=True) == 400


@pytest.mark.parametrize("location", list(_CLIENT_TAG_LOCATIONS_REFUSED))
def test_client_tags_are_not_checked_when_the_setting_is_off_or_the_route_is_not_an_llm_route(location: str) -> None:
    from litellm.proxy.auth.auth_checks import _reject_clientside_metadata_tags_check

    body: Final = dict(_CLIENT_TAG_LOCATIONS_REFUSED[location])

    results: Final = (
        _reject_clientside_metadata_tags_check(
            {"reject_clientside_metadata_tags": False}, body, "/v1/chat/completions"
        ),
        _reject_clientside_metadata_tags_check({}, body, "/v1/chat/completions"),
        _reject_clientside_metadata_tags_check({"reject_clientside_metadata_tags": True}, body, "/key/generate"),
    )

    assert results == (None, None, None)


def test_the_refusal_for_a_top_level_tag_is_the_same_body_as_for_metadata_tags() -> None:
    from litellm.proxy.auth.auth_checks import _reject_clientside_metadata_tags_check

    settings: Final = {"reject_clientside_metadata_tags": True}

    def refusal_for(body: Mapping[str, object]) -> ProxyException:
        with pytest.raises(ProxyException) as caught:
            _reject_clientside_metadata_tags_check(settings, dict(body), "/v1/chat/completions")
        return caught.value

    refusals: Final = tuple(refusal_for(body) for body in ({"metadata": {"tags": ["a"]}}, {"tags": ["a"]}))

    assert (refusals[0].message, refusals[0].type, refusals[0].param, refusals[0].code) == (
        refusals[1].message,
        refusals[1].type,
        refusals[1].param,
        refusals[1].code,
    )


def test_fallback_system_prefixed_tags_are_not_exempted_when_ignoring_system_tags() -> None:
    from litellm.proxy.auth.auth_utils import request_body_carries_client_tags

    body: Final = {"fallbacks": [{"model": "b", "metadata": {"tags": ["litellm:forged"]}}]}

    assert request_body_carries_client_tags(body, ignore_system_tags=True) is True


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        pytest.param({"metadata": {"tags": ["litellm:sys"]}}, True, id="metadata-system-tag"),
        pytest.param({"metadata": '{"tags":[]}'}, True, id="metadata-json-empty"),
        pytest.param({"metadata": '{"tags":null}'}, True, id="metadata-json-null"),
        pytest.param({"metadata": '{"tags":["litellm:sys"]}'}, True, id="metadata-json-system-tag"),
        pytest.param(
            {"fallbacks": [{"gpt-4": [{"model": "gpt-4o", "tags": ["usecase:a"]}]}]},
            True,
            id="fallback-top-level-tags",
        ),
        pytest.param(
            {"default_fallbacks": [{"model": "b", "metadata": {"tags": ["litellm:forged"]}}]},
            True,
            id="default-fallbacks-system-tag",
        ),
        pytest.param(
            {"user_config": {"default_fallbacks": [{"model": "b", "metadata": {"tags": ["litellm:forged"]}}]}},
            True,
            id="user-config-default-fallbacks-system-tag",
        ),
        pytest.param(
            {"user_config": {"default_fallbacks": ["b", {"model": "c"}]}},
            False,
            id="user-config-default-fallbacks-untagged",
        ),
        pytest.param({"tags": ["litellm:sys"]}, False, id="top-level-system-tag"),
        pytest.param({"litellm_metadata": {"tags": ["litellm:sys"]}}, False, id="litellm-metadata-system-tag"),
    ],
)
def test_baggage_tag_check_matches_plain_strip_then_reject_path(body: Mapping[str, object], expected: bool) -> None:
    from litellm.proxy.auth.auth_utils import request_body_carries_client_tags
    from litellm.proxy.litellm_pre_call_utils import strip_caller_system_tags

    plain_body: Final = json.loads(json.dumps(body))
    strip_caller_system_tags(plain_body)
    plain_rejected: Final = request_body_carries_client_tags(plain_body, ignore_system_tags=False)
    baggage_rejected: Final = request_body_carries_client_tags(body, ignore_system_tags=True)

    assert plain_rejected is expected
    assert baggage_rejected is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("auth_mode", ["no-auth", "custom-auth"])
@pytest.mark.parametrize("reject_enabled", [True, False])
@pytest.mark.parametrize(
    ("body", "headers", "carries_tags"),
    [
        pytest.param({"metadata": {"tags": ["usecase:a"]}}, [], True, id="metadata-tags"),
        pytest.param(
            {"user_config": {"default_litellm_params": {"metadata": {"tags": ["usecase:a"]}}}},
            [],
            True,
            id="user-config-default-tags",
        ),
        pytest.param(
            {"user_config": {"default_fallbacks": [{"model": "b", "metadata": {"tags": ["usecase:a"]}}]}},
            [],
            True,
            id="user-config-default-fallbacks-tags",
        ),
        pytest.param({}, [(b"x-litellm-tags", b"usecase:a")], True, id="x-litellm-tags-header"),
        pytest.param({}, [], False, id="no-tags"),
    ],
)
async def test_client_tags_refusal_runs_in_no_auth_and_custom_auth_without_common_checks(
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: str,
    reject_enabled: bool,
    body: Mapping[str, object],
    headers: list[tuple[bytes, bytes]],
    carries_tags: bool,
) -> None:
    import litellm.proxy.proxy_server as proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import run_centralized_common_checks

    async def _custom_auth(**_kwargs: object) -> UserAPIKeyAuth:
        return UserAPIKeyAuth(token="custom-token", user_id="u1")

    monkeypatch.setattr(proxy_server_mod, "master_key", None if auth_mode == "no-auth" else "test-master")
    monkeypatch.setattr(proxy_server_mod, "user_custom_auth", _custom_auth if auth_mode == "custom-auth" else None)
    monkeypatch.setattr(
        proxy_server_mod,
        "general_settings",
        {"reject_clientside_metadata_tags": reject_enabled},
    )
    request: Final = Request({"type": "http", "headers": headers})
    call: Final = run_centralized_common_checks(
        user_api_key_auth_obj=UserAPIKeyAuth(token="test-token", user_id="u1"),
        request=request,
        request_data=dict(body),
        route="/v1/chat/completions",
    )
    if reject_enabled and carries_tags:
        with pytest.raises(ProxyException) as caught:
            await call
        assert int(caught.value.code) == 400
    else:
        assert await call is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("public_routes", "route", "is_inference_route"),
    [
        pytest.param(["/v1/chat/completions"], "/v1/chat/completions", True, id="exact-public-inference"),
        pytest.param(["/v1/*"], "/v1/chat/completions", True, id="wildcard-public-inference"),
        pytest.param([], "/health/liveness", False, id="builtin-public-health"),
        pytest.param(["/health"], "/health", False, id="configured-public-health"),
        pytest.param(["/v1/models"], "/v1/models", False, id="public-v1-models"),
        pytest.param(["/models"], "/models", False, id="public-models"),
        pytest.param(["/cursor/v1/models"], "/cursor/v1/models", False, id="public-cursor-models"),
        pytest.param(["/v1/model/info"], "/v1/model/info", False, id="public-model-info"),
    ],
)
@pytest.mark.parametrize("reject_enabled", [True, False])
@pytest.mark.parametrize(
    ("body", "headers", "carries_tags"),
    [
        pytest.param({"metadata": {"tags": ["usecase:a"]}}, [], True, id="metadata-tags"),
        pytest.param({}, [(b"x-litellm-tags", b"usecase:a")], True, id="x-litellm-tags-header"),
        pytest.param({}, [], False, id="no-tags"),
    ],
)
async def test_client_tags_refusal_runs_on_public_inference_routes_without_affecting_non_inference_routes(
    monkeypatch: pytest.MonkeyPatch,
    public_routes: list[str],
    route: str,
    is_inference_route: bool,
    reject_enabled: bool,
    body: Mapping[str, object],
    headers: list[tuple[bytes, bytes]],
    carries_tags: bool,
) -> None:
    import litellm.proxy.proxy_server as proxy_server_mod
    from litellm.proxy.auth.user_api_key_auth import run_centralized_common_checks

    monkeypatch.setattr(proxy_server_mod, "master_key", "test-master")
    monkeypatch.setattr(proxy_server_mod, "user_custom_auth", None)
    monkeypatch.setattr(proxy_server_mod, "premium_user", True)
    monkeypatch.setattr(
        proxy_server_mod,
        "general_settings",
        {
            "public_routes": public_routes,
            "reject_clientside_metadata_tags": reject_enabled,
        },
    )
    request: Final = Request({"type": "http", "headers": headers})
    call: Final = run_centralized_common_checks(
        user_api_key_auth_obj=UserAPIKeyAuth(token="public-token", user_id="u1"),
        request=request,
        request_data=dict(body),
        route=route,
    )
    if reject_enabled and is_inference_route and carries_tags:
        with pytest.raises(ProxyException) as caught:
            await call
        assert int(caught.value.code) == 400
    else:
        assert await call is None


@pytest.mark.parametrize(
    "route",
    [
        "/v1/models",
        "/models",
        "/cursor/models",
        "/cursor/v1/models",
        "/model/info",
        "/v1/model/info",
    ],
)
def test_client_tags_refusal_skips_model_listing_and_info_routes(route: str) -> None:
    from litellm.proxy.auth.auth_checks import reject_clientside_metadata_tags_check

    request: Final = Request({"type": "http", "headers": [(b"x-litellm-tags", b"usecase:a")]})
    assert (
        reject_clientside_metadata_tags_check(
            general_settings={"reject_clientside_metadata_tags": True},
            request_body={"metadata": {"tags": ["usecase:a"]}},
            route=route,
            request=request,
        )
        is None
    )

