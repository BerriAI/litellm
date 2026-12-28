import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from itertools import product
from typing import Final

import pytest
from fastapi import HTTPException, Request

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth import user_api_key_auth as auth_module
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.guardrails import guardrail_endpoints
from litellm.proxy.management.roles.authorize import (
    may,
    require,
    role_route,
    widened_by_roles,
    with_role_permissions,
)
from litellm.proxy.management.roles.permissions import Needs, NeedsPermissions, NeedsProxyAdmin, Permission
from litellm.proxy.management_helpers.utils import management_endpoint_wrapper
from litellm.proxy.mcp_server.catalog import catalog_operation
from tests.unit.proxy.management.roles.role_switch import switch_roles

pytestmark = pytest.mark.usefixtures("row_stores")

TESTER_ROW: Final = {"role_id": "tester", "permissions": ["guardrail.test"]}
TEST_ROUTE: Final = "/guardrails/test_custom_code"


@pytest.fixture(autouse=True)
def _roles_on(monkeypatch: pytest.MonkeyPatch) -> None:
    switch_roles(monkeypatch, True)


@dataclass(slots=True)
class FakeDatabase:
    rows: Sequence[Mapping[str, object]] = (TESTER_ROW,)
    failure: Exception | None = None
    reads: list[str] = field(default_factory=list)

    @property
    def writer_db(self) -> "FakeDatabase":
        return self

    @asynccontextmanager
    async def tx(self, **limits: object) -> AsyncIterator["FakeDatabase"]:
        yield self

    async def execute_raw(self, query: str) -> int:
        return 0

    async def query_raw(self, query: str, user_ids: Sequence[str]) -> Sequence[Mapping[str, object]]:
        self.reads.extend(user_ids)
        await asyncio.sleep(0)
        if self.failure is not None:
            raise self.failure
        return [{**row, "user_id": user_id} for user_id, row in product(user_ids, self.rows)]


@pytest.fixture
def database(monkeypatch: pytest.MonkeyPatch) -> FakeDatabase:
    fake: Final = FakeDatabase()
    monkeypatch.setattr(proxy_server, "prisma_client", fake)
    return fake


@role_route(Permission.GUARDRAIL_TEST)
async def _marked() -> None:
    return None


async def _unmarked() -> None:
    return None


def _request(endpoint: object = _marked, path: str = TEST_ROUTE) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": ("proxy", 80),
            "path": path,
            "query_string": b"",
            "headers": [],
            "endpoint": endpoint,
        }
    )


def _caller(**fields: object) -> UserAPIKeyAuth:
    person: Final = {
        "user_id": "someone",
        "user_role": LitellmUserRoles.INTERNAL_USER,
        "jwt_claims": {"sub": "someone"},
    }
    return UserAPIKeyAuth(**{**person, **fields})


def _attached(caller: UserAPIKeyAuth, request: Request | None = None) -> UserAPIKeyAuth:
    return asyncio.run(with_role_permissions(request or _request(), caller))


def _rule(answer: object = "main's answer", failure: Exception | None = None) -> object:
    if failure is not None:
        raise failure
    return answer


def test_exactly_these_guardrail_endpoints_are_marked() -> None:
    marked: Final = {
        name: sorted(permission.value for permission in endpoint.litellm_opened_by.permissions)
        for name, endpoint in vars(guardrail_endpoints).items()
        if hasattr(endpoint, "litellm_opened_by")
    }
    assert marked == {
        "apply_guardrail": ["guardrail.test"],
        "approve_guardrail_submission": ["guardrail.submission.approve"],
        "create_guardrail": ["guardrail.create"],
        "delete_guardrail": ["guardrail.delete"],
        "patch_guardrail": ["guardrail.update"],
        "reject_guardrail_submission": ["guardrail.submission.approve"],
        "get_guardrail_info": ["guardrail.read"],
        "get_guardrail_submission": ["guardrail.submission.read"],
        "list_guardrail_submissions": ["guardrail.submission.read"],
        "list_guardrails_v2": ["guardrail.read"],
    }


def test_guardrail_test_does_not_let_a_role_run_code_it_sends() -> None:
    holder: Final = _caller().with_role_permissions(frozenset({Permission.GUARDRAIL_TEST}))
    sent: Final = guardrail_endpoints.TestCustomCodeGuardrailRequest(
        custom_code="def apply_guardrail(inputs, request_data, input_type):\n    return allow()",
        test_input={"texts": ["hello"]},
    )

    with pytest.raises(HTTPException) as refused:
        asyncio.run(guardrail_endpoints.test_custom_code_guardrail(sent, holder))

    assert (refused.value.status_code, refused.value.detail) == (
        403,
        "Admin access required to test custom code guardrails",
    )


@pytest.mark.parametrize("wrapper", [management_endpoint_wrapper, catalog_operation(lambda: None)])
def test_the_mark_survives_the_wrappers_routes_use(wrapper: object) -> None:
    assert wrapper(_marked).litellm_opened_by.permissions == {Permission.GUARDRAIL_TEST}


@pytest.mark.parametrize(
    "caller, endpoint",
    [
        (None, _marked),
        (_caller(), _marked),
        (_caller().with_role_permissions(frozenset({Permission.GUARDRAIL_READ})), _marked),
        (_caller().with_role_permissions(frozenset({Permission.GUARDRAIL_TEST})), _unmarked),
    ],
    ids=["no_caller", "no_permissions", "another_permission", "unmarked_endpoint"],
)
def test_main_runs_its_own_rule_unless_a_held_permission_opens_the_endpoint(
    caller: UserAPIKeyAuth | None, endpoint: object
) -> None:
    assert widened_by_roles(_rule, _request(endpoint), caller) is _rule


@pytest.mark.parametrize(
    "failure",
    [HTTPException(403, "no"), ProxyException(message="no", type="auth_error", param=None, code=401)],
    ids=["http", "proxy"],
)
def test_a_role_opens_only_what_the_rule_refuses(failure: Exception) -> None:
    holder: Final = _caller().with_role_permissions(frozenset({Permission.GUARDRAIL_TEST}))
    rule: Final = widened_by_roles(_rule, _request(), holder)
    assert rule() == "main's answer"
    assert rule(failure=failure) is True
    with pytest.raises(RuntimeError, match="broken"):
        rule(failure=RuntimeError("broken"))


@pytest.mark.parametrize(
    "fields",
    [{"user_role": LitellmUserRoles.PROXY_ADMIN}, {"allowed_routes": ["llm_api_routes"]}, {"agent_id": "agent"}],
    ids=["proxy_admin", "route_limited_key", "agent_key"],
)
def test_a_caller_no_role_applies_to_is_left_as_it_is(database: FakeDatabase, fields: dict[str, object]) -> None:
    caller: Final = _caller(**fields)
    assert _attached(caller) is caller
    assert caller.role_permissions == frozenset()


def test_an_unmarked_endpoint_reads_nothing_and_leaves_the_caller(database: FakeDatabase) -> None:
    caller: Final = _caller()
    assert (_attached(caller, _request(_unmarked)) is caller, database.reads) == (True, [])


@pytest.mark.parametrize(
    "database_state", [{"rows": ()}, {"failure": ConnectionError("away")}], ids=["no_role", "failed_read"]
)
def test_a_caller_who_gets_nothing_is_the_same_object(
    monkeypatch: pytest.MonkeyPatch, database_state: dict[str, object]
) -> None:
    monkeypatch.setattr(proxy_server, "prisma_client", FakeDatabase(**database_state))
    caller: Final = _caller()
    assert _attached(caller) is caller


def test_admin_only_routes_is_above_every_role(database: FakeDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "general_settings", {"admin_only_routes": [TEST_ROUTE]})
    caller: Final = _caller()
    assert (_attached(caller) is caller, database.reads) == (True, [])


def test_a_grant_goes_on_a_copy_so_two_requests_do_not_share_it(database: FakeDatabase) -> None:
    cached: Final = _caller()

    async def both() -> list[UserAPIKeyAuth]:
        return await asyncio.gather(
            with_role_permissions(_request(), cached), with_role_permissions(_request(), cached)
        )

    first, second = asyncio.run(both())
    assert first is not cached and second is not cached and first is not second
    assert first.role_permissions == second.role_permissions == {Permission.GUARDRAIL_TEST}
    assert cached.role_permissions == frozenset()


def test_nothing_stays_from_an_earlier_request(database: FakeDatabase) -> None:
    carrying: Final = _attached(_caller())
    assert _attached(carrying, _request(_unmarked)).role_permissions == frozenset()
    database.rows = ()
    assert _attached(carrying).role_permissions == frozenset()


def test_may_is_the_proxy_admin_test_until_a_role_adds_to_it() -> None:
    holder: Final = _caller().with_role_permissions(frozenset({Permission.GUARDRAIL_TEST}))
    admin: Final = _caller(user_role=LitellmUserRoles.PROXY_ADMIN)
    viewer: Final = _caller(user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)
    assert [may(each, Permission.GUARDRAIL_TEST) for each in (admin, holder, viewer, _caller())] == [
        True,
        True,
        False,
        False,
    ]
    assert may(holder, Permission.GUARDRAIL_READ) is False


def test_a_role_never_opens_a_route_the_key_is_not_allowed_to_call() -> None:
    holder: Final = _caller(allowed_routes=["llm_api_routes"]).with_role_permissions(
        frozenset({Permission.GUARDRAIL_TEST})
    )
    with pytest.raises(HTTPException) as refused:
        RouteChecks.should_call_route(route=TEST_ROUTE, valid_token=holder, request=_request())
    assert refused.value.status_code == 403


def test_permissions_are_never_serialized() -> None:
    holder: Final = _caller().with_role_permissions(frozenset({Permission.GUARDRAIL_TEST}))
    for text in (str(holder.model_dump()), holder.model_dump_json(), repr(holder)):
        assert "guardrail.test" not in text.lower() and "role_permissions" not in text


def _through_auth(monkeypatch: pytest.MonkeyPatch, authenticated: UserAPIKeyAuth) -> UserAPIKeyAuth:
    async def built(**_: object) -> UserAPIKeyAuth:
        return authenticated

    async def allowed(**_: object) -> None:
        return None

    async def nothing(**_: object) -> None:
        return None

    monkeypatch.setattr(auth_module, "user_api_key_auth_builder", built)
    monkeypatch.setattr(auth_module, "run_pre_body_auth_checks", nothing)
    monkeypatch.setattr(auth_module, "_authorize_authenticated_request", allowed)
    request: Final = _request()

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b""}

    request._receive = receive
    return asyncio.run(auth_module.user_api_key_auth(request, "stub-key", None, None, None, None, None))


def test_auth_hands_the_handler_the_permissions(database: FakeDatabase, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _through_auth(monkeypatch, _caller()).role_permissions == {Permission.GUARDRAIL_TEST}


def test_with_the_switch_off_auth_hands_on_the_very_object_it_built(
    database: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, None)

    async def never(request: Request, caller: UserAPIKeyAuth) -> UserAPIKeyAuth:
        raise AssertionError("roles were asked for with the switch off")

    monkeypatch.setattr(auth_module, "with_role_permissions", never)
    authenticated: Final = _caller()
    assert _through_auth(monkeypatch, authenticated) is authenticated
    assert database.reads == []


def test_with_the_switch_off_the_route_check_is_mains_own_function(
    database: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    switch_roles(monkeypatch, None)
    caller: Final = _attached(_caller())
    assert widened_by_roles(_rule, _request(), caller) is _rule
    assert database.reads == []


def test_a_key_limited_to_some_routes_gets_no_guardrail_write_from_a_role(database: FakeDatabase) -> None:
    database.rows = ({"role_id": "writer", "permissions": [each.value for each in Permission]},)
    granted: Final = _attached(_caller(allowed_routes=["/guardrails/*"])).role_permissions
    assert sorted(each for each in granted if each.startswith("guardrail.")) == []


@pytest.mark.parametrize(
    "needs, refusal",
    [
        (NeedsProxyAdmin(), "Only a proxy admin can do this. No role includes it."),
        (
            NeedsPermissions(frozenset({Permission.GUARDRAIL_UPDATE, Permission.GUARDRAIL_CREATE})),
            "Your roles do not include this. Missing: guardrail.create, guardrail.update",
        ),
    ],
)
def test_require_says_what_is_missing(needs: Needs, refusal: str) -> None:
    with pytest.raises(HTTPException) as refused:
        require(_caller(), needs)
    assert (refused.value.status_code, refused.value.detail) == (403, {"error": refusal})
    require(_caller(user_role=LitellmUserRoles.PROXY_ADMIN), needs)


def test_require_passes_a_caller_who_holds_everything_needed() -> None:
    holder: Final = _caller().with_role_permissions(frozenset({Permission.GUARDRAIL_CREATE}))
    assert require(holder, NeedsPermissions(frozenset({Permission.GUARDRAIL_CREATE}))) is None
