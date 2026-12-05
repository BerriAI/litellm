import asyncio
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import orjson
import pytest
from starlette.requests import Request

import litellm
from litellm import Router
from litellm.integrations.custom_logger import CustomLogger
from litellm.proxy._types import ModelAccessDeniedProxyException, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.candidate_model_access import (
    refuse_ungranted_deployment_selector,
    router_candidate_access_check,
)
from litellm.proxy.auth.deployment_selector_policy import (
    has_name_dependent_protection,
    refuse_ambiguous_model_policy,
    refuse_ambiguous_protected_selector,
    request_deployment_selector,
    with_request_deployment_selector,
)
from litellm.proxy.auth.user_api_key_auth import resolve_deployment_selector
from litellm.proxy.common_utils.http_parsing_utils import get_client_requested_model
from litellm.proxy.hooks.model_max_budget_limiter import (
    _requested_model_name,  # pyright: ignore[reportPrivateUsage]  # the name the model budget charge is keyed by
)
from litellm.proxy.policy_engine.attachment_registry import get_attachment_registry
from litellm.proxy.policy_engine.policy_registry import get_policy_registry
from litellm.proxy.request_auth_context import REQUEST_AUTH
from litellm.router_api import RoutingContext
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth, CustomerScopeAuth
from litellm.types.proxy.auth.user_api_key_auth import DeploymentSelector
from litellm.types.proxy.policy_engine import PolicyMatchContext

SHARED: Final = "openai/shared"
OTHER: Final = "openai/other"
ROUTE: Final = "/v1/chat/completions"
BUDGET: Final = {"budget_limit": 1.0, "time_period": "1d"}


def _deployment(name: str, model: str, model_id: str, access_group: str, **params: object) -> dict[str, object]:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_key": "k", "mock_response": model_id, **params},
        "model_info": {"id": model_id, "access_groups": [access_group]},
    }


def _router(*deployments: dict[str, object]) -> Router:
    return Router(model_list=list(deployments), candidate_access_check=router_candidate_access_check)


def _two_names(**params: object) -> Router:
    return _router(
        _deployment("name-a", SHARED, "a-shared", "group-a", **params),
        _deployment("name-a", OTHER, "a-other", "group-a", **params),
        _deployment("name-b", SHARED, "b-shared", "group-b", **params),
    )


@pytest.mark.parametrize("callback", ["dynamic_rate_limiter", "dynamic_rate_limiter_v3"])
@pytest.mark.parametrize("capacity", [{"rpm": 20}, {"tpm": 400}])
def test_public_model_capacity_is_a_protection_only_with_the_dynamic_limiter(
    callback: str, capacity: dict[str, int]
) -> None:
    router: Final = _router(_deployment("public", SHARED, "shared", "group", **capacity))
    key: Final = UserAPIKeyAuth(models=["group"])
    assert not has_name_dependent_protection("public", key, router)
    litellm.logging_callback_manager.add_litellm_callback(callback)
    try:
        assert has_name_dependent_protection("public", key, router)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(callback, require_self=True)


def _chat_request(
    model: str | None, route: str = ROUTE, path_params: Mapping[str, str] | None = None
) -> tuple[Request, dict[str, object]]:
    body: Final[dict[str, object]] = {
        **({} if model is None else {"model": model}),
        "messages": [{"role": "user", "content": "hi"}],
    }
    raw: Final = orjson.dumps(body)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": raw, "more_body": False}

    scope: Final = {
        "type": "http",
        "method": "POST",
        "path": route,
        "headers": [(b"content-type", b"application/json")],
        "query_string": b"",
        "parsed_body": (tuple(body), body),
        **({} if path_params is None else {"path_params": dict(path_params)}),
    }
    return Request(scope, receive), body


@dataclass(slots=True)
class _ModelBudgets:
    spent: frozenset[str] = frozenset()
    checked: list[tuple[str, str]] = field(default_factory=list)  # mutable-ok: records the budget checks made

    def _check(self, entity: str, model: str) -> bool:
        self.checked.append((entity, model))
        if model in self.spent:
            raise litellm.BudgetExceededError(current_cost=2.0, max_budget=1.0)
        return True

    async def is_key_within_model_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> bool:
        return self._check("key", model)

    async def get_fallback_model_within_budget(self, user_api_key_dict: UserAPIKeyAuth, model: str) -> str | None:
        return None

    async def is_user_within_model_budget(
        self, user_id: str, user_model_max_budget: Mapping[str, object], model: str, team_id: str | None = None
    ) -> bool:
        return self._check("user", model)


async def _resolve(
    token: UserAPIKeyAuth,
    model: str | None,
    router: Router,
    budgets: _ModelBudgets | None = None,
    route: str = ROUTE,
    path_params: Mapping[str, str] | None = None,
) -> tuple[Request, dict[str, object]]:
    request, body = _chat_request(model, route, path_params)
    await resolve_deployment_selector(
        token,
        request,
        body,
        route,
        router,
        None,
        budgets or _ModelBudgets(),  # pyright: ignore[reportArgumentType]  # a recording double of the model budget limiter
    )
    return request, body


@pytest.mark.asyncio
async def test_a_litellm_model_reached_through_one_public_name_is_served_and_budgeted_as_that_name() -> None:
    token: Final = UserAPIKeyAuth(
        api_key="hashed",
        token="hashed",
        models=["group-a"],
        team_id="a-team",
        team_models=["group-a"],
        model_max_budget={"name-a": BUDGET},
        user_id="owner",
        user_model_max_budget={"name-a": BUDGET},
    )
    budgets: Final = _ModelBudgets()

    request, body = await _resolve(token, SHARED, _two_names(guardrails=["pii"]), budgets)

    assert body["model"] == "name-a"
    assert budgets.checked == [("key", "name-a"), ("user", "name-a")]
    assert request_deployment_selector(request) == DeploymentSelector(litellm_model=SHARED, public_names=("name-a",))
    assert get_client_requested_model(request) == SHARED
    assert token.deployment_selector is None, "the selector is request state and must not land on a shared identity"


@pytest.mark.asyncio
async def test_a_litellm_model_is_refused_on_the_spent_budget_of_its_one_public_name() -> None:
    token: Final = UserAPIKeyAuth(
        api_key="hashed", token="hashed", models=["group-a"], model_max_budget={"name-a": BUDGET}
    )

    with pytest.raises(litellm.BudgetExceededError):
        await _resolve(token, SHARED, _two_names(), _ModelBudgets(spent=frozenset({"name-a"})))


@pytest.mark.asyncio
async def test_several_public_names_leave_the_request_as_sent_and_are_recorded_for_the_protection_check() -> None:
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a", "group-b"])

    request, body = await _resolve(token, SHARED, _two_names())

    assert body["model"] == SHARED
    assert request_deployment_selector(request) == DeploymentSelector(
        litellm_model=SHARED, public_names=("name-a", "name-b")
    )


@pytest.mark.asyncio
async def test_a_litellm_model_with_no_deployment_the_caller_may_use_is_denied() -> None:
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-c"])

    with pytest.raises(ModelAccessDeniedProxyException) as denied:
        await _resolve(token, SHARED, _two_names())

    assert denied.value.code == "403"
    assert "name-a" not in denied.value.message and "name-b" not in denied.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("also_in_body", (False, True))
async def test_a_litellm_model_named_in_the_url_is_served_as_its_one_public_name(also_in_body: bool) -> None:
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])
    deployed: Final = "shared-deployment"
    router: Final = _router(
        _deployment("name-a", deployed, "a-shared", "group-a", custom_llm_provider="openai"),
        _deployment("name-b", deployed, "b-shared", "group-b", custom_llm_provider="openai"),
    )
    route: Final = f"/openai/deployments/{deployed}/chat/completions"

    request, body = await _resolve(
        token, deployed if also_in_body else None, router, route=route, path_params={"model": deployed}
    )

    assert (body["model"], request.path_params["model"]) == ("name-a", "name-a")
    assert request_deployment_selector(request) == DeploymentSelector(litellm_model=deployed, public_names=("name-a",))


@pytest.mark.asyncio
async def test_a_litellm_model_on_a_request_that_cannot_be_renamed_is_refused_without_the_ambiguity_wording() -> None:
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])

    with pytest.raises(ProxyException) as refused:
        await _resolve(token, SHARED, _two_names(), path_params={"endpoint": "v1/chat/completions"})

    assert refused.value.code == "403"
    assert "cannot be served under that name" in refused.value.message
    assert "more than one model name" not in refused.value.message
    assert "name-a" not in refused.value.message


@pytest.mark.asyncio
async def test_an_agent_caller_keeps_its_denial_for_a_litellm_model_it_was_not_granted() -> None:
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])
    token.invoked_agent_id = "agent-1"

    with pytest.raises(ModelAccessDeniedProxyException):
        await _resolve(token, SHARED, _two_names())


@pytest.mark.asyncio
async def test_a_request_served_as_its_public_name_is_refused_where_dispatch_cannot_keep_it_on_the_named_model() -> (
    None
):
    shared_identity: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])
    request, body = await _resolve(shared_identity, SHARED, _two_names())
    request_auth: Final = with_request_deployment_selector(shared_identity, request)

    with pytest.raises(ProxyException) as refused:
        await refuse_ungranted_deployment_selector({"model": body["model"]}, request_auth, _two_names())

    assert refused.value.code == "403"
    await refuse_ungranted_deployment_selector({"model": "name-a"}, shared_identity, _two_names())


@pytest.mark.asyncio
async def test_a_deployment_of_another_team_is_not_a_name_the_caller_reaches_the_model_through() -> None:
    router: Final = _router(
        _deployment("name-a", SHARED, "a-shared", "group-a"),
        {
            "model_name": "name-b",
            "litellm_params": {"model": SHARED, "api_key": "k"},
            "model_info": {"id": "b-shared", "access_groups": ["group-a"], "team_id": "other-team"},
        },
    )
    token: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"], team_id="my-team", team_models=["group-a"])

    request, body = await _resolve(token, SHARED, router)

    assert body["model"] == "name-a"
    assert request_deployment_selector(request) == DeploymentSelector(litellm_model=SHARED, public_names=("name-a",))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("models", "requested"),
    [
        pytest.param([], SHARED, id="an unrestricted key naming the litellm model"),
        pytest.param([SHARED], SHARED, id="a key granted the litellm model itself"),
        pytest.param(["group-a"], "name-a", id="a public name"),
        pytest.param(["group-a"], "openai/unknown", id="a name no deployment has"),
    ],
)
async def test_a_request_that_needs_no_public_name_is_left_untouched(models: list[str], requested: str) -> None:
    budgets: Final = _ModelBudgets()

    request, body = await _resolve(UserAPIKeyAuth(api_key="hashed", models=models), requested, _two_names(), budgets)

    assert body["model"] == requested
    assert request_deployment_selector(request) is None
    assert budgets.checked == []
    assert get_client_requested_model(request) is None


@pytest.fixture
def policies() -> Iterator[None]:
    get_policy_registry().load_policies({"model-policy": {"guardrails": {"add": ["pii"]}}})
    yield
    get_policy_registry().clear()
    get_attachment_registry().clear()


BOTH: Final = DeploymentSelector(litellm_model=SHARED, public_names=("name-a", "name-b"))


def _key(**fields: object) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="hashed", models=["group-a", "group-b"], **fields)


def _customer_key(scope: CustomerScopeAuth) -> UserAPIKeyAuth:
    return _key(customer_hierarchy=CustomerHierarchyAuth(scopes=(scope,)))


async def _no_budgeted_groups(names: Sequence[str]) -> Sequence[str]:
    return ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token", "router"),
    [
        pytest.param(_key(), _two_names(guardrails=["pii"]), id="the same guardrail on both names"),
        pytest.param(
            _customer_key(CustomerScopeAuth(key="customer_org", entity_id="org", model_rpm_limit={"name-a": 3})),
            _two_names(),
            id="customer organization rpm on the first public name",
        ),
        pytest.param(
            _customer_key(CustomerScopeAuth(key="app", entity_id="app", model_tpm_limit={"name-b": 300})),
            _two_names(),
            id="app tpm on the second public name",
        ),
        pytest.param(_key(model_max_budget={"name-*": BUDGET}), _two_names(), id="one budget account for both names"),
        pytest.param(_key(model_max_budget={"name-b": BUDGET}), _two_names(), id="a key budget on one name"),
        pytest.param(_key(model_max_budget={"name-b": {"rpm_limit": 5}}), _two_names(), id="rpm-only budget entry"),
        pytest.param(_key(user_model_max_budget={"name-a": BUDGET}), _two_names(), id="a user budget on one name"),
        pytest.param(
            _key(tag_model_max_budgets={"tag": {"name-a": BUDGET}}), _two_names(), id="a tag budget on one name"
        ),
        pytest.param(_key(metadata={"model_rpm_limit": {"name-a": 5}}), _two_names(), id="a key rpm limit on one name"),
        pytest.param(
            _key(team_metadata={"model_tpm_limit": {"name-b": 5}}), _two_names(), id="a team tpm limit on one name"
        ),
    ],
)
async def test_several_public_names_are_refused_when_a_control_is_set_on_one_of_them(
    token: UserAPIKeyAuth, router: Router
) -> None:
    with pytest.raises(ProxyException) as refused:
        await refuse_ambiguous_protected_selector(BOTH, token, router, (), _no_budgeted_groups)

    assert refused.value.code == "403"
    assert "name-a" not in refused.value.message and "name-b" not in refused.value.message


async def _one_group_budget_for_both_names(names: Sequence[str]) -> Sequence[str]:
    return ("group-ab",) if set(names) == {"name-a", "name-b"} else ()


async def _unreadable_group_budgets(names: Sequence[str]) -> Sequence[str]:
    raise RuntimeError("budget store unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "budgeted_groups",
    [
        pytest.param(_one_group_budget_for_both_names, id="one access group budget the names share"),
        pytest.param(_unreadable_group_budgets, id="access group budgets that cannot be read"),
    ],
)
async def test_several_public_names_are_refused_when_an_access_group_that_grants_them_has_a_budget(
    budgeted_groups: Callable[[Sequence[str]], Awaitable[Sequence[str]]],
) -> None:
    with pytest.raises(ProxyException) as refused:
        await refuse_ambiguous_protected_selector(BOTH, _key(), _two_names(), (), budgeted_groups)

    assert refused.value.code == "403"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selector", "token", "router", "expected_denial"),
    [
        pytest.param(BOTH, _key(), _two_names(), None, id="no control on either name"),
        pytest.param(
            BOTH,
            _customer_key(CustomerScopeAuth(key="customer_org", entity_id="org", model_rpm_limit={"name-c": 3})),
            _two_names(),
            None,
            id="customer rate limit only on an unrelated public name",
        ),
        pytest.param(
            BOTH, _key(model_max_budget={"name-c": BUDGET}), _two_names(), None, id="a budget on another name"
        ),
        pytest.param(
            BOTH,
            _key(metadata={"model_rpm_limit": {"name-c": 5}}),
            _two_names(),
            None,
            id="an rpm limit on another name",
        ),
        pytest.param(
            BOTH,
            _key(),
            _router(
                _deployment("name-a", SHARED, "a-shared", "group-a"),
                _deployment("name-b", SHARED, "b-shared", "group-b"),
                _deployment("name-c", OTHER, "c-other", "group-c", guardrails=["pii"]),
            ),
            None,
            id="a guardrail on another name",
        ),
        pytest.param(
            DeploymentSelector(litellm_model=SHARED, public_names=("name-a",)),
            _key(model_max_budget={"name-a": BUDGET}),
            _two_names(guardrails=["pii"]),
            None,
            id="one public name, which its own controls already cover",
        ),
        pytest.param(None, _key(model_max_budget={"name-a": BUDGET}), _two_names(), None, id="no litellm model named"),
        pytest.param(BOTH, _key(model_max_budget={"name-b": BUDGET}), _two_names(), "403", id="budget on second name"),
    ],
)
async def test_selector_refusal_depends_on_protections_on_accessible_names(
    selector: DeploymentSelector | None, token: UserAPIKeyAuth, router: Router, expected_denial: str | None
) -> None:
    if expected_denial is None:
        await refuse_ambiguous_protected_selector(selector, token, router, (), _no_budgeted_groups)
        return
    with pytest.raises(ProxyException) as refused:
        await refuse_ambiguous_protected_selector(selector, token, router, (), _no_budgeted_groups)
    assert refused.value.code == expected_denial


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("attachment", "refused"),
    [
        pytest.param({"policy": "model-policy", "models": ["name-a"]}, True, id="a policy attached to one name"),
        pytest.param({"policy": "model-policy", "models": ["name-c"]}, False, id="a policy attached to another name"),
        pytest.param({"policy": "model-policy", "scope": "*"}, False, id="a policy attached to every request"),
    ],
)
@pytest.mark.usefixtures("policies")
async def test_several_public_names_are_refused_only_for_a_policy_that_applies_to_one_of_them(
    attachment: dict[str, object], refused: bool
) -> None:
    get_attachment_registry().load_attachments([attachment])
    check: Final = refuse_ambiguous_protected_selector(BOTH, _key(), _two_names(), (), _no_budgeted_groups)

    if not refused:
        await check
        return
    with pytest.raises(ProxyException):
        await check


@pytest.mark.parametrize(
    ("tags", "refused"),
    [
        pytest.param(["prod"], True, id="the request carries the tag the policy is attached to"),
        pytest.param(None, False, id="the request carries no tag"),
        pytest.param(["dev"], False, id="the request carries another tag"),
    ],
)
@pytest.mark.usefixtures("policies")
def test_a_policy_on_one_name_and_one_tag_refuses_several_names_only_for_a_request_with_that_tag(
    tags: list[str] | None, refused: bool
) -> None:
    get_attachment_registry().load_attachments([{"policy": "model-policy", "models": ["name-a"], "tags": ["prod"]}])
    context: Final = PolicyMatchContext(team_alias=None, key_alias=None, model=SHARED, tags=tags)

    if not refused:
        refuse_ambiguous_model_policy(BOTH, context)
        return
    with pytest.raises(ProxyException):
        refuse_ambiguous_model_policy(BOTH, context)


@pytest.mark.asyncio
async def test_a_call_without_auth_metadata_stays_on_the_named_model_of_the_requests_own_public_name() -> None:
    shared_identity: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])
    request, body = await _resolve(shared_identity, SHARED, _two_names())
    router: Final = _two_names()
    messages: Final = [{"role": "user", "content": "hi"}]
    ambient: Final = REQUEST_AUTH.set(with_request_deployment_selector(shared_identity, request))
    try:
        own_name: Final = {
            _served_by(await router.acompletion(model=str(body["model"]), messages=messages)) for _ in range(12)
        }
        other_name: Final = {_served_by(await router.acompletion(model="name-b", messages=messages))}
    finally:
        REQUEST_AUTH.reset(ambient)
    without_request: Final = {
        _served_by(await router.acompletion(model="name-a", messages=messages)) for _ in range(24)
    }

    assert own_name == {"a-shared"}
    assert other_name == {"b-shared"}, "the request's selector must not touch a call for another model"
    assert without_request == {"a-shared", "a-other"}, "a call outside the request keeps the whole group"


@pytest.mark.asyncio
async def test_sync_router_callback_in_an_event_loop_sees_the_request_caller() -> None:
    key: Final = UserAPIKeyAuth(models=["group-a"])
    request, body = await _resolve(key, SHARED, _two_names())
    caller: Final = with_request_deployment_selector(key, request)

    observed: Final[list[bool]] = []  # mutable-ok: records the caller seen by each authorization callback

    class CallerCheck:
        async def __call__(
            self, *, model: str, candidate_ids: Sequence[str], request_kwargs: Mapping[str, object], ctx: RoutingContext
        ) -> Sequence[str]:
            observed.append(REQUEST_AUTH.get() is caller)
            return candidate_ids

        def denied(self, model: str) -> Exception:
            return ValueError(model)

    router: Final = Router(
        model_list=[_deployment("name-a", SHARED, "a-shared", "group-a")], candidate_access_check=CallerCheck()
    )
    token: Final = REQUEST_AUTH.set(caller)
    try:
        response: Final = router.completion(model=str(body["model"]), messages=[{"role": "user", "content": "hi"}])
    finally:
        REQUEST_AUTH.reset(token)
    assert _served_by(response) == "a-shared"
    assert observed and all(observed)


class _ChargedNames(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.names: Final[list[str | None]] = []  # mutable-ok: records what each request is charged as

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        params: Final = kwargs["litellm_params"]
        assert isinstance(params, Mapping)
        self.names.append(_requested_model_name(params["metadata"], kwargs["standard_logging_object"]))  # pyright: ignore[reportArgumentType]  # the callback's untyped payload


def _served_by(response: object) -> str:
    return str(response.choices[0].message.content)  # pyright: ignore[reportAttributeAccessIssue]  # a ModelResponse


async def _charged_names(charged: _ChargedNames, count: int) -> Sequence[str | None]:
    for _ in range(500):
        if len(charged.names) >= count:
            return charged.names
        await asyncio.sleep(0.01)
    pytest.fail(f"only {len(charged.names)} of {count} requests reached the success callback")


@pytest.mark.asyncio
async def test_a_request_rewritten_to_its_public_name_routes_to_the_named_litellm_model_and_is_charged_as_the_name() -> (
    None
):
    shared_identity: Final = UserAPIKeyAuth(api_key="hashed", models=["group-a"])
    request, body = await _resolve(shared_identity, SHARED, _two_names())
    charged: Final = _ChargedNames()
    router: Final = _two_names()
    litellm.logging_callback_manager.add_litellm_callback(charged)
    try:
        request_auth: Final = with_request_deployment_selector(shared_identity, request)
        served: Final = {
            _served_by(
                await router.acompletion(
                    model=str(body["model"]),
                    messages=[{"role": "user", "content": "hi"}],
                    metadata={"user_api_key_auth": request_auth},
                )
            )
            for _ in range(12)
        }
        unpinned: Final = {
            _served_by(
                await router.acompletion(
                    model="name-a",
                    messages=[{"role": "user", "content": "hi"}],
                    metadata={"user_api_key_auth": shared_identity},
                )
            )
            for _ in range(24)
        }
        names: Final = await _charged_names(charged, 36)
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(charged, require_self=True)

    assert served == {"a-shared"}
    assert unpinned == {"a-shared", "a-other"}, "a request by the public name itself keeps the whole group"
    assert set(names) == {"name-a"}
    assert shared_identity.deployment_selector is None
