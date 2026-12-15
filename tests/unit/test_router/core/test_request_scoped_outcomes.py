"""
What a router records once its outcome callbacks left the process lists, on both cores:
``observe(request_scoped=True)``, the old ``serve_through_request_logging()`` and ``retire()`` take
them off, and ``observe(logging_obj)`` puts them back on one request's logging object. What the
Python router writes outside those callbacks goes on: ``make_call``'s usage, a refused pre-call
check's cooldown and a failed fallback hop's cooldown.
"""

import asyncio
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.router import Router
from litellm.router_core import RouterCore
from litellm.router_rust.core import RustCore
from tests.unit.test_router.core.endpoints_helpers import EndpointHost
from tests.unit.test_router.core.retries_health_helpers import (
    MESSAGES,
    MakeCore,
    attempt,
    attempt_sync,
    cooled_down,
    fresh,
    model_scope,
    usage_since,
)
from tests.unit.test_router.core.scripted_host import Call, deployment, rate_limit, server_error
from tests.unit.test_router.core.streaming_helpers import (
    chat_stream,
    collect_texts,
    collect_texts_sync,
    request_logging,
)
from tests.unit.test_router.core.test_gaps_l8400_precall import (
    _itpm_turn_refusal,  # pyright: ignore[reportPrivateUsage]  # the router's own ITPM refusal, room left or not
)

USAGE: Final = {"prompt_tokens": 4, "completion_tokens": 8, "total_tokens": 12}


class RequestLoggingHost(EndpointHost):
    """``EndpointHost`` that logs on a request's logging object as litellm does: its first failure
    alone runs the failure callbacks, and what ``_core_bind_to_request_logging`` put on the object
    runs beside the process lists. A stream logs a failure through its own copy of the object, so
    only an attempt's failure marks it."""

    __slots__ = ()

    async def _answer_async(self, op: str, args: tuple[object, ...], kwargs: Mapping[str, object]) -> object:
        logging_obj: Final = kwargs.get("litellm_logging_obj")
        if not isinstance(logging_obj, LiteLLMLogging):
            return await super()._answer_async(op, args, kwargs)
        details: Final = logging_obj.model_call_details
        details["current_attempt_api_call_start_time"] = object()
        try:
            return await super()._answer_async(op, args, kwargs)
        except Exception:
            if details.get("has_logged_async_failure") is not True:
                details["has_logged_async_failure"] = True
                details["async_failure_logged_attempt"] = details.get("current_attempt_api_call_start_time")
            raise

    async def log_async(self, call: Call, error: BaseException | None, response: object) -> None:
        logging_obj: Final = call.kwargs.get("litellm_logging_obj")
        if not isinstance(logging_obj, LiteLLMLogging):
            await super().log_async(call, error, response)
            return
        if error is not None and logging_obj.model_call_details.get("has_logged_async_failure") is True:
            return
        await super().log_async(call, error, response)
        logged: Final = self._logging_kwargs(call, error, response)
        if error is not None:
            for callback in _functions(logging_obj.dynamic_failure_callbacks):
                _ = callback(logged, None, 0.0, 0.0)
            for callback in _functions(logging_obj.dynamic_async_failure_callbacks):
                await callback(logged, None, 0.0, 0.0)  # pyright: ignore[reportGeneralTypeIssues]  # an async callback
            return
        for callback in _functions(logging_obj.dynamic_async_success_callbacks):
            await callback(logged, response, 0.0, 0.0)  # pyright: ignore[reportGeneralTypeIssues]  # an async callback

    def log_sync(self, call: Call, error: BaseException | None, response: object) -> None:
        super().log_sync(call, error, response)
        logging_obj: Final = call.kwargs.get("litellm_logging_obj")
        if error is None or not isinstance(logging_obj, LiteLLMLogging):
            return
        logged: Final = self._logging_kwargs(call, error, response)
        for callback in _functions(logging_obj.dynamic_failure_callbacks):
            _ = callback(logged, None, 0.0, 0.0)


def _functions(callbacks: Iterable[object] | None) -> tuple[Callable[..., object], ...]:
    """The function callbacks of a logging object's list; a ``CustomLogger`` logs on its own hooks."""
    return tuple(
        callback for callback in callbacks or () if callable(callback) and not isinstance(callback, CustomLogger)
    )


@pytest.fixture
def host() -> RequestLoggingHost:
    return RequestLoggingHost()


def observed(core: RouterCore) -> None:
    _ = core.observe(request_scoped=True)  # pyright: ignore[reportCallIssue]  # every core takes it


def through_the_old_member(core: RouterCore) -> None:
    router: Final = Router.__new__(Router)
    router._attach(core)  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue, reportUnknownMemberType]  # as Router.from_config attaches it
    with pytest.warns(DeprecationWarning, match=r"Router\.serve_through_request_logging is deprecated"):
        router.serve_through_request_logging()


def retired(core: RouterCore) -> None:
    core.retire()


RELEASES: Final = pytest.mark.parametrize(
    "release", [observed, through_the_old_member, retired], ids=["observe", "old-member", "retire"]
)


def weighted_pair(make_core: MakeCore, **limits: object) -> RouterCore:  # kwargs-ok: both deployments' params
    """``d1`` takes every pick while it is not cooling down, and one failure cools it."""
    return make_core(
        model_list=[deployment("g", "d1", weight=1, **limits), deployment("g", "d2", weight=0, **limits)],
        num_retries=0,
        allowed_fails=0,
    )


def successes(core: RouterCore, deployment_id: str) -> object:
    return core.health().store.get_cache(f"{deployment_id}:successes", local_only=True)


async def settle() -> None:
    """Wait for the logging and recording tasks a finished stream scheduled, and any tasks they schedule."""
    while pending := asyncio.all_tasks() - {asyncio.current_task()}:
        _, still_running = await asyncio.wait(pending, timeout=5)
        assert not still_running, still_running


# --- a router still on the process lists ------------------------------------------------------


async def test_a_router_on_the_lists_cools_a_failing_deployment_and_moves_on(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    core: Final = weighted_pair(make_core)
    host.answer("openai/d1", fresh(server_error))

    first: Final = await attempt(core, disable_fallbacks=True)
    second: Final = await attempt(core, disable_fallbacks=True)

    assert isinstance(first, litellm.InternalServerError)
    assert not isinstance(second, Exception)
    assert host.deployments_called() == ["d1", "d2"]
    assert list(cooled_down(core, ["d1", "d2"])) == ["d1"]
    assert core.health().failures_this_minute("d1") == 1
    assert successes(core, "d2") == 1


async def test_a_binding_changes_nothing_on_a_router_on_the_lists(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    core: Final = weighted_pair(make_core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    _ = attempt_sync(core, litellm_logging_obj=bound)

    assert successes(core, "d1") == 1


# --- released, with no binding ------------------------------------------------------------------


@RELEASES
async def test_a_failing_deployment_never_cools_and_the_next_call_returns_to_it(
    make_core: MakeCore, host: RequestLoggingHost, release: Callable[[RouterCore], None]
) -> None:
    core: Final = weighted_pair(make_core)
    host.answer("openai/d1", fresh(server_error))
    release(core)

    first: Final = await attempt(core, disable_fallbacks=True)
    second: Final = await attempt(core, disable_fallbacks=True)

    assert isinstance(first, litellm.InternalServerError)
    assert isinstance(second, litellm.InternalServerError)
    assert host.deployments_called() == ["d1", "d1"]
    assert cooled_down(core, ["d1", "d2"]) == {}
    assert core.health().failures_this_minute("d1") == 0
    assert await core.health().usage("g") == (None, None)


@RELEASES
async def test_a_retry_goes_back_to_the_failing_deployment(
    make_core: MakeCore, host: RequestLoggingHost, release: Callable[[RouterCore], None]
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "d1", weight=1), deployment("g", "d2", weight=0)], num_retries=1
    )
    host.answer("openai/d1", fresh(rate_limit))
    release(core)

    answered: Final = await attempt(core)

    assert isinstance(answered, litellm.RateLimitError)
    assert host.deployments_called() == ["d1", "d1"]
    assert cooled_down(core, ["d1", "d2"]) == {}


@RELEASES
def test_a_sync_failure_records_nothing(
    make_core: MakeCore, host: RequestLoggingHost, release: Callable[[RouterCore], None]
) -> None:
    core: Final = weighted_pair(make_core)
    host.answer("openai/d1", fresh(server_error))
    release(core)

    answered: Final = attempt_sync(core)

    assert isinstance(answered, litellm.InternalServerError)
    assert cooled_down(core, ["d1", "d2"]) == {}
    assert core.health().failures_this_minute("d1") == 0


@RELEASES
async def test_a_success_counts_its_usage_and_no_success(
    make_core: MakeCore,
    host: RequestLoggingHost,
    release: Callable[[RouterCore], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: Final = datetime.now(timezone.utc)
    core: Final = weighted_pair(make_core, rpm=100)
    release(core)

    answered: Final = await attempt(core)

    assert not isinstance(answered, Exception)
    assert successes(core, "d1") is None
    assert await usage_since(core, monkeypatch, "g", started) == (10, 1)


@RELEASES
async def test_a_sync_success_counts_its_usage_and_no_success(
    make_core: MakeCore,
    host: RequestLoggingHost,
    release: Callable[[RouterCore], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: Final = datetime.now(timezone.utc)
    core: Final = weighted_pair(make_core, rpm=100)
    release(core)

    answered: Final = attempt_sync(core)

    assert not isinstance(answered, Exception)
    assert successes(core, "d1") is None
    assert await usage_since(core, monkeypatch, "g", started) == (10, 1)


async def test_an_endpoint_outside_make_call_counts_no_usage(make_core: MakeCore, host: RequestLoggingHost) -> None:
    """``amoderation`` makes one attempt, outside ``make_call``: only the success callback counts it."""
    core: Final = make_core(model_list=[deployment("g", "d1", rpm=100)], num_retries=0)
    observed(core)

    _ = await core.amoderation(model="g", input="x")  # pyright: ignore[reportAttributeAccessIssue]  # every core serves it

    assert await core.health().usage("g") == (None, None)


@RELEASES
async def test_a_stream_counts_its_request_when_it_opens_and_nothing_when_it_ends(
    make_core: MakeCore,
    host: RequestLoggingHost,
    release: Callable[[RouterCore], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: Final = datetime.now(timezone.utc)
    host.answer("openai/d1", chat_stream("hello", usage=USAGE, logged=True))
    core: Final = weighted_pair(make_core, rpm=100)
    release(core)

    stream: Final = await core.acompletion(model="g", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
    _ = await collect_texts(stream)
    await settle()

    assert successes(core, "d1") is None
    assert await usage_since(core, monkeypatch, "g", started) == (0, 1)


@RELEASES
async def test_a_stream_failing_after_content_records_nothing(
    make_core: MakeCore, host: RequestLoggingHost, release: Callable[[RouterCore], None]
) -> None:
    host.answer("openai/d1", chat_stream("partial", error=rate_limit(message="mid stream"), logged=True))
    core: Final = weighted_pair(make_core)
    release(core)

    stream: Final = await core.acompletion(model="g", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
    with pytest.raises(litellm.RateLimitError, match="mid stream"):
        _ = await collect_texts(stream)
    await settle()

    assert cooled_down(core, ["d1", "d2"]) == {}
    assert core.health().failures_this_minute("d1") == 0


# --- what goes on outside the callbacks ------------------------------------------------------------


class RefusesEveryDeployment(CustomLogger):
    async def async_pre_call_check(self, deployment: object, parent_otel_span: object) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]  # any deployment
        raise rate_limit()


@RELEASES
async def test_a_refused_pre_call_check_still_cools_the_deployment(
    make_core: MakeCore, host: RequestLoggingHost, release: Callable[[RouterCore], None]
) -> None:
    core: Final = weighted_pair(make_core)
    release(core)
    host.callback_list("callbacks").append(RefusesEveryDeployment())

    _ = await attempt(core, disable_fallbacks=True)

    assert list(cooled_down(core, ["d1", "d2"])) == ["d1"]
    assert core.health().failures_this_minute("d1") == 0


def wildcard_pair() -> list[dict[str, object]]:  # mutable-ok: model_list entries
    """Two ``anthropic/*`` deployments: ``w1`` takes every pick it is offered."""
    return [
        deployment("anthropic/*", "w1", "anthropic/*", weight=1),
        deployment("anthropic/*", "w2", "anthropic/*", weight=0),
    ]


async def test_a_refused_pre_call_check_cools_a_wildcard_deployment_for_its_model_alone(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    core: Final = make_core(model_list=wildcard_pair(), num_retries=0)
    observed(core)
    host.callback_list("callbacks").append(RefusesEveryDeployment())

    _ = await attempt(core, "anthropic/claude-a", disable_fallbacks=True)

    scope: Final = model_scope("w1", "anthropic/claude-a")
    each_scope: Final = ["w1", scope, "w2", model_scope("w2", "anthropic/claude-a")]
    assert list(cooled_down(core, each_scope)) == [scope]


async def test_a_failed_fallback_hop_on_a_shared_logging_object_is_still_counted(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    """The first failure logs through no callback, yet blocks the object for the hops, and a blocked
    hop records through ``_trigger_cooldown_for_failed_deployment``."""
    core: Final = make_core(
        model_list=[deployment("a", "a"), deployment("b", "b"), deployment("c", "c")],
        fallbacks=[{"a": ["b"]}, {"b": ["c"]}],
        num_retries=0,
    )
    observed(core)
    host.answer("*", fresh(server_error))

    _ = await attempt(core, "a", litellm_logging_obj=request_logging())

    assert core.health().failures_this_minute("a") == 0
    assert core.health().failures_this_minute("b") == 1
    assert core.health().failures_this_minute("c") == 1


async def test_a_failed_fallback_hop_on_a_shared_logging_object_cools_a_wildcard_deployment_for_its_model_alone(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    core: Final = make_core(
        model_list=[deployment("a", "a"), *wildcard_pair()],
        fallbacks=[{"a": ["anthropic/claude-a"]}],
        num_retries=0,
    )
    observed(core)
    host.answer("*", fresh(rate_limit))

    _ = await attempt(core, "a", litellm_logging_obj=request_logging())

    scope: Final = model_scope("w1", "anthropic/claude-a")
    each_scope: Final = ["w1", scope, "w2", model_scope("w2", "anthropic/claude-a")]
    assert list(cooled_down(core, each_scope)) == [scope]


class RepointsTheDeploymentItChecks(CustomLogger):
    """Points the deployment its pre-call check is handed at claude-b, after the router built the call for claude-a
    from it, as a check that edits the deployment it gets can. ``refuses`` then refuses the attempt."""

    def __init__(self, refuses: bool) -> None:
        super().__init__()
        self.refuses: Final = refuses

    async def async_pre_call_check(self, deployment: dict[str, dict[str, object]], parent_otel_span: object) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]  # mutable-ok: the dict the router hands the check
        deployment["litellm_params"]["model"] = "anthropic/claude-b"
        if self.refuses:
            raise rate_limit()


async def _fail_after_the_check_repoints(core: RouterCore, host: RequestLoggingHost, surface: str) -> None:
    host.callback_list("callbacks").append(RepointsTheDeploymentItChecks(refuses=surface == "refused"))
    match surface:
        case "refused":
            _ = await attempt(core, "anthropic/claude-a", disable_fallbacks=True)
        case "answer":
            host.answer("anthropic/claude-a", rate_limit())
            _ = await attempt(core, "anthropic/claude-a")
        case _:
            host.answer("anthropic/claude-a", chat_stream("content", error=rate_limit(), logged=True))
            stream: Final = await core.acompletion(model="anthropic/claude-a", messages=MESSAGES, stream=True)  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
            with pytest.raises(litellm.RateLimitError):
                _ = await collect_texts(stream)
    await settle()


@pytest.mark.parametrize("surface", ["answer", "stream-event", "refused"])
async def test_a_pre_call_check_that_edits_the_deployment_never_moves_the_cooldown_off_the_model_sent(
    make_core: MakeCore, host: RequestLoggingHost, surface: str
) -> None:
    core: Final = make_core(model_list=wildcard_pair(), num_retries=0)

    await _fail_after_the_check_repoints(core, host, surface)

    sent: Final = model_scope("w1", "anthropic/claude-a")
    each_scope: Final = ["w1", sent, model_scope("w1", "anthropic/claude-b"), "w2"]
    assert [call.model for call in host.calls] == ([] if surface == "refused" else ["anthropic/claude-a"])
    assert list(cooled_down(core, each_scope)) == [sent]


class RefusesTheWildcardDeployment(CustomLogger):
    def __init__(self, refusal: Callable[[], Exception] = rate_limit) -> None:
        super().__init__()
        self.refusal: Final = refusal

    async def async_pre_call_check(
        self, deployment: Mapping[str, Mapping[str, object]], parent_otel_span: object
    ) -> None:  # pyright: ignore[reportIncompatibleMethodOverride]  # any deployment
        if deployment["model_info"]["id"] == "w1":
            raise self.refusal()


def refused_after_two_failed_hops(
    make_core: MakeCore, host: RequestLoggingHost, refusal: Callable[[], Exception]
) -> RouterCore:
    """Hops s, then t, then the wildcard pair: the two provider hops fail first, so the request's shared logging
    object blocks the later hops' failure callbacks, then w1's pre-call check raises ``refusal()``."""
    core: Final = make_core(
        model_list=[deployment("s", "s"), deployment("t", "t"), *wildcard_pair()],
        fallbacks=[{"s": ["t", "anthropic/claude-a"]}],
        num_retries=0,
        allowed_fails=1,
    )
    observed(core)
    host.answer("*", fresh(server_error))
    host.callback_list("callbacks").append(RefusesTheWildcardDeployment(refusal))
    return core


async def test_a_refused_fallback_hop_on_a_shared_logging_object_is_evaluated_once(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    """One failure is allowed: the first request's refusal leaves w1 serving claude-a and the second request's cools
    it. A refusal evaluated twice would cool w1 after the first request, and one never evaluated would never cool it."""
    core: Final = refused_after_two_failed_hops(make_core, host, rate_limit)
    scopes: Final = ["w1", model_scope("w1", "anthropic/claude-a")]

    _ = await attempt(core, "s", litellm_logging_obj=request_logging())
    after_one_refusal: Final = cooled_down(core, scopes)
    _ = await attempt(core, "s", litellm_logging_obj=request_logging())

    assert host.deployments_called()[:2] == ["s", "t"]
    assert (after_one_refusal, list(cooled_down(core, scopes))) == ({}, [model_scope("w1", "anthropic/claude-a")])


async def test_a_refused_fallback_hop_with_itpm_room_on_a_shared_logging_object_never_cools(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    """An ITPM refusal that leaves room for a smaller turn does not cool w1 at the attempt, and the failed hop's
    fallback cooldown does not cool it either: one failure is allowed, so two requests would cool w1 if it did."""
    itpm_refusal: Final = await _itpm_turn_refusal(99)
    core: Final = refused_after_two_failed_hops(make_core, host, lambda: itpm_refusal)

    _ = await attempt(core, "s", litellm_logging_obj=request_logging())
    _ = await attempt(core, "s", litellm_logging_obj=request_logging())

    assert host.deployments_called()[:2] == ["s", "t"]
    assert cooled_down(core, ["w1", model_scope("w1", "anthropic/claude-a")]) == {}


@pytest.mark.parametrize(
    "caller_metadata", [{}, {"litellm_metadata": {"trace_note": "kept"}}], ids=["no-metadata", "litellm-metadata"]
)
async def test_a_stream_failing_after_content_cools_a_wildcard_deployment_for_its_model_alone(
    make_core: MakeCore, host: RequestLoggingHost, caller_metadata: Mapping[str, object]
) -> None:
    core: Final = make_core(model_list=wildcard_pair(), num_retries=0)
    host.answer("anthropic/claude-a", chat_stream("content", error=rate_limit(), logged=True))

    stream: Final = await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
        model="anthropic/claude-a", messages=MESSAGES, stream=True, **caller_metadata
    )
    with pytest.raises(litellm.RateLimitError):
        _ = await collect_texts(stream)
    await settle()

    scope: Final = model_scope("w1", "anthropic/claude-a")
    each_scope: Final = ["w1", scope, "w2", model_scope("w2", "anthropic/claude-a")]
    assert list(cooled_down(core, each_scope)) == [scope]


async def _stream_to_its_end(core: RouterCore, model: str, sync: bool) -> str:
    if sync:
        return collect_texts_sync(core.completion(model=model, messages=MESSAGES, stream=True))  # pyright: ignore[reportAttributeAccessIssue]  # every core serves completion
    return await collect_texts(await core.acompletion(model=model, messages=MESSAGES, stream=True))  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion


@pytest.mark.parametrize("sync", [False, True], ids=["async", "sync"])
async def test_a_wildcard_models_streamed_successes_count_against_its_own_failure_rate(
    make_core: MakeCore, host: RequestLoggingHost, sync: bool
) -> None:
    """Twelve served streams then six server errors is a third of the minute failing, under the cooldown rate."""
    core: Final = make_core(model_list=wildcard_pair(), num_retries=0)
    host.answer("anthropic/claude-a", chat_stream("content", sync=sync, logged=True))
    served: Final = [await _stream_to_its_end(core, "anthropic/claude-a", sync) for _ in range(12)]
    host.answer("anthropic/claude-a", fresh(server_error))
    failed: Final = [await attempt(core, "anthropic/claude-a") for _ in range(6)]
    await settle()

    assert (served.count("content"), len(failed)) == (12, 6)
    assert list(cooled_down(core, ["w1", model_scope("w1", "anthropic/claude-a")])) == []


async def test_failed_fallback_hops_with_no_logging_object_are_not_counted(
    make_core: MakeCore, host: RequestLoggingHost
) -> None:
    core: Final = make_core(
        model_list=[deployment("a", "a"), deployment("b", "b")], fallbacks=[{"a": ["b"]}], num_retries=0
    )
    observed(core)
    host.answer("*", fresh(server_error))

    _ = await attempt(core, "a")

    assert core.health().failures_this_minute("a") == 0
    assert core.health().failures_this_minute("b") == 0


@pytest.mark.parametrize(
    ("params", "error", "counted", "cooled"),
    [
        pytest.param(
            {"token_exchange_endpoint": "https://identity.example.com/token"},
            litellm.AuthenticationError("rejected", "microsoft_365_copilot", "copilot"),
            0,
            False,
            id="oauth-401",
        ),
        pytest.param(
            {"token_exchange_endpoint": "https://identity.example.com/token"},
            litellm.PermissionDeniedError(
                "rejected",
                "microsoft_365_copilot",
                "copilot",
                response=httpx.Response(403, request=httpx.Request("POST", "https://provider.example.com")),
            ),
            0,
            False,
            id="oauth-403",
        ),
        pytest.param(
            {"api_key": "sk-shared"},
            litellm.AuthenticationError("rejected", "openai", "b"),
            1,
            True,
            id="api-key-auth",
        ),
        pytest.param(
            {"model": "github_copilot/gpt-4o", "api_key": "sk-shared"},
            litellm.AuthenticationError("rejected", "github_copilot", "gpt-4o"),
            1,
            True,
            id="shared-auth",
        ),
        pytest.param(
            {"model": "github_copilot/gpt-4o", "github_copilot_auth_type": "per_user_oauth"},
            litellm.RateLimitError("limited", "github_copilot", "gpt-4o"),
            1,
            False,
            id="per-user-rate-limit",
        ),
        pytest.param(
            {"model": "github_copilot/gpt-4o", "api_key": "sk-shared"},
            litellm.RateLimitError("limited", "github_copilot", "gpt-4o"),
            1,
            True,
            id="shared-rate-limit",
        ),
    ],
)
async def test_a_blocked_fallback_failure_respects_the_deployments_auth_scope(
    make_core: MakeCore,
    host: RequestLoggingHost,
    params: Mapping[str, object],
    error: Exception,
    counted: int,
    cooled: bool,
) -> None:
    core: Final = make_core(
        model_list=[deployment("a", "a"), deployment("b", "b", **params), deployment("c", "c")],
        fallbacks=[{"a": ["b"]}, {"b": ["c"]}],
        num_retries=0,
        allowed_fails=0,
    )
    assert isinstance(core, RustCore)
    logging_obj: Final = request_logging()
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = datetime(2026, 1, 1)
    logging_obj.mark_logging_complete("async_failure")
    logging_obj.model_call_details["current_attempt_api_call_start_time"] = datetime(2026, 1, 2)
    setattr(error, "failed_deployment_id", "b")

    core.trigger_fallback_cooldown({"litellm_logging_obj": logging_obj}, error, generic=False)

    assert core.health().failures_this_minute("b") == counted
    assert ("b" in cooled_down(core, ["b"])) is cooled


# --- a binding, for its request alone -----------------------------------------------------------


@pytest.mark.parametrize("release", [observed, retired], ids=["observe", "retire"])
async def test_a_binding_records_a_failure_for_that_request_only(
    make_core: MakeCore,
    host: RequestLoggingHost,
    release: Callable[[RouterCore], None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: Final = datetime.now(timezone.utc)
    core: Final = weighted_pair(make_core)
    host.answer("openai/d1", fresh(server_error))
    release(core)

    _ = await attempt(core, disable_fallbacks=True, litellm_logging_obj=request_logging())
    assert cooled_down(core, ["d1", "d2"]) == {}
    assert core.health().failures_this_minute("d1") == 0

    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it
    _ = await attempt(core, disable_fallbacks=True, litellm_logging_obj=bound)

    assert list(cooled_down(core, ["d1", "d2"])) == ["d1"]
    assert core.health().failures_this_minute("d1") == 1
    assert await usage_since(core, monkeypatch, "g", started) == (None, 1)


async def test_a_binding_records_an_async_success(make_core: MakeCore, host: RequestLoggingHost) -> None:
    core: Final = weighted_pair(make_core)
    observed(core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    _ = await attempt(core, litellm_logging_obj=bound)

    assert successes(core, "d1") == 1


async def test_a_binding_leaves_a_sync_success_uncounted(
    make_core: MakeCore, host: RequestLoggingHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_core_bind_to_request_logging`` does not bind ``sync_deployment_callback_on_success``."""
    started: Final = datetime.now(timezone.utc)
    core: Final = weighted_pair(make_core, rpm=100)
    observed(core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    _ = attempt_sync(core, litellm_logging_obj=bound)

    assert successes(core, "d1") is None
    assert await usage_since(core, monkeypatch, "g", started) == (10, 1)


async def test_a_binding_records_a_sync_failure_with_no_request(make_core: MakeCore, host: RequestLoggingHost) -> None:
    core: Final = weighted_pair(make_core)
    host.answer("openai/d1", fresh(server_error))
    observed(core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    _ = attempt_sync(core, litellm_logging_obj=bound)

    assert list(cooled_down(core, ["d1", "d2"])) == ["d1"]
    assert core.health().failures_this_minute("d1") == 1
    assert await core.health().usage("g") == (None, None)


async def test_a_binding_records_a_stream_that_ends(
    make_core: MakeCore, host: RequestLoggingHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: Final = datetime.now(timezone.utc)
    host.answer("openai/d1", chat_stream("hello", usage=USAGE, logged=True))
    core: Final = weighted_pair(make_core, rpm=100)
    observed(core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    stream: Final = await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
        model="g", messages=MESSAGES, stream=True, litellm_logging_obj=bound
    )
    _ = await collect_texts(stream)
    await settle()

    assert successes(core, "d1") == 1
    assert await usage_since(core, monkeypatch, "g", started) == (12, 1)


async def test_a_binding_records_a_stream_failing_after_content(
    make_core: MakeCore, host: RequestLoggingHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: Final = datetime.now(timezone.utc)
    host.answer("openai/d1", chat_stream("partial", error=rate_limit(message="mid stream"), logged=True))
    core: Final = weighted_pair(make_core)
    observed(core)
    bound: Final = request_logging()
    _ = core.observe(bound)  # pyright: ignore[reportCallIssue]  # every core takes it

    stream: Final = await core.acompletion(  # pyright: ignore[reportAttributeAccessIssue]  # every core serves acompletion
        model="g", messages=MESSAGES, stream=True, litellm_logging_obj=bound
    )
    with pytest.raises(litellm.RateLimitError, match="mid stream"):
        _ = await collect_texts(stream)
    await settle()

    assert list(cooled_down(core, ["d1", "d2"])) == ["d1"]
    assert core.health().failures_this_minute("d1") == 1
    # No limit on the deployment, so the open counted nothing: the failure is the one request.
    assert await usage_since(core, monkeypatch, "g", started) == (None, 1)


# --- retire ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("strategy", ["latency-based-routing", "least-busy", "usage-based-routing-v2"])
async def test_a_retired_router_still_picks_with_its_strategy(
    make_core: MakeCore, host: RequestLoggingHost, strategy: str
) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "d1", rpm=100), deployment("g", "d2", rpm=100)],
        routing_strategy=strategy,
        num_retries=0,
    )
    core.retire()

    answered: Final = await attempt(core)

    assert not isinstance(answered, Exception)
    assert len(host.deployments_called()) == 1
