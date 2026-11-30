"""Router-level option, precedence, budget, and cooldown edges for #55036."""

from typing import Final

import pytest

import litellm
from litellm.router_api import ChangeSet
from litellm.router_rust.invoke.endpoints import (
    SUPPRESSED_RESEND_HEADER,
    SUPPRESSED_RESEND_REASON,
)
from litellm.types.router import RetryPolicy
from tests.unit.test_router.core.retries_health_helpers import (
    MakeCore,
    MetadataRecorder,
    attempt,
    cooled_down,
)
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment
from tests.unit.test_router.core.test_delivered_no_resend import (
    _raise,
    _server_error_with_response,
    delivered_connection_lost,
)


@pytest.mark.asyncio
async def test_router_level_flag_suppresses(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
        never_resend_delivered=True,
    )
    host.answer("openai/a", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g")

    assert isinstance(error, litellm.InternalServerError)
    assert host.deployments_called("acompletion") == ["a"]


@pytest.mark.asyncio
async def test_per_request_false_beats_router_true(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
        never_resend_delivered=True,
    )
    host.answer("openai/a", _raise(delivered_connection_lost))

    response: Final = await attempt(core, model="g", never_resend_delivered=False)

    assert not isinstance(response, Exception)
    assert host.deployments_called("acompletion") == ["a", "a", "a", "b"]


@pytest.mark.asyncio
async def test_flag_off_is_legacy(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(delivered_connection_lost))

    response: Final = await attempt(core, model="g")

    assert not isinstance(response, Exception)
    assert host.deployments_called("acompletion") == ["a", "a", "a", "b"]


@pytest.mark.asyncio
async def test_delivered_beats_retry_policy(make_core: MakeCore, host: ScriptedHost) -> None:
    policy = RetryPolicy(InternalServerErrorRetries=5)
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2, retry_policy=policy)
    host.answer("openai/a", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert isinstance(error, litellm.InternalServerError)
    assert len(host.calls_to("acompletion")) == 1


@pytest.mark.asyncio
async def test_policy_still_applies_to_known_outcomes(make_core: MakeCore, host: ScriptedHost) -> None:
    policy = RetryPolicy(InternalServerErrorRetries=5)
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2, retry_policy=policy)
    host.answer("openai/a", _raise(_server_error_with_response))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert isinstance(error, litellm.InternalServerError)
    assert len(host.calls_to("acompletion")) == 6


@pytest.mark.asyncio
async def test_suppression_consumes_no_retry_budget(make_core: MakeCore, host: ScriptedHost) -> None:
    recorder = MetadataRecorder()
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2)
    host.answer("openai/a", recorder.then(delivered_connection_lost))

    await attempt(core, model="g", never_resend_delivered=True)

    assert len(recorder.snapshots) == 1
    assert recorder.snapshots[0].get("request_retry_count") in (None, 0)


@pytest.mark.asyncio
async def test_delivered_failure_records_and_cools_like_any_500(make_core: MakeCore, host: ScriptedHost) -> None:
    """Suppression stops resends, not recording: with allowed_fails=0 the failed
    deployment cools exactly as a known-outcome 500 does — only fewer attempts run."""
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")],
        num_retries=2,
        allowed_fails=0,
    )
    host.answer("openai/a", _raise(delivered_connection_lost))
    host.answer("openai/b", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert isinstance(error, litellm.InternalServerError)
    called: Final = host.deployments_called("acompletion")
    assert len(called) == 1
    assert set(cooled_down(core, ["a", "b"])) == set(called)


@pytest.mark.asyncio
async def test_suppression_stamp_reaches_request_metadata(make_core: MakeCore, host: ScriptedHost) -> None:
    refs: dict = {}

    def outcome(**kwargs):
        refs["metadata"] = kwargs.get("metadata")
        raise delivered_connection_lost()

    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2)
    host.answer("openai/a", outcome)

    error: Final = await attempt(core, model="g", never_resend_delivered=True, metadata={})

    assert getattr(error, "suppressed_resend", None) == "possibly-delivered"
    assert isinstance(refs.get("metadata"), dict)
    assert refs["metadata"].get("suppressed_resend") == "possibly-delivered"


@pytest.mark.asyncio
async def test_suppressed_chat_error_carries_no_create_wording(make_core: MakeCore, host: ScriptedHost) -> None:
    host.set_dynamic(expose_router_debug_in_errors=True)
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert getattr(error, "suppressed_resend", None) is not None
    assert "failed create" not in str(error)
    assert "No fallback was attempted" in str(error)


@pytest.mark.asyncio
async def test_suppressed_error_is_the_primary_attempt_error(make_core: MakeCore, host: ScriptedHost) -> None:
    """Level-error selection surfaces the primary attempt's own error (with its
    stamps), not a fallback/last-hop fabrication."""
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert getattr(error, "failed_deployment_id", None) == "a"
    assert getattr(error, "suppressed_resend", None) == "possibly-delivered"
    assert host.deployments_called("acompletion") == ["a"]


@pytest.mark.asyncio
async def test_level_error_swap_surfaces_delivered_hop_error(make_core: MakeCore, host: ScriptedHost) -> None:
    """Two levels: level 0 fails resendable (falls to `b`), level 1 fails
    delivered (suppresses). The surfaced error is level 1's, stamped."""
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=0,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(_server_error_with_response))
    host.answer("openai/b", _raise(delivered_connection_lost))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert host.deployments_called("acompletion") == ["a", "b"]
    assert getattr(error, "failed_deployment_id", None) == "b"
    assert getattr(error, "suppressed_resend", None) == "possibly-delivered"


@pytest.mark.asyncio
async def test_zero_budgets_short_circuit_under_flag(make_core: MakeCore, host: ScriptedHost) -> None:
    """Known-outcome error, so the zeros — not suppression — explain the single attempt."""
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=0,
        max_fallbacks=0,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(_server_error_with_response))

    error: Final = await attempt(core, model="g", never_resend_delivered=True)

    assert isinstance(error, litellm.InternalServerError)
    assert getattr(error, "suppressed_resend", None) is None
    assert host.deployments_called("acompletion") == ["a"]


@pytest.mark.asyncio
async def test_disable_fallbacks_and_flag_agree_on_primary(make_core: MakeCore, host: ScriptedHost) -> None:
    """Known-outcome error: retries run within the group (3 on `a`) with no hop
    to `b`, proving disable_fallbacks — not suppression — skipped the fallback."""
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("h", "b")],
        num_retries=2,
        fallbacks=[{"g": ["h"]}],
    )
    host.answer("openai/a", _raise(_server_error_with_response))

    error: Final = await attempt(core, model="g", never_resend_delivered=True, disable_fallbacks=True)

    assert isinstance(error, litellm.InternalServerError)
    assert getattr(error, "suppressed_resend", None) is None
    assert host.deployments_called("acompletion") == ["a", "a", "a"]


@pytest.mark.asyncio
async def test_update_settings_flips_flag_at_runtime(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2)
    host.answer("openai/a", _raise(delivered_connection_lost))

    core.apply(ChangeSet(settings={"never_resend_delivered": True}))

    error: Final = await attempt(core, model="g")

    assert len(host.calls_to("acompletion")) == 1
    assert getattr(error, "suppressed_resend", None) == SUPPRESSED_RESEND_REASON


def test_settings_view_lists_flag(make_core: MakeCore) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], never_resend_delivered=True)

    assert core.settings_dict()["never_resend_delivered"] is True


@pytest.mark.asyncio
async def test_mistyped_flag_string_does_not_enable(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(model_list=[deployment("g", "a")], num_retries=2)
    host.answer("openai/a", _raise(delivered_connection_lost))

    await attempt(core, model="g", never_resend_delivered="false")

    assert len(host.calls_to("acompletion")) == 3


def test_stamp_prefers_litellm_metadata_bucket() -> None:
    from litellm.router_rust.invoke.endpoints import stamp_suppressed_resend

    err = litellm.APIConnectionError(message="m", llm_provider="x", model="y")
    kwargs: dict = {"metadata": {}, "litellm_metadata": {}}
    stamp_suppressed_resend(err, kwargs)
    assert kwargs["litellm_metadata"].get("suppressed_resend") == SUPPRESSED_RESEND_REASON
    assert "suppressed_resend" not in kwargs["metadata"]
    assert err.headers.get(SUPPRESSED_RESEND_HEADER) == SUPPRESSED_RESEND_REASON


def test_create_rule_survives_without_flag() -> None:
    """The create branch keeps its SDK-shaped input: an APIConnectionError `from`
    a read loss suppresses without the flag."""
    import httpx
    import openai

    from litellm.router_utils.fallback_event_handlers import should_suppress_resend

    request = httpx.Request("POST", "https://api.openai.com/v1/files")
    err = openai.APIConnectionError(message="m", request=request)
    err.__cause__ = httpx.ReadError("lost", request=request)
    assert should_suppress_resend(False, "_acreate_file", err) is True


def test_create_connect_errors_still_resend_with_flag() -> None:
    """Creates keep their own rule: a connect-phase failure is not delivered, so
    the flag changes nothing for it."""
    import httpx

    from litellm.router_utils.fallback_event_handlers import should_suppress_resend

    request = httpx.Request("POST", "https://api.openai.com/v1/files")
    err = litellm.APIConnectionError(message="m", llm_provider="openai", model="f")
    err.__cause__ = httpx.ConnectError("refused", request=request)
    assert should_suppress_resend(True, "_acreate_file", err) is False


@pytest.mark.asyncio
async def test_known_outcome_still_cools_normally(make_core: MakeCore, host: ScriptedHost) -> None:
    core: Final = make_core(
        model_list=[deployment("g", "a"), deployment("g", "b")],
        num_retries=2,
        allowed_fails=0,
    )
    host.answer("openai/a", _raise(_server_error_with_response))
    host.answer("openai/b", _raise(_server_error_with_response))

    await attempt(core, model="g", never_resend_delivered=True)

    assert set(cooled_down(core, ["a", "b"])) == {"a", "b"}
