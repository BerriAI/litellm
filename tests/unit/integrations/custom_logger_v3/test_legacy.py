from collections.abc import Mapping

import pytest
from fastapi import HTTPException

from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityHost,
    InMemoryCounterBackend,
    InMemoryKvBackend,
)
from litellm.integrations.custom_logger_v3.contract import Hook, Record, Surface
from litellm.integrations.custom_logger_v3.executor import HookOutcome, Participant, run_hook
from litellm.integrations.custom_logger_v3.keys import OutputKey, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.legacy import LegacyArgs, adapt
from litellm.integrations.custom_logger_v3.outcomes import Abort, CallFailed, Patch
from litellm.integrations.custom_logger_v3.plan import HookPlan
from litellm.integrations.custom_logger_v3.proxy import ProxySource
from litellm.integrations.custom_logger_v3.view import View
from litellm.proxy._types import UserAPIKeyAuth

METADATA = SurfaceKey(Surface.metadata)
PARAMS = SurfaceKey(Surface.request_params)
SEEN = OutputKey("observer", "seen")


def _request() -> dict[str, object]:
    return {"model": "gpt", "messages": [{"role": "user", "content": "hi"}], "metadata": {"tier": "free"}}


class TagsInPlace(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str
    ) -> None:
        data["metadata"]["team"] = "core"
        data["temperature"] = 0.1


class Rejects(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str
    ) -> None:
        raise HTTPException(status_code=403, detail="blocked")


class RejectsWithText(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str
    ) -> str:
        return "not allowed"


class Observer(CallbackV3):
    name = "observer"

    @hook("pre_call", reads=("metadata", "request.params"), writes=("observer.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(SEEN, (view[METADATA], view[PARAMS]))


def _host() -> CapabilityHost:
    return CapabilityHost(CapabilityBackends(counters=InMemoryCounterBackend(), kv=InMemoryKvBackend()))


async def _pre_call(logger: CustomLogger, request: Mapping[str, object]) -> HookOutcome:
    legacy = adapt(logger).participant(Hook.pre_call, LegacyArgs(request=request))
    observer = Observer().participant(Hook.pre_call)
    assert legacy is not None and observer is not None
    participants: dict[int, Participant] = {0: legacy, 1: observer}
    plan = HookPlan(writer_stages=((0,), (1,)))
    return await run_hook(Hook.pre_call, plan, participants, ProxySource(request, UserAPIKeyAuth()), _host())


async def test_a_v1_logger_data_change_is_seen_by_a_later_v3_handler():
    request = _request()

    outcome = await _pre_call(TagsInPlace(), request)

    assert outcome.terminal is None
    metadata, params = outcome.changed[SEEN]
    assert metadata == {"tier": "free", "team": "core"}
    assert params == {"temperature": 0.1}
    assert request["metadata"] == {"tier": "free"}


async def test_a_v1_logger_exception_becomes_an_abort_carrying_it():
    outcome = await _pre_call(Rejects(), _request())

    assert isinstance(outcome.terminal, Abort)
    assert isinstance(outcome.terminal.exception, HTTPException)
    assert outcome.terminal.status == 403
    assert SEEN not in outcome.changed


async def test_a_v1_logger_text_rejection_becomes_a_bad_request_abort():
    outcome = await _pre_call(RejectsWithText(), _request())

    assert outcome.terminal == Abort(status=400, message="not allowed")


class ReplacesError(CustomLogger):
    async def async_post_call_failure_hook(
        self,
        request_data: dict[str, object],
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException:
        return HTTPException(status_code=429, detail=f"slow down: {original_exception}")


async def test_a_v1_failure_hook_replacing_the_error_becomes_an_error_patch():
    request = _request()
    legacy = adapt(ReplacesError()).participant(Hook.post_call, LegacyArgs(request=request))
    assert legacy is not None
    source = ProxySource(request, UserAPIKeyAuth(), CallFailed(RuntimeError("upstream")))

    outcome = await run_hook(Hook.post_call, HookPlan(writer_stages=((0,),)), {0: legacy}, source, _host())

    replaced = outcome.changed[RecordKey(Record.error)]
    assert isinstance(replaced, HTTPException)
    assert (replaced.status_code, replaced.detail) == (429, "slow down: upstream")


@pytest.mark.parametrize(
    ("logger", "hooks"),
    [(TagsInPlace(), (Hook.pre_call,)), (ReplacesError(), (Hook.post_call,)), (CustomLogger(), ())],
    ids=["pre_call", "post_call", "nothing"],
)
def test_a_v1_logger_subscribes_serially_to_the_hooks_it_overrides(logger: CustomLogger, hooks: tuple[Hook, ...]):
    subscriptions = adapt(logger).manifest().subscriptions

    assert tuple(sub.hook for sub in subscriptions) == hooks
    assert all(sub.reads is None and sub.may_abort and not sub.parallel for sub in subscriptions)
