from litellm.integrations.custom_logger import CustomLogger
from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger_v3.authoring import CallbackV3, hook
from litellm.integrations.custom_logger_v3.capabilities import (
    BoundCapabilities,
    CapabilityBackends,
    CapabilityHost,
    Counters,
    InMemoryCounterBackend,
    InMemoryKvBackend,
)
from litellm.integrations.custom_logger_v3.contract import Hook, Surface
from litellm.integrations.custom_logger_v3.keys import OutputKey, SurfaceKey
from litellm.integrations.custom_logger_v3.legacy import LegacyArgs
from litellm.integrations.custom_logger_v3.manifest import Grants, OutputDecl
from litellm.integrations.custom_logger_v3.outcomes import Abort, Patch
from litellm.integrations.custom_logger_v3.planner import InvalidManifest
from litellm.integrations.custom_logger_v3.proxy import ProxySource
from litellm.integrations.custom_logger_v3.registry import Registry, load_registry
from litellm.integrations.custom_logger_v3.view import View
from litellm.proxy._types import UserAPIKeyAuth

METADATA = SurfaceKey(Surface.metadata)
SEEN = OutputKey("observer", "seen")


def _host() -> CapabilityHost:
    return CapabilityHost(CapabilityBackends(counters=InMemoryCounterBackend(), kv=InMemoryKvBackend()))


class TagsTeam(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: DualCache, data: dict, call_type: str
    ) -> dict:
        return {**data, "metadata": {**data["metadata"], "team": "core"}}


class Observer(CallbackV3):
    name = "observer"
    outputs = (OutputDecl("seen", "Mapping"),)

    @hook("pre_call", reads=("metadata",), writes=("observer.seen",))
    def see(self, view: View, caps: BoundCapabilities) -> Patch:
        return Patch().set(SEEN, view[METADATA])


class DeniesFreeTier(CallbackV3):
    name = "denies_free"

    @hook("pre_call", reads=("metadata",), may_abort=True)
    def check(self, view: View, caps: BoundCapabilities) -> Abort | None:
        metadata = view[METADATA]
        return Abort(status=402, message="upgrade") if metadata == {"tier": "free", "team": "core"} else None


def _loaded(*entries: CallbackV3 | CustomLogger) -> Registry:
    registry = load_registry(entries, _host())
    assert isinstance(registry, Registry), registry
    return registry


async def test_a_v3_handler_listed_after_a_v1_logger_sees_its_change():
    request = {"model": "gpt", "messages": [], "metadata": {"tier": "free"}}
    registry = _loaded(TagsTeam(), Observer())

    outcome = await registry.run(
        Hook.pre_call, ProxySource(request, UserAPIKeyAuth()), LegacyArgs(request=request)
    )

    assert outcome.changed[SEEN] == {"tier": "free", "team": "core"}


async def test_a_validator_listed_before_a_v1_writer_still_judges_the_written_request():
    request = {"model": "gpt", "messages": [], "metadata": {"tier": "free"}}
    registry = _loaded(DeniesFreeTier(), TagsTeam())

    outcome = await registry.run(
        Hook.pre_call, ProxySource(request, UserAPIKeyAuth()), LegacyArgs(request=request)
    )

    assert outcome.terminal == Abort(status=402, message="upgrade")


class WritesResponseInPreCall(CallbackV3):
    name = "misplaced"

    @hook("pre_call", writes=("response.body",))
    def write(self, view: View, caps: BoundCapabilities) -> None:
        return None


def test_a_write_the_hook_does_not_allow_is_rejected_at_load():
    assert isinstance(load_registry((WritesResponseInPreCall(),), _host()), InvalidManifest)


class Budget(CallbackV3):
    name = "budget"
    counters = Counters(namespace="team_daily")

    @hook("pre_call", may_abort=True)
    def check(self, view: View, caps: BoundCapabilities) -> None:
        return None


def test_declared_capabilities_are_granted_unless_grants_are_given():
    assert isinstance(load_registry((Budget(),), _host()), Registry)
    assert isinstance(load_registry((Budget(),), _host(), grants=Grants()), InvalidManifest)


def test_a_registry_subscribes_only_to_hooks_someone_handles():
    registry = _loaded(Observer())

    assert registry.subscribes(Hook.pre_call)
    assert not registry.subscribes(Hook.post_call)
