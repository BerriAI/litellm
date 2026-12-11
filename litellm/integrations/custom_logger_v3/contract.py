# Generated from contract.json by `python litellm/scripts/generate_callbacks_v3_contract.py`. Do not edit.
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final


class Surface(str, Enum):
    request_messages = "request.messages"
    request_params = "request.params"
    request_headers = "request.headers"
    route = "route"
    provider_request = "provider.request"
    provider_response = "provider.response"
    response_body = "response.body"
    response_headers = "response.headers"
    metadata = "metadata"


class Record(str, Enum):
    model = "model"
    key_identity = "key_identity"
    key_limits = "key_limits"
    outcome = "outcome"
    usage = "usage"
    cost = "cost"
    attempt_timing = "attempt_timing"
    log_id = "log_id"
    error = "error"


class Hook(str, Enum):
    pre_call = "pre_call"
    pre_route = "pre_route"
    filter_deployments = "filter_deployments"
    prompt_resolve = "prompt_resolve"
    pre_deployment_call = "pre_deployment_call"
    during_call = "during_call"
    post_deployment_call = "post_deployment_call"
    post_call = "post_call"
    stream_chunk = "stream_chunk"
    response_headers = "response_headers"
    log_prepare = "log_prepare"
    lifecycle_event = "lifecycle_event"
    list_models = "list_models"
    mcp_tool_result = "mcp_tool_result"


class V2Hook(str, Enum):
    pre_call = "pre_call"
    pre_route = "pre_route"
    filter_deployments = "filter_deployments"
    prompt_resolve = "prompt_resolve"
    pre_deployment_call = "pre_deployment_call"
    during_call = "during_call"
    post_deployment_failure = "post_deployment_failure"
    post_deployment_success = "post_deployment_success"
    post_call_failure = "post_call_failure"
    post_call_success = "post_call_success"
    stream_chunk = "stream_chunk"
    response_headers = "response_headers"
    log_prepare = "log_prepare"
    attempt_ended = "attempt_ended"
    audit_event = "audit_event"
    call_ended = "call_ended"
    provider_request_sent = "provider_request_sent"
    provider_response_received = "provider_response_received"
    router_event = "router_event"
    list_models = "list_models"
    mcp_tool_result = "mcp_tool_result"


class LifecycleKind(str, Enum):
    attempt_ended = "attempt_ended"
    audit_event = "audit_event"
    call_ended = "call_ended"
    provider_request_sent = "provider_request_sent"
    provider_response_received = "provider_response_received"
    router_event = "router_event"


class OutcomeKind(str, Enum):
    abort = "abort"
    reroute = "reroute"
    respond = "respond"


class CapabilityKind(str, Enum):
    counters = "counters"
    kv = "kv"
    lookup = "lookup"
    sink = "sink"
    http = "http"
    secrets = "secrets"


class FailPolicy(str, Enum):
    fail_closed = "fail_closed"
    fail_open = "fail_open"


class Activation(str, Enum):
    default_on = "default_on"
    opt_in = "opt_in"
    required = "required"


@dataclass(frozen=True, slots=True)
class HookValueSpec:
    name: str
    writable: bool


@dataclass(frozen=True, slots=True)
class HookSpec:
    request_path: bool
    writes: frozenset[Surface]
    writes_error: bool
    hook_value: HookValueSpec | None
    outcomes: frozenset[OutcomeKind]


HOOK_SPECS: Final[Mapping[Hook, HookSpec]] = MappingProxyType(
    {
        Hook.pre_call: HookSpec(
            request_path=True,
            writes=frozenset(
                {
                    Surface.metadata,
                    Surface.request_headers,
                    Surface.request_messages,
                    Surface.request_params,
                    Surface.route,
                }
            ),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.reroute,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.pre_route: HookSpec(
            request_path=True,
            writes=frozenset(
                {
                    Surface.request_messages,
                    Surface.route,
                }
            ),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.filter_deployments: HookSpec(
            request_path=True,
            writes=frozenset({Surface.route}),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset({OutcomeKind.abort}),
        ),
        Hook.prompt_resolve: HookSpec(
            request_path=True,
            writes=frozenset(
                {
                    Surface.request_messages,
                    Surface.request_params,
                    Surface.route,
                }
            ),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.pre_deployment_call: HookSpec(
            request_path=True,
            writes=frozenset(
                {
                    Surface.provider_request,
                    Surface.request_headers,
                }
            ),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.during_call: HookSpec(
            request_path=True,
            writes=frozenset(),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.post_deployment_call: HookSpec(
            request_path=True,
            writes=frozenset({Surface.response_body}),
            writes_error=True,
            hook_value=HookValueSpec(name="deployment_result", writable=False),
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.post_call: HookSpec(
            request_path=True,
            writes=frozenset(
                {
                    Surface.metadata,
                    Surface.response_body,
                }
            ),
            writes_error=True,
            hook_value=HookValueSpec(name="call_result", writable=False),
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
        Hook.stream_chunk: HookSpec(
            request_path=True,
            writes=frozenset(),
            writes_error=False,
            hook_value=HookValueSpec(name="stream_chunk", writable=True),
            outcomes=frozenset({OutcomeKind.abort}),
        ),
        Hook.response_headers: HookSpec(
            request_path=True,
            writes=frozenset({Surface.response_headers}),
            writes_error=False,
            hook_value=None,
            outcomes=frozenset(),
        ),
        Hook.log_prepare: HookSpec(
            request_path=False,
            writes=frozenset(),
            writes_error=False,
            hook_value=HookValueSpec(name="log_payload", writable=True),
            outcomes=frozenset(),
        ),
        Hook.lifecycle_event: HookSpec(
            request_path=False,
            writes=frozenset(),
            writes_error=False,
            hook_value=HookValueSpec(name="event", writable=False),
            outcomes=frozenset(),
        ),
        Hook.list_models: HookSpec(
            request_path=True,
            writes=frozenset(),
            writes_error=False,
            hook_value=HookValueSpec(name="model_list", writable=True),
            outcomes=frozenset({OutcomeKind.abort}),
        ),
        Hook.mcp_tool_result: HookSpec(
            request_path=True,
            writes=frozenset(),
            writes_error=False,
            hook_value=HookValueSpec(name="tool_result", writable=True),
            outcomes=frozenset(
                {
                    OutcomeKind.abort,
                    OutcomeKind.respond,
                }
            ),
        ),
    }
)
V2_HOOKS: Final[Mapping[V2Hook, tuple[Hook, LifecycleKind | None]]] = MappingProxyType(
    {
        V2Hook.pre_call: (Hook.pre_call, None),
        V2Hook.pre_route: (Hook.pre_route, None),
        V2Hook.filter_deployments: (Hook.filter_deployments, None),
        V2Hook.prompt_resolve: (Hook.prompt_resolve, None),
        V2Hook.pre_deployment_call: (Hook.pre_deployment_call, None),
        V2Hook.during_call: (Hook.during_call, None),
        V2Hook.post_deployment_failure: (Hook.post_deployment_call, None),
        V2Hook.post_deployment_success: (Hook.post_deployment_call, None),
        V2Hook.post_call_failure: (Hook.post_call, None),
        V2Hook.post_call_success: (Hook.post_call, None),
        V2Hook.stream_chunk: (Hook.stream_chunk, None),
        V2Hook.response_headers: (Hook.response_headers, None),
        V2Hook.log_prepare: (Hook.log_prepare, None),
        V2Hook.attempt_ended: (Hook.lifecycle_event, LifecycleKind.attempt_ended),
        V2Hook.audit_event: (Hook.lifecycle_event, LifecycleKind.audit_event),
        V2Hook.call_ended: (Hook.lifecycle_event, LifecycleKind.call_ended),
        V2Hook.provider_request_sent: (Hook.lifecycle_event, LifecycleKind.provider_request_sent),
        V2Hook.provider_response_received: (Hook.lifecycle_event, LifecycleKind.provider_response_received),
        V2Hook.router_event: (Hook.lifecycle_event, LifecycleKind.router_event),
        V2Hook.list_models: (Hook.list_models, None),
        V2Hook.mcp_tool_result: (Hook.mcp_tool_result, None),
    }
)
SURFACE_WRITABLE: Final[Mapping[Surface, bool]] = MappingProxyType(
    {
        Surface.request_messages: True,
        Surface.request_params: True,
        Surface.request_headers: True,
        Surface.route: True,
        Surface.provider_request: True,
        Surface.provider_response: False,
        Surface.response_body: True,
        Surface.response_headers: True,
        Surface.metadata: True,
    }
)
NAMESPACED_CAPABILITIES: Final[frozenset[CapabilityKind]] = frozenset(
    {
        CapabilityKind.counters,
        CapabilityKind.kv,
    }
)
