from enum import Enum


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


class LifecycleKind(str, Enum):
    provider_request_sent = "provider_request_sent"
    provider_response_received = "provider_response_received"
    attempt_ended = "attempt_ended"
    call_ended = "call_ended"
    router_event = "router_event"
    audit_event = "audit_event"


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
