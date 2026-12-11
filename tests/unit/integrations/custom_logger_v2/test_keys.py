from collections.abc import Set

import pytest

from litellm.integrations.custom_logger_v2 import (
    CallContext,
    CallOutcome,
    CustomLoggerV2,
    Field,
    Hook,
    HookValue,
    InvalidDeclarationError,
    Key,
    Record,
    Subscription,
    Surface,
    on,
)
from litellm.integrations.custom_logger_v2.hooks import HOOK_SPECS, allowed_writes
from litellm.integrations.custom_logger_v2.keys import FIELD_HOMES, HOOK_VALUES, KEY_FIELDS, implicit_reads

F = Field


def _declared(
    hook: Hook,
    *,
    outcome: CallOutcome | None = None,
    reads: Set[Key] = frozenset(),
    writes: Set[Key] = frozenset(),
) -> Subscription:
    @on(hook, on=outcome, reads=reads, writes=writes)
    async def handle(self: CustomLoggerV2, view: object, ctx: CallContext[None]) -> None: ...

    logger = type("Declared", (CustomLoggerV2,), {"handle": handle})
    return logger.subscriptions[0]


@pytest.mark.parametrize(
    ("hook", "outcome", "key", "reads", "writes"),
    [
        pytest.param(
            Hook.pre_call,
            None,
            Surface.request_messages,
            {F.messages, F.input},
            {F.messages, F.input},
            id="messages",
        ),
        pytest.param(
            Hook.pre_call,
            None,
            Surface.request_params,
            {F.optional_params, F.tools, F.dynamic_params, F.request_body},
            {F.optional_params, F.tools},
            id="params-writes-only-what-pre-call-applies",
        ),
        pytest.param(
            Hook.pre_route,
            None,
            Surface.route,
            {F.model, F.candidate_deployments, F.deployment},
            {F.model},
            id="route-rewrites-the-model",
        ),
        pytest.param(
            Hook.filter_deployments,
            None,
            Surface.route,
            {F.model, F.candidate_deployments, F.deployment},
            {F.candidate_deployments},
            id="route-narrows-the-candidates",
        ),
        pytest.param(
            Hook.pre_call,
            None,
            Surface.metadata,
            {F.metadata, F.guardrail_info, F.request_tags},
            {F.metadata, F.guardrail_info},
            id="metadata",
        ),
        pytest.param(
            Hook.post_call,
            CallOutcome.success,
            Surface.response_body,
            {F.response, F.assembled_stream},
            {F.response},
            id="response-body",
        ),
        pytest.param(
            Hook.log_prepare,
            None,
            HookValue.log_payload,
            {F.standard_logging_payload},
            {F.standard_logging_payload},
            id="log-payload",
        ),
        pytest.param(Hook.post_call, CallOutcome.failure, Record.error, {F.error}, {F.error}, id="error-on-failure"),
        pytest.param(
            Hook.post_deployment_call,
            CallOutcome.failure,
            Record.error,
            {F.error},
            {F.error},
            id="error-on-deployment-failure",
        ),
    ],
)
def test_a_key_expands_to_the_fields_it_reads_and_the_ones_the_hook_lets_it_write(
    hook: Hook, outcome: CallOutcome | None, key: Key, reads: Set[Field], writes: Set[Field]
) -> None:
    subscription = _declared(hook, outcome=outcome, reads={key}, writes={key})

    assert (subscription.reads, subscription.writes) == (reads, writes)


def test_fields_and_keys_mix_in_one_declaration_even_when_they_share_a_name() -> None:
    subscription = _declared(Hook.pre_call, reads={F.metadata, Surface.metadata, F.usage, Record.model})

    assert subscription.reads == {F.metadata, F.guardrail_info, F.request_tags, F.usage, F.model}


@pytest.mark.parametrize(
    ("hook", "outcome", "reads", "writes", "message"),
    [
        pytest.param(
            Hook.post_call,
            CallOutcome.success,
            frozenset[Key](),
            {Surface.provider_response},
            "writes provider.response, which is read-only",
            id="provider-response-is-read-only",
        ),
        pytest.param(
            Hook.post_call,
            CallOutcome.success,
            frozenset[Key](),
            {Record.error},
            "writes error, which post_call cannot apply, only on failure",
            id="error-on-success",
        ),
        pytest.param(
            Hook.post_call,
            None,
            frozenset[Key](),
            {Record.error},
            "writes error, which post_call cannot apply, only on failure",
            id="error-without-a-filter",
        ),
        pytest.param(
            Hook.post_deployment_call,
            CallOutcome.success,
            frozenset[Key](),
            {Record.error},
            "writes error, which post_deployment_call cannot apply, only on failure",
            id="error-on-deployment-success",
        ),
        pytest.param(
            Hook.pre_call,
            None,
            frozenset[Key](),
            {Record.model},
            "writes model, which is a read-only record",
            id="model-record",
        ),
        pytest.param(
            Hook.pre_call,
            None,
            {HookValue.call_result},
            frozenset[Key](),
            "reads call_result, which only post_call subscribers see",
            id="another-hooks-value",
        ),
        pytest.param(
            Hook.post_call,
            CallOutcome.success,
            frozenset[Key](),
            {HookValue.call_result},
            "writes call_result, which is read-only",
            id="read-only-hook-value",
        ),
        pytest.param(
            Hook.pre_call,
            None,
            frozenset[Key](),
            {HookValue.tool_result},
            "writes tool_result, which only mcp_tool_result subscribers see",
            id="writable-value-of-another-hook",
        ),
        pytest.param(
            Hook.pre_deployment_call,
            None,
            frozenset[Key](),
            {Surface.request_messages},
            "writes request.messages, which pre_deployment_call cannot apply",
            id="surface-the-hook-cannot-apply",
        ),
    ],
)
def test_a_key_the_hook_cannot_honour_is_rejected_in_the_authors_terms(
    hook: Hook, outcome: CallOutcome | None, reads: Set[Key], writes: Set[Key], message: str
) -> None:
    with pytest.raises(InvalidDeclarationError) as raised:
        _declared(hook, outcome=outcome, reads=reads, writes=writes)

    assert str(raised.value) == f"handle on {hook.value}: {message}"


def test_a_released_field_write_the_hook_rejects_keeps_its_field_message() -> None:
    with pytest.raises(InvalidDeclarationError, match="writes response, which this hook point cannot apply"):
        _declared(Hook.pre_call, writes={F.response})


@pytest.mark.parametrize("hook", list(Hook))
def test_every_record_is_readable_on_every_hook_without_declaring_it(hook: Hook) -> None:
    assert implicit_reads(hook) >= {F.model, F.key_identity, F.key_limits, F.outcome, F.usage, F.cost, F.error}


@pytest.mark.parametrize(
    ("hook", "field", "readable"),
    [
        pytest.param(Hook.post_call, F.response, True, id="call-result-on-post-call"),
        pytest.param(Hook.post_deployment_call, F.response, True, id="deployment-result"),
        pytest.param(Hook.pre_call, F.response, False, id="call-result-elsewhere"),
        pytest.param(Hook.list_models, F.model_list, True, id="model-list"),
        pytest.param(Hook.pre_call, F.model_list, False, id="model-list-elsewhere"),
        pytest.param(Hook.log_prepare, F.standard_logging_payload, True, id="log-payload"),
        pytest.param(Hook.lifecycle_event, F.standard_logging_payload, False, id="log-payload-elsewhere"),
        pytest.param(Hook.pre_call, F.messages, False, id="surfaces-need-declaring"),
    ],
)
def test_a_hook_value_is_readable_without_declaring_it_only_on_its_own_hook(
    hook: Hook, field: Field, readable: bool
) -> None:
    assert (field in implicit_reads(hook)) is readable


def _writable_keys(hook: Hook, filter: CallOutcome | None) -> frozenset[Field]:
    surfaces = frozenset(surface for surface in Surface if surface is not Surface.provider_response)
    values = frozenset(value for value, spec in HOOK_VALUES.items() if spec.hook is hook and spec.writable)
    keys = (*surfaces, *values, Record.error)
    return frozenset[Field]().union(*(KEY_FIELDS[key] for key in keys)) & allowed_writes(hook, filter)


@pytest.mark.parametrize(
    ("hook", "event"),
    [(hook, event) for hook in Hook for event in HOOK_SPECS[hook].events if isinstance(event, CallOutcome | None)],
)
def test_every_public_field_a_hook_lets_v2_write_is_writable_through_a_key(
    hook: Hook, event: CallOutcome | None
) -> None:
    public_writes = frozenset(field for field in allowed_writes(hook, event) if FIELD_HOMES[field] is not None)

    assert public_writes <= _writable_keys(hook, event)
