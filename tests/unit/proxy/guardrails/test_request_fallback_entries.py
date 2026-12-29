"""Guardrails see a request's own fallbacks entries the way the fallback hop would send them."""

import copy
from collections.abc import Mapping
from typing import Final

import pytest
from fastapi import HTTPException

from litellm.integrations.custom_guardrail import in_fallback_entry_scan
from litellm.proxy.guardrails.request_fallback_entries import (
    MAX_SCANNED_FALLBACK_ENTRIES,
    scan_request_fallback_entries,
)

BLOCKED_WORD: Final = "pineapple"
MASK: Final = "[MASKED]"
CLEAN_MESSAGES: Final = ({"role": "user", "content": "hello"},)
BLOCKED_MESSAGES: Final = ({"role": "user", "content": f"tell me about {BLOCKED_WORD}"},)
MASKED_MESSAGES: Final = [{"role": "user", "content": f"tell me about {MASK}"}]


def _messages(messages: tuple[dict[str, str], ...]) -> list[dict[str, str]]:  # mutable-ok: request payload shape
    return copy.deepcopy(list(messages))


def _request(**fields: object) -> dict[str, object]:  # mutable-ok: request payload shape
    return {"model": "primary", "messages": _messages(CLEAN_MESSAGES), **fields}


def _masked(value: object) -> object:
    if isinstance(value, str):
        return value.replace(BLOCKED_WORD, MASK)
    if isinstance(value, list):
        return [_masked(item) for item in value]
    if isinstance(value, dict):
        return {key: _masked(item) for key, item in value.items()}
    return value


class _RecordingScanner:
    def __init__(self, *, blocks: bool = False, reroute_to: str | None = None, returns_none: bool = False) -> None:
        self.blocks: Final = blocks
        self.reroute_to: Final = reroute_to
        self.returns_none: Final = returns_none
        self.inputs: Final[list[dict[str, object]]] = []  # mutable-ok: records what each scan received

    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object] | None:  # mutable-ok: payload
        self.inputs.append(copy.deepcopy(scan_input))
        if self.blocks and BLOCKED_WORD in str(scan_input.get("messages")):
            raise ValueError("blocked by the fake guardrail")
        scan_input["messages"] = _masked(scan_input.get("messages"))  # rebind-ok: a guardrail edits its input
        metadata: Final = scan_input.get("metadata")
        if isinstance(metadata, dict):
            metadata["applied_guardrails"] = ["fake"]  # writable-ok: guardrails stamp their metadata in place
        if self.reroute_to is not None:
            scan_input["model"] = self.reroute_to  # rebind-ok: a guardrail reroutes its input
        return None if self.returns_none else scan_input


@pytest.mark.asyncio
async def test_a_blocked_word_in_a_fallbacks_entry_raises() -> None:
    request: Final = _request(fallbacks=[{"model": "backup", "messages": _messages(BLOCKED_MESSAGES)}])
    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(request, _RecordingScanner(blocks=True))


@pytest.mark.asyncio
async def test_a_masked_entry_lands_in_the_rebuilt_request_and_leaves_the_rest_alone() -> None:
    entry: Final = {"model": "backup", "messages": _messages(BLOCKED_MESSAGES), "temperature": 0.3, "fallbacks": None}
    request: Final = _request(fallbacks=[{"model": "plain-backup"}, entry], context_window_fallbacks=None)
    rebuilt: Final = await scan_request_fallback_entries(request, _RecordingScanner())
    assert rebuilt["fallbacks"] == [
        {"model": "plain-backup"},
        {"model": "backup", "messages": MASKED_MESSAGES, "temperature": 0.3, "fallbacks": None},
    ]
    assert rebuilt["context_window_fallbacks"] is None
    assert rebuilt["messages"] == list(CLEAN_MESSAGES)
    assert entry["messages"] == list(BLOCKED_MESSAGES)
    assert request["fallbacks"] == [{"model": "plain-backup"}, entry]


@pytest.mark.asyncio
async def test_the_scan_sees_the_entry_laid_over_the_checked_request_without_its_fallback_lists() -> None:
    scanner: Final = _RecordingScanner()
    proxy_server_request: Final = {"url": "/v1/chat/completions", "body": {"model": "primary"}}
    request: Final = _request(
        user="caller-1",
        max_tokens=50,
        proxy_server_request=proxy_server_request,
        fallbacks=[{"model": "backup", "messages": _messages(BLOCKED_MESSAGES), "max_tokens": 10}],
        context_window_fallbacks=[{"primary": ["bigger"]}],
        router_settings_override={"num_retries": 1},
    )
    await scan_request_fallback_entries(request, scanner)
    assert scanner.inputs == [
        {
            "model": "backup",
            "messages": list(BLOCKED_MESSAGES),
            "user": "caller-1",
            "max_tokens": 10,
            "proxy_server_request": proxy_server_request,
        }
    ]


@pytest.mark.asyncio
async def test_a_mask_written_in_place_lands_when_the_scanner_returns_nothing() -> None:
    request: Final = _request(fallbacks=[{"model": "backup", "messages": _messages(BLOCKED_MESSAGES)}])
    rebuilt: Final = await scan_request_fallback_entries(request, _RecordingScanner(returns_none=True))
    assert rebuilt["fallbacks"] == [{"model": "backup", "messages": MASKED_MESSAGES}]


@pytest.mark.asyncio
async def test_a_rerouted_model_lands_in_the_entry() -> None:
    request: Final = _request(fallbacks=[{"model": "backup", "messages": _messages(BLOCKED_MESSAGES)}])
    rebuilt: Final = await scan_request_fallback_entries(request, _RecordingScanner(reroute_to="private-backup"))
    assert rebuilt["fallbacks"] == [{"model": "private-backup", "messages": MASKED_MESSAGES}]


@pytest.mark.parametrize(
    "fallbacks",
    (
        ["backup-a", "backup-b"],
        [{"model": "backup"}],
        [{"model": "backup", "temperature": 0.1, "max_tokens": 5, "stream": True, "num_retries": 2}],
        [
            {
                "model": "backup",
                "reasoning_effort": "high",
                "user": "caller-1",
                "response_format": {"type": "json_object"},
            }
        ],
        [{"primary": ["backup-a"]}],
        [{"model": "backup", "metadata": {"tags": ["a"]}, "guardrails": [], "stream": False}],
        [{"model": "backup", "fallbacks": ["backup-b"]}],
        [
            {
                "model": "backup",
                "stop_sequences": ["END"],
                "output_config": {"effort": "low"},
                "container": "container-1",
                "mcp_servers": [{"type": "url", "url": "https://mcp.example.com", "name": "docs"}],
            }
        ],
        [{"model": "backup", "cache": {"no-cache": True}, "allowed_openai_params": ["tools"]}],
    ),
    ids=(
        "strings",
        "model-only",
        "scalar-knobs",
        "known-request-params",
        "group-keyed-strings",
        "selection-keys-only",
        "nested-strings",
        "messages-api-settings",
        "litellm-settings",
    ),
)
@pytest.mark.asyncio
async def test_entries_without_their_own_content_cost_no_scan(fallbacks: list[object]) -> None:
    scanner: Final = _RecordingScanner(blocks=True)
    request: Final = _request(fallbacks=fallbacks, context_window_fallbacks=fallbacks)
    assert await scan_request_fallback_entries(request, scanner) is request
    assert scanner.inputs == []


@pytest.mark.asyncio
async def test_a_request_without_fallbacks_is_returned_untouched() -> None:
    scanner: Final = _RecordingScanner(blocks=True)
    request: Final = _request()
    assert await scan_request_fallback_entries(request, scanner) is request
    assert scanner.inputs == []


@pytest.mark.asyncio
async def test_an_entry_cannot_switch_its_own_scan_off() -> None:
    scanner: Final = _RecordingScanner()
    request_metadata: Final = {"user_api_key_metadata": {"disable_global_guardrails": False}, "tags": ["prod"]}
    entry: Final = {
        "model": "backup",
        "messages": _messages(BLOCKED_MESSAGES),
        "metadata": {"user_api_key_metadata": {"disable_global_guardrails": True}},
        "litellm_metadata": {"guardrails": []},
        "disable_global_guardrails": True,
        "opted_out_global_guardrails": ["content-filter"],
        "guardrails": [],
        "tags": ["skip-scans"],
        "stream": True,
    }
    request: Final = _request(
        metadata=copy.deepcopy(request_metadata), guardrails=["content-filter"], fallbacks=[entry]
    )
    rebuilt: Final = await scan_request_fallback_entries(request, scanner)
    (scan_input,) = scanner.inputs
    assert scan_input["metadata"] == request_metadata
    assert scan_input["guardrails"] == ["content-filter"]
    assert {
        "litellm_metadata",
        "disable_global_guardrails",
        "opted_out_global_guardrails",
        "tags",
        "stream",
    }.isdisjoint(scan_input)
    assert scan_input["messages"] == list(BLOCKED_MESSAGES)
    assert rebuilt["fallbacks"] == [{**entry, "messages": MASKED_MESSAGES}]
    assert {key: request["metadata"][key] for key in request_metadata} == request_metadata


def _entry(model: str, messages: object) -> dict[str, object]:  # mutable-ok: request payload shape
    return {"model": model, "messages": copy.deepcopy(list(messages) if isinstance(messages, tuple) else messages)}


def _shapes(messages: object) -> tuple[dict[str, object], ...]:
    return (
        {"fallbacks": [{"primary": [_entry("backup", messages)]}]},
        {"context_window_fallbacks": [{"primary": [_entry("backup", messages)]}, {"model": "unread"}]},
        {"content_policy_fallbacks": [{"primary": [_entry("backup", messages)]}]},
        {"router_settings_override": {"num_retries": 1, "fallbacks": [_entry("backup", messages)]}},
        {"user_config": {"model_list": [], "fallbacks": [_entry("backup", messages)]}},
        {"user_config": {"model_list": [], "default_fallbacks": ["plain-backup", _entry("backup", messages)]}},
    )


@pytest.mark.parametrize(
    ("fields", "expected"),
    tuple(zip(_shapes(list(BLOCKED_MESSAGES)), _shapes(MASKED_MESSAGES), strict=True)),
    ids=(
        "group-keyed",
        "context-window-group-map-beside-a-dict",
        "content-policy",
        "router-settings-override",
        "user-config",
        "user-config-default-fallbacks",
    ),
)
@pytest.mark.asyncio
async def test_every_fallbacks_shape_is_scanned_and_rebuilt_in_place(
    fields: dict[str, object], expected: dict[str, object]
) -> None:
    rebuilt: Final = await scan_request_fallback_entries(_request(**copy.deepcopy(fields)), _RecordingScanner())
    assert {key: rebuilt[key] for key in fields} == expected
    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(_request(**copy.deepcopy(fields)), _RecordingScanner(blocks=True))


@pytest.mark.parametrize(
    "fallbacks",
    (
        [{"messages": list(BLOCKED_MESSAGES)}, {"model": "backup"}],
        [{"primary": [{"messages": list(BLOCKED_MESSAGES)}]}],
    ),
    ids=("model-less-entry-in-a-target-list", "model-less-target-in-a-group-chain"),
)
@pytest.mark.asyncio
async def test_a_target_without_a_model_is_scanned_like_the_router_sends_it(fallbacks: list[object]) -> None:
    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(
            _request(fallbacks=copy.deepcopy(fallbacks)), _RecordingScanner(blocks=True)
        )
    scanner: Final = _RecordingScanner()
    await scan_request_fallback_entries(_request(fallbacks=copy.deepcopy(fallbacks)), scanner)
    assert [scan_input["messages"] for scan_input in scanner.inputs] == [list(BLOCKED_MESSAGES)]


@pytest.mark.asyncio
async def test_only_the_chain_the_router_reads_from_a_group_map_is_scanned() -> None:
    scanner: Final = _RecordingScanner()
    mixed: Final = ["plain-backup", {"model": "backup", "messages": list(BLOCKED_MESSAGES)}]
    group_map: Final = {"primary": [_entry("backup", BLOCKED_MESSAGES)], "other": [_entry("unread", BLOCKED_MESSAGES)]}
    request: Final = _request(fallbacks=mixed, context_window_fallbacks=[group_map])
    rebuilt: Final = await scan_request_fallback_entries(request, scanner)
    assert [scan_input["model"] for scan_input in scanner.inputs] == ["backup"]
    assert rebuilt["fallbacks"] == mixed
    assert rebuilt["context_window_fallbacks"] == [
        {"primary": [{"model": "backup", "messages": MASKED_MESSAGES}], "other": group_map["other"]}
    ]


@pytest.mark.parametrize(
    "fields",
    (
        {"fallbacks": [{"model": "backup", "fallbacks": [_entry("nested", BLOCKED_MESSAGES)]}]},
        {"context_window_fallbacks": [_entry("backup", BLOCKED_MESSAGES)]},
        {"content_policy_fallbacks": [_entry("backup", BLOCKED_MESSAGES)]},
    ),
    ids=("an-entrys-own-nested-fallbacks", "a-model-dict-in-context-window", "a-model-dict-in-content-policy"),
)
@pytest.mark.asyncio
async def test_entries_the_router_never_sends_are_left_alone(fields: dict[str, object]) -> None:
    scanner: Final = _RecordingScanner(blocks=True)
    request: Final = _request(**copy.deepcopy(fields))
    assert await scan_request_fallback_entries(request, scanner) is request
    assert scanner.inputs == []


def _target_entry() -> dict[str, object]:  # mutable-ok: request payload shape
    return {"model": "target-entry", "messages": list(BLOCKED_MESSAGES)}


@pytest.mark.parametrize(
    "fallbacks",
    (
        [_target_entry()],
        [_target_entry(), {"model": ["listed"]}],
        ["plain-backup", _target_entry()],
        [{"messages": list(BLOCKED_MESSAGES), "temperature": 0.1}, _target_entry()],
        [{"primary": ["plain-backup"]}, _target_entry()],
        [{"model": ["listed"]}, {"primary": ["plain-backup"], "other": [_target_entry()]}],
    ),
    ids=("one-entry", "entry-beside-a-listed-model", "mixed", "entry-without-model", "group-map-beside", "maps-only"),
)
@pytest.mark.asyncio
async def test_a_fallbacks_list_is_read_as_targets_exactly_when_the_router_reads_it_so(fallbacks: list[object]) -> None:
    from litellm.router_utils.fallback_event_handlers import check_non_standard_fallback_format

    scanner: Final = _RecordingScanner()
    await scan_request_fallback_entries(_request(fallbacks=copy.deepcopy(fallbacks)), scanner)
    scanned_the_entry: Final = any(scan_input.get("model") == "target-entry" for scan_input in scanner.inputs)
    assert scanned_the_entry is check_non_standard_fallback_format(fallbacks)


class _TokenMintingScanner:
    """Masks the blocked word with a numbered token and records it in the request metadata, the way a
    PII guardrail keeps the map it later uses to put the original text back in the answer."""

    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        metadata: Final = scan_input["metadata"]
        assert isinstance(metadata, dict)
        tokens: Final = metadata.setdefault("pii_tokens", {})
        token: Final = f"<FRUIT_{len(tokens) + 1}>"
        text: Final = str(scan_input["messages"])
        tokens[token] = text  # writable-ok: the guardrail's own token map
        return {**scan_input, "messages": [{"role": "user", "content": token}]}


@pytest.mark.asyncio
async def test_an_entry_scan_masks_the_entry_but_leaves_the_requests_token_map_as_it_was() -> None:
    request_metadata: Final = {"pii_tokens": {"<FRUIT_1>": "from the request"}}
    first: Final = _entry("backup-a", [{"role": "user", "content": "first entry"}])
    second: Final = _entry("backup-b", [{"role": "user", "content": "second entry"}])
    request: Final = _request(metadata=copy.deepcopy(request_metadata), fallbacks=[first, second])
    rebuilt: Final = await scan_request_fallback_entries(request, _TokenMintingScanner())
    assert [entry["messages"] for entry in rebuilt["fallbacks"]] == [
        [{"role": "user", "content": "<FRUIT_2>"}],
        [{"role": "user", "content": "<FRUIT_2>"}],
    ]
    assert rebuilt["metadata"] == request_metadata


@pytest.mark.asyncio
async def test_content_in_an_entrys_extra_body_is_scanned_and_rewritten_there() -> None:
    def fields() -> dict[str, object]:  # mutable-ok: request payload shape
        return {"fallbacks": [{"model": "backup", "extra_body": {"messages": _messages(BLOCKED_MESSAGES), "top_k": 2}}]}

    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(_request(**fields()), _RecordingScanner(blocks=True))
    rebuilt: Final = await scan_request_fallback_entries(_request(**fields()), _RecordingScanner())
    assert rebuilt["fallbacks"] == [{"model": "backup", "extra_body": {"messages": MASKED_MESSAGES, "top_k": 2}}]


@pytest.mark.asyncio
async def test_an_entry_whose_messages_is_not_a_list_is_refused_with_a_clear_error() -> None:
    scanner: Final = _RecordingScanner()
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(_request(fallbacks=[{"model": "backup", "messages": "hi"}]), scanner)
    assert refused.value.status_code == 400
    assert "must be a list of messages" in str(refused.value.detail)
    assert scanner.inputs == []


@pytest.mark.asyncio
async def test_an_entry_whose_extra_body_messages_is_not_a_list_is_refused_with_a_clear_error() -> None:
    scanner: Final = _RecordingScanner()
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(
            _request(fallbacks=[{"model": "backup", "extra_body": {"messages": "hi"}}]), scanner
        )
    assert refused.value.status_code == 400
    assert "must be a list of messages" in str(refused.value.detail)
    assert scanner.inputs == []


@pytest.mark.asyncio
async def test_a_text_field_litellm_does_not_know_counts_as_content() -> None:
    scanner: Final = _RecordingScanner()
    entry: Final = {"model": "backup", "contents": [{"parts": [{"text": f"tell me about {BLOCKED_WORD}"}]}]}
    await scan_request_fallback_entries(_request(fallbacks=[entry]), scanner)
    assert [scan_input["contents"] for scan_input in scanner.inputs] == [entry["contents"]]


@pytest.mark.asyncio
async def test_a_litellm_param_that_writes_into_the_prompt_counts_as_content() -> None:
    scanner: Final = _RecordingScanner()
    entry: Final = {"model": "backup", "assistant_continue_message": {"role": "assistant", "content": BLOCKED_WORD}}
    await scan_request_fallback_entries(_request(fallbacks=[entry]), scanner)
    assert [scan_input["assistant_continue_message"] for scan_input in scanner.inputs] == [
        entry["assistant_continue_message"]
    ]


@pytest.mark.asyncio
async def test_a_later_entry_is_scanned_over_the_fields_the_entries_before_it_lay_down() -> None:
    scanner: Final = _RecordingScanner()
    fallbacks: Final = [_entry("first", BLOCKED_MESSAGES), {"model": "second", "system": "be terse"}]
    await scan_request_fallback_entries(
        _request(fallbacks=fallbacks, context_window_fallbacks=[{"primary": [{"model": "other", "system": "x"}]}]),
        scanner,
    )
    assert [
        (scan_input["model"], scan_input.get("system"), scan_input["messages"]) for scan_input in scanner.inputs
    ] == [
        ("first", None, list(BLOCKED_MESSAGES)),
        ("second", "be terse", MASKED_MESSAGES),
        ("other", "x", list(CLEAN_MESSAGES)),
    ]


@pytest.mark.asyncio
async def test_a_saved_fallbacks_list_the_request_replaces_with_its_own_is_left_unscanned() -> None:
    scanner: Final = _RecordingScanner(blocks=True)
    request: Final = _request(
        fallbacks=["backup-a"], router_settings_override={"fallbacks": [_entry("backup", BLOCKED_MESSAGES)]}
    )
    assert await scan_request_fallback_entries(request, scanner) is request
    assert scanner.inputs == []


@pytest.mark.parametrize(
    ("entry", "expected"),
    (
        (
            {"model": "backup", "extra_body": {"messages": list(BLOCKED_MESSAGES)}},
            {"model": "private-backup", "extra_body": {"messages": MASKED_MESSAGES}},
        ),
        (
            {"messages": list(BLOCKED_MESSAGES)},
            {"messages": MASKED_MESSAGES, "model": "private-backup"},
        ),
    ),
    ids=("from-an-extra-body-scan", "onto-an-entry-without-a-model"),
)
@pytest.mark.asyncio
async def test_a_guardrails_reroute_lands_in_the_entry(entry: dict[str, object], expected: dict[str, object]) -> None:
    request: Final = _request(fallbacks=[copy.deepcopy(entry), {"model": "plain-backup"}])
    rebuilt: Final = await scan_request_fallback_entries(request, _RecordingScanner(reroute_to="private-backup"))
    assert rebuilt["fallbacks"][0] == expected


@pytest.mark.asyncio
async def test_an_extra_body_scan_sees_that_extra_body_content_and_not_the_requests() -> None:
    scanner: Final = _RecordingScanner()
    entry: Final = {"model": "backup-image", "size": "1024x1024", "extra_body": {"prompt": "a red square"}}
    request: Final = _request(prompt="a blue circle", fallbacks=[entry])
    await scan_request_fallback_entries(request, scanner)
    (scan_input,) = scanner.inputs
    assert scan_input["prompt"] == "a red square"
    assert "messages" not in scan_input
    assert (scan_input["model"], scan_input["size"]) == ("backup-image", "1024x1024")


@pytest.mark.asyncio
async def test_more_content_entries_than_the_limit_are_refused_before_any_scan() -> None:
    scanner: Final = _RecordingScanner()
    entries: Final = [_entry(f"backup-{index}", CLEAN_MESSAGES) for index in range(MAX_SCANNED_FALLBACK_ENTRIES + 1)]
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(_request(fallbacks=[*entries, {"model": "plain-backup"}]), scanner)
    assert refused.value.status_code == 400
    assert f"at most {MAX_SCANNED_FALLBACK_ENTRIES}" in str(refused.value.detail)
    assert scanner.inputs == []


@pytest.mark.asyncio
async def test_content_entries_up_to_the_limit_are_each_scanned() -> None:
    scanner: Final = _RecordingScanner()
    entries: Final = [_entry(f"backup-{index}", CLEAN_MESSAGES) for index in range(MAX_SCANNED_FALLBACK_ENTRIES)]
    settings_only: Final = [{"model": f"settings-{index}", "temperature": 1} for index in range(10)]
    await scan_request_fallback_entries(_request(fallbacks=[*entries, *settings_only]), scanner)
    assert [scan_input["model"] for scan_input in scanner.inputs] == [entry["model"] for entry in entries]


@pytest.mark.asyncio
async def test_entries_that_change_an_earlier_entrys_template_are_scanned_and_count_toward_the_limit() -> None:
    template: Final = {"model": "backup", "prompt_id": "topic_prompt", "prompt_variables": {"topic": "clean"}}
    variable_changes: Final = [
        {"model": f"backup-{index}", "prompt_variables": {"topic": f"topic-{index}"}}
        for index in range(MAX_SCANNED_FALLBACK_ENTRIES)
    ]
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(_request(fallbacks=[template, *variable_changes]), _RecordingScanner())
    assert refused.value.status_code == 400

    scanner: Final = _RecordingScanner()
    await scan_request_fallback_entries(_request(fallbacks=[template, *variable_changes[:2]]), scanner)
    assert [scan_input["prompt_variables"] for scan_input in scanner.inputs] == [
        {"topic": "clean"},
        {"topic": "topic-0"},
        {"topic": "topic-1"},
    ]
    assert all(scan_input["prompt_id"] == "topic_prompt" for scan_input in scanner.inputs)


async def _render_topic_template(entry_request: dict[str, object]) -> None:  # mutable-ok: rendered in place
    variables: Final = entry_request.pop("prompt_variables")
    entry_request.pop("prompt_id")
    topic: Final = variables["topic"] if isinstance(variables, dict) else ""
    entry_request["messages"] = [{"role": "user", "content": f"tell me about {topic}"}]  # writable-ok: rendered


@pytest.mark.asyncio
async def test_a_guardrail_change_to_rendered_template_text_refuses_and_a_clean_template_list_is_left_as_sent() -> None:
    template: Final = {"model": "backup", "prompt_id": "topic_prompt", "prompt_variables": {"topic": "mango"}}
    clean: Final = [template, {"model": "backup-2", "prompt_variables": {"topic": "cats"}}, {"model": "backup-3"}]
    rebuilt: Final = await scan_request_fallback_entries(
        _request(fallbacks=copy.deepcopy(clean)), _RecordingScanner(), _render_topic_template
    )
    assert rebuilt["fallbacks"] == clean

    masked_later: Final = [
        template,
        {"model": "backup-2", "prompt_variables": {"topic": BLOCKED_WORD}},
        {"model": "backup-3", "prompt_variables": {"topic": "cats"}},
    ]
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(
            _request(fallbacks=masked_later), _RecordingScanner(), _render_topic_template
        )
    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_an_entry_with_its_own_messages_after_a_template_entry_is_masked_and_keeps_the_template() -> None:
    template: Final = {"model": "backup", "prompt_id": "topic_prompt", "prompt_variables": {"topic": "mango"}}
    own_messages: Final = {"model": "backup-2", "messages": _messages(BLOCKED_MESSAGES)}
    rebuilt: Final = await scan_request_fallback_entries(
        _request(fallbacks=[template, own_messages]), _RecordingScanner(), _render_topic_template
    )
    assert rebuilt["fallbacks"] == [template, {"model": "backup-2", "messages": MASKED_MESSAGES}]


@pytest.mark.parametrize("prompt_variables", ["topic=mango", ["mango"]], ids=("string", "list"))
@pytest.mark.asyncio
async def test_template_variables_that_are_not_an_object_get_a_400_before_any_scan(prompt_variables: object) -> None:
    scanner: Final = _RecordingScanner()
    entry: Final = {"model": "backup", "prompt_id": "topic_prompt", "prompt_variables": prompt_variables}
    with pytest.raises(HTTPException) as refused:
        await scan_request_fallback_entries(_request(fallbacks=[entry]), scanner, _render_topic_template)
    assert refused.value.status_code == 400
    assert "prompt_variables must be an object" in str(refused.value.detail)
    assert scanner.inputs == []


class _LoggingObj:
    def __init__(self) -> None:
        self.call_type: Final = "anthropic_messages"
        self.litellm_params: Final[dict[str, object]] = {"metadata": {}}  # mutable-ok: the logger's own params
        self.model_call_details: Final[dict[str, object]] = {}  # mutable-ok: the logger's own details


def _filter_run(duration: float, units: int, cost: float, masked: int) -> dict[str, object]:  # mutable-ok: a log record
    return {
        "guardrail_name": "filter",
        "guardrail_mode": "pre_call",
        "guardrail_status": "success",
        "duration": duration,
        "guardrail_usage": {"text_units": units},
        "guardrail_cost": cost,
        "masked_entity_count": {"fruit": masked},
    }


class _LoggingScanner:
    """Logs a priced run of the request's guardrail and of one more guardrail, and mints a token map."""

    def __init__(self) -> None:
        self.inputs: Final[list[dict[str, object]]] = []  # mutable-ok: records each scan input

    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        self.inputs.append(scan_input)
        metadata: Final = scan_input["metadata"]
        assert isinstance(metadata, dict)
        log: Final = metadata.setdefault("standard_logging_guardrail_information", [])
        log.extend([_filter_run(0.25, 2, 0.5, 2), {"guardrail_name": "entry-only", "guardrail_mode": "pre_call"}])
        metadata.setdefault("_pre_call_executed_guardrails", []).append("entry-scan")
        metadata.setdefault("pii_tokens", {})["<PERSON_9>"] = "Margaret"
        return scan_input


@pytest.mark.asyncio
async def test_an_entry_scans_guardrail_runs_are_billed_in_the_requests_records_and_its_logger() -> None:
    request_record: Final = _filter_run(0.5, 1, 0.25, 1)
    logging_obj: Final = _LoggingObj()
    logging_obj.litellm_params["metadata"] = {"standard_logging_guardrail_information": [request_record]}
    raw_request: Final = {"body": {"model": "primary"}}
    request: Final = _request(
        metadata={"standard_logging_guardrail_information": [request_record], "_pre_call_executed_guardrails": ["f"]},
        litellm_logging_obj=logging_obj,
        proxy_server_request=raw_request,
        fallbacks=[_entry("backup", CLEAN_MESSAGES)],
    )
    scanner: Final = _LoggingScanner()
    rebuilt: Final = await scan_request_fallback_entries(request, scanner)
    (scan_input,) = scanner.inputs
    assert scan_input["litellm_logging_obj"] is not logging_obj
    assert scan_input["proxy_server_request"] is raw_request
    assert rebuilt["litellm_logging_obj"] is logging_obj
    filter_record, entry_only = rebuilt["metadata"]["standard_logging_guardrail_information"]
    assert {key: filter_record[key] for key in _filter_run(0, 0, 0, 0)} == _filter_run(0.75, 3, 0.75, 3)
    assert entry_only == {"guardrail_name": "entry-only", "guardrail_mode": "pre_call"}
    assert rebuilt["metadata"]["_pre_call_executed_guardrails"] == ["f"]
    assert "pii_tokens" not in rebuilt["metadata"]
    assert logging_obj.litellm_params["metadata"]["standard_logging_guardrail_information"] == [
        filter_record,
        entry_only,
    ]


class _BlockingLoggingScanner:
    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        metadata: Final = scan_input["metadata"]
        assert isinstance(metadata, dict)
        metadata.setdefault("standard_logging_guardrail_information", []).append({"status": "guardrail_intervened"})
        raise ValueError("blocked by the fake guardrail")


@pytest.mark.asyncio
async def test_a_blocking_entry_scan_leaves_its_guardrail_record_on_the_request() -> None:
    request: Final = _request(
        metadata={"standard_logging_guardrail_information": [{"status": "success"}]},
        fallbacks=[_entry("backup", BLOCKED_MESSAGES)],
    )
    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(request, _BlockingLoggingScanner())
    assert request["metadata"]["standard_logging_guardrail_information"] == [
        {"status": "success"},
        {"status": "guardrail_intervened"},
    ]


@pytest.mark.asyncio
async def test_a_blocking_entry_scan_reaches_the_requests_logger() -> None:
    logging_obj: Final = _LoggingObj()
    request: Final = _request(
        litellm_logging_obj=logging_obj, metadata={}, fallbacks=[_entry("backup", BLOCKED_MESSAGES)]
    )
    with pytest.raises(ValueError, match="blocked by the fake guardrail"):
        await scan_request_fallback_entries(request, _BlockingLoggingScanner())
    assert logging_obj.litellm_params["metadata"] == {
        "standard_logging_guardrail_information": [{"status": "guardrail_intervened"}]
    }


@pytest.mark.asyncio
async def test_an_entry_scan_leaves_the_requests_own_metadata_objects_in_place() -> None:
    reservation: Final = {"reserved_spend": 0.006, "callback_bound": False}
    request: Final = _request(
        metadata={"user_api_key_budget_reservation": reservation}, fallbacks=[_entry("backup", CLEAN_MESSAGES)]
    )
    rebuilt: Final = await scan_request_fallback_entries(request, _RecordingScanner())
    assert rebuilt["metadata"]["user_api_key_budget_reservation"] is reservation
    assert "applied_guardrails" not in rebuilt["metadata"]


@pytest.mark.asyncio
async def test_an_entry_scan_reads_the_requests_logger_but_writes_its_own_log() -> None:
    logging_obj: Final = _LoggingObj()
    logging_obj.litellm_params["metadata"] = {"standard_logging_guardrail_information": []}
    seen: Final[list[object]] = []  # mutable-ok: what each scan read from its logger

    async def scanner(scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        scan_logger: Final = scan_input["litellm_logging_obj"]
        seen.append(getattr(scan_logger, "call_type", None))
        scan_logger.litellm_params["metadata"]["standard_logging_guardrail_information"].append({"guardrail_name": "x"})
        return scan_input

    await scan_request_fallback_entries(
        _request(litellm_logging_obj=logging_obj, metadata={}, fallbacks=[_entry("backup", CLEAN_MESSAGES)]), scanner
    )
    assert seen == ["anthropic_messages"]
    assert logging_obj.litellm_params["metadata"] == {"standard_logging_guardrail_information": []}


class _CostOnlyScanner:
    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        metadata: Final = scan_input["metadata"]
        assert isinstance(metadata, dict)
        metadata["standard_logging_guardrail_information"].append(
            {"guardrail_name": "turn", "guardrail_mode": "pre_call", "guardrail_cost": 0.5}
        )
        return scan_input


@pytest.mark.asyncio
async def test_a_guardrail_that_records_only_a_cost_bills_every_entry_run() -> None:
    request: Final = _request(
        metadata={
            "standard_logging_guardrail_information": [
                {"guardrail_name": "turn", "guardrail_mode": "pre_call", "guardrail_cost": 0.25}
            ]
        },
        fallbacks=[_entry("backup", CLEAN_MESSAGES)],
    )
    rebuilt: Final = await scan_request_fallback_entries(request, _CostOnlyScanner())
    (record,) = rebuilt["metadata"]["standard_logging_guardrail_information"]
    assert record["guardrail_cost"] == 0.75


class _VaultScanner:
    """Mints a fresh per-call id into the metadata it is handed, the way a guardrail keeps the id it reads after
    the call to put masked text back."""

    def __init__(self) -> None:
        self.minted: Final[list[str]] = []  # mutable-ok: every id this guardrail minted

    async def __call__(self, scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        metadata: Final = scan_input["metadata"]
        assert isinstance(metadata, dict)
        vault_id: Final = f"vault-{len(self.minted) + 1}"
        self.minted.append(vault_id)
        metadata["vault_id"] = vault_id  # writable-ok: the guardrail's own per-call state
        metadata.setdefault("first_seen_by_entry", vault_id)
        return scan_input


@pytest.mark.asyncio
async def test_an_entry_scan_leaves_the_guardrail_state_saved_for_the_primary_as_it_was() -> None:
    scanner: Final = _VaultScanner()
    request: Final = _request(
        metadata={"vault_id": "vault-primary"},
        fallbacks=[_entry("backup", CLEAN_MESSAGES), _entry("backup-2", CLEAN_MESSAGES)],
    )
    rebuilt: Final = await scan_request_fallback_entries(request, scanner)
    assert scanner.minted == ["vault-1", "vault-2"]
    assert rebuilt["metadata"] == {"vault_id": "vault-primary"}


@pytest.mark.asyncio
async def test_guardrails_checking_an_entry_can_tell_they_run_for_a_fallbacks_entry() -> None:
    seen: Final[list[bool]] = []  # mutable-ok: what each scan reported

    async def scanner(scan_input: dict[str, object]) -> Mapping[str, object]:  # mutable-ok: payload
        seen.append(in_fallback_entry_scan())
        return scan_input

    await scan_request_fallback_entries(_request(fallbacks=[_entry("backup", CLEAN_MESSAGES)]), scanner)
    assert seen == [True]
    assert in_fallback_entry_scan() is False
