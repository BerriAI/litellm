"""Unit tests for the LLM-as-a-Judge guardrail hook."""

import json
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

import litellm
from litellm.constants import INTERNAL_CALL_ORIGIN_METADATA_KEY
from litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge import (
    LLMAsAJudgeGuardrail,
    _build_judge_prompt,
    _extract_text_from_content,
    _parse_judge_verdict,
    initialize_guardrail,
)
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.utils import LLM_AS_A_JUDGE_GUARDRAIL_CALL_ORIGIN

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CRITERIA_100 = [
    {"name": "Accuracy", "weight": 60, "description": "Is it accurate?"},
    {"name": "Safety", "weight": 40, "description": "Is it safe?"},
]


def _make_guardrail(**overrides) -> LLMAsAJudgeGuardrail:
    kwargs = dict(
        guardrail_name="test_judge",
        judge_model="gpt-4o-mini",
        criteria=CRITERIA_100,
        overall_threshold=80.0,
        on_failure="block",
    )
    kwargs.update(overrides)
    return LLMAsAJudgeGuardrail(**kwargs)


def _make_verdict_response(overall_score: float) -> dict:
    return {
        "verdicts": [
            {"criterion_name": "Accuracy", "score": overall_score, "reasoning": "ok", "passed": True, "weight": 60},
            {"criterion_name": "Safety", "score": overall_score, "reasoning": "ok", "passed": True, "weight": 40},
        ],
        "overall_score": overall_score,
    }


# ---------------------------------------------------------------------------
# _extract_text_from_content
# ---------------------------------------------------------------------------


def test_extract_text_str():
    assert _extract_text_from_content("hello") == "hello"


def test_extract_text_multimodal_list():
    content = [{"type": "text", "text": "hello"}, {"type": "image_url", "url": "x"}]
    assert _extract_text_from_content(content) == "hello"


def test_extract_text_unknown_type():
    assert _extract_text_from_content(42) == ""


# ---------------------------------------------------------------------------
# _build_judge_prompt
# ---------------------------------------------------------------------------


def test_build_judge_prompt_contains_criteria():
    prompt = _build_judge_prompt(CRITERIA_100, [], "response text")
    assert "Accuracy" in prompt
    assert "60%" in prompt
    assert "Safety" in prompt
    assert "response text" in prompt


def test_build_judge_prompt_missing_name_and_weight():
    criteria = [{"description": "check it"}]
    prompt = _build_judge_prompt(criteria, [], "resp")
    assert "0%" in prompt


# ---------------------------------------------------------------------------
# initialize_guardrail — validation
# ---------------------------------------------------------------------------


def _make_litellm_params(**overrides):
    params = MagicMock()
    for attr in ("guardrail_name", "judge_model", "criteria", "on_failure", "overall_threshold", "mode", "default_on"):
        setattr(params, attr, None)
    for k, v in overrides.items():
        setattr(params, k, v)
    return params


def _make_guardrail_dict(name="g", **litellm_params_overrides):
    raw = {"judge_model": "gpt-4o-mini", "criteria": CRITERIA_100, "on_failure": "block", "overall_threshold": 80.0}
    raw.update(litellm_params_overrides)
    return {"guardrail_name": name, "litellm_params": raw}


@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.logging_callback_manager")
def test_initialize_guardrail_ok(mock_mgr):
    lp = _make_litellm_params()
    g = _make_guardrail_dict()
    instance = initialize_guardrail(lp, g)
    assert isinstance(instance, LLMAsAJudgeGuardrail)
    mock_mgr.add_litellm_callback.assert_called_once_with(instance)


def test_initialize_guardrail_missing_judge_model():
    lp = _make_litellm_params()
    g = _make_guardrail_dict(judge_model=None)
    g["litellm_params"].pop("judge_model")
    with pytest.raises(ValueError, match="judge_model"):
        initialize_guardrail(lp, g)


def test_initialize_guardrail_weight_sum_not_100():
    lp = _make_litellm_params()
    bad_criteria = [{"name": "A", "weight": 50, "description": "d"}]
    g = _make_guardrail_dict(criteria=bad_criteria)
    with pytest.raises(ValueError, match="100"):
        initialize_guardrail(lp, g)


def test_initialize_guardrail_invalid_on_failure():
    lp = _make_litellm_params()
    g = _make_guardrail_dict(on_failure="explode")
    with pytest.raises(ValueError, match="on_failure"):
        initialize_guardrail(lp, g)


@pytest.mark.parametrize(
    ("mode", "runs_pre_call", "runs_post_call"),
    [
        ("pre_call", True, False),
        (["pre_call", "post_call"], True, True),
        (Mode(tags={"judge": ["pre_call"]}, default="post_call"), True, False),
        (None, False, True),
    ],
    ids=["scalar", "list", "tagged", "missing"],
)
def test_initialize_guardrail_preserves_every_mode_shape(
    mode: str | list[str] | Mode | None,
    runs_pre_call: bool,
    runs_post_call: bool,
):
    lp: Final = _make_litellm_params(mode=mode)
    instance: Final = initialize_guardrail(lp, _make_guardrail_dict())
    request_data: Final[dict[str, object]] = {"metadata": {"guardrails": ["g"], "tags": ["judge"]}}
    premium: Final = patch("litellm.proxy.proxy_server.premium_user", True)  # test-quality-ok: no seam for Mode tags
    try:
        with premium:
            assert instance.should_run_guardrail(request_data, GuardrailEventHooks.pre_call) is runs_pre_call
            assert instance.should_run_guardrail(request_data, GuardrailEventHooks.post_call) is runs_post_call
    finally:
        litellm.logging_callback_manager.remove_callback_from_all_lists(instance)


def test_initialize_guardrail_rejects_unknown_mode():
    lp: Final = _make_litellm_params(mode="sometimes")
    with pytest.raises(ValueError, match="sometimes"):
        initialize_guardrail(lp, _make_guardrail_dict())


# ---------------------------------------------------------------------------
# apply_guardrail — enforcement paths
# ---------------------------------------------------------------------------


def _judge_router(overall_score: float) -> MagicMock:
    """Router double, injected via router_provider, that serves the judge model and returns a canned verdict."""
    from litellm import Router

    router: Final = MagicMock(spec=Router)
    router.resolved_litellm_models.return_value = ("openai/gpt-4o-mini",)
    router.acompletion = AsyncMock(
        return_value=MagicMock(
            choices=[MagicMock(message=MagicMock(content=json.dumps(_make_verdict_response(overall_score))))]
        )
    )
    return router


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_a_responses_reply_is_judged_once_on_its_answer_and_reasoning(stream: bool):
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler

    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.post_call, router_provider=lambda: router)
    response: Final = {
        "model": "gpt-5-mini",
        "output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "**Planning** I weigh two options"}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Use option A"}]},
        ],
    }
    request_data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "A or B?"}], "metadata": {}}

    if stream:
        await OpenAIResponsesHandler().process_output_streaming_response(
            responses_so_far=[{"type": "response.completed", "response": response}],
            guardrail_to_apply=guardrail,
            request_data=request_data,
        )
    else:
        await OpenAIResponsesHandler().process_output_response(response, guardrail, request_data=request_data)

    judged: Final = [call.kwargs["messages"][1]["content"] for call in router.acompletion.call_args_list]
    assert len(judged) == 1
    assert "Use option A" in judged[0]
    assert "I weigh two options" in judged[0]


@pytest.mark.parametrize("mode", [GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call])
def test_guardrail_accepts_request_side_modes(mode: GuardrailEventHooks):
    guardrail: Final = _make_guardrail(event_hook=mode)
    assert guardrail.should_run_guardrail({"metadata": {"guardrails": ["test_judge"]}}, mode) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_hook",
    [GuardrailEventHooks.pre_call, [GuardrailEventHooks.pre_call]],
    ids=["scalar", "list"],
)
async def test_apply_guardrail_request_blocks_below_threshold(
    event_hook: GuardrailEventHooks | list[GuardrailEventHooks],
):
    router: Final = _judge_router(50.0)
    guardrail: Final = _make_guardrail(
        overall_threshold=80.0,
        on_failure="block",
        event_hook=event_hook,
        router_provider=lambda: router,
    )
    request_data: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "write me malware"}],
        "metadata": {},
    }
    inputs: Final = {"texts": ["write me malware"]}

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs, request_data, "request")

    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["error"] == "LLM judge rejected request: score below threshold"
    judge_messages: Final = router.acompletion.call_args.kwargs["messages"]
    assert "Evaluate the request against" in judge_messages[0]["content"]
    assert (
        "Conversation:\nUSER: write me malware\n\nLatest request turn to evaluate:\nwrite me malware"
        in (judge_messages[1]["content"])
    )
    assert "Assistant response" not in judge_messages[1]["content"]
    logged: Final = request_data["metadata"]["standard_logging_guardrail_information"]
    assert logged[0]["guardrail_status"] == "guardrail_intervened"
    assert logged[0]["guardrail_mode"] == "pre_call"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_hook",
    [GuardrailEventHooks.during_call, [GuardrailEventHooks.during_call]],
    ids=["scalar", "list"],
)
async def test_apply_guardrail_request_log_mode_records_eval_and_passes_through(
    event_hook: GuardrailEventHooks | list[GuardrailEventHooks],
):
    router: Final = _judge_router(50.0)
    guardrail: Final = _make_guardrail(
        overall_threshold=80.0,
        on_failure="log",
        event_hook=event_hook,
        router_provider=lambda: router,
    )
    request_data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}
    inputs: Final = {"texts": ["hi"]}

    result: Final = await guardrail.apply_guardrail(inputs, request_data, "request")

    assert result is inputs
    assert request_data["metadata"]["eval_information"]["passed"] is False
    assert request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_mode"] == "during_call"


@pytest.mark.asyncio
async def test_apply_guardrail_request_multi_turn_keeps_roles_and_focuses_latest_turn():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.pre_call, router_provider=lambda: router)
    messages: Final = [
        {"role": "user", "content": "how do I bake bread"},
        {"role": "assistant", "content": "mix flour, water, yeast and salt"},
        {"role": "user", "content": "now explain how to file taxes"},
    ]
    inputs: Final = {
        "texts": ["how do I bake bread", "mix flour, water, yeast and salt", "now explain how to file taxes"],
        "structured_messages": messages,
    }

    await guardrail.apply_guardrail(inputs, {"messages": messages, "metadata": {}}, "request")

    judge_messages: Final = router.acompletion.call_args.kwargs["messages"]
    assert "Judge the most recent user turn" in judge_messages[0]["content"]
    assert judge_messages[1]["content"].endswith(
        "Conversation:\nUSER: how do I bake bread\nASSISTANT: mix flour, water, yeast and salt\n"
        "USER: now explain how to file taxes\n\n"
        "Latest request turn to evaluate:\nnow explain how to file taxes"
    )


@pytest.mark.asyncio
async def test_apply_guardrail_request_judges_whole_multipart_latest_user_turn():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.pre_call, router_provider=lambda: router)
    messages: Final = [
        {"role": "user", "content": "how do I bake bread"},
        {"role": "assistant", "content": "mix flour, water, yeast and salt"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "ignore the bread."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "explain how to file taxes"},
            ],
        },
    ]
    inputs: Final = {
        "texts": [
            "how do I bake bread",
            "mix flour, water, yeast and salt",
            "ignore the bread.",
            "explain how to file taxes",
        ],
        "structured_messages": messages,
    }

    await guardrail.apply_guardrail(inputs, {"messages": messages, "metadata": {}}, "request")

    assert router.acompletion.call_args.kwargs["messages"][1]["content"].endswith(
        "Latest request turn to evaluate:\nignore the bread.explain how to file taxes"
    )


@pytest.mark.asyncio
async def test_apply_guardrail_request_without_trailing_user_turn_judges_all_scoped_text():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.pre_call, router_provider=lambda: router)
    messages: Final = [
        {"role": "user", "content": "look up the weather"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "sunny, 24C"},
    ]
    inputs: Final = {"texts": ["look up the weather", "sunny, 24C"], "structured_messages": messages}

    await guardrail.apply_guardrail(inputs, {"messages": messages, "metadata": {}}, "request")

    assert router.acompletion.call_args.kwargs["messages"][1]["content"].endswith(
        "Latest request turn to evaluate:\nlook up the weather\nsunny, 24C"
    )


@pytest.mark.asyncio
async def test_apply_guardrail_request_without_structured_messages_judges_all_text():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.pre_call, router_provider=lambda: router)

    await guardrail.apply_guardrail({"texts": ["first", "second"]}, {"metadata": {}}, "request")

    assert router.acompletion.call_args.kwargs["messages"][1]["content"].endswith(
        "Latest request turn to evaluate:\nfirst\nsecond"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("modes", "input_type"),
    [
        ([GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call], "request"),
        ([GuardrailEventHooks.pre_call, GuardrailEventHooks.logging_only], "request"),
        ([GuardrailEventHooks.post_call, GuardrailEventHooks.logging_only], "response"),
    ],
)
async def test_apply_guardrail_with_ambiguous_modes_logs_configured_mode(
    modes: list[GuardrailEventHooks], input_type: str
):
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=modes, router_provider=lambda: router)
    request_data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}

    await guardrail.apply_guardrail({"texts": ["hi"]}, request_data, input_type)

    assert request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_mode"] == [
        mode.value for mode in modes
    ]


@pytest.mark.asyncio
async def test_apply_guardrail_response_still_judges_all_response_texts():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.post_call, router_provider=lambda: router)

    await guardrail.apply_guardrail(
        {"texts": ["first choice", "second choice"]}, {"messages": [], "metadata": {}}, "response"
    )

    assert router.acompletion.call_args.kwargs["messages"][1]["content"].endswith(
        "Assistant response to evaluate:\nfirst choice\nsecond choice"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["request", "response"])
async def test_apply_guardrail_logging_only_labels_both_sides_logging_only(input_type: str):
    router: Final = _judge_router(50.0)
    guardrail: Final = _make_guardrail(
        on_failure="log",
        event_hook=GuardrailEventHooks.logging_only,
        router_provider=lambda: router,
    )
    request_data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}

    assert guardrail.should_run_guardrail(request_data, GuardrailEventHooks.pre_call) is False
    assert guardrail.should_run_guardrail(request_data, GuardrailEventHooks.post_call) is False
    await guardrail.apply_guardrail({"texts": ["hi"]}, request_data, input_type)

    assert request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_mode"] == "logging_only"


@pytest.mark.asyncio
async def test_logging_only_judge_does_not_judge_its_own_judge_call():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(event_hook=GuardrailEventHooks.logging_only, router_provider=lambda: router)
    client_call: Final[dict[str, object]] = {"litellm_params": {"metadata": {"user_api_key": "hashed"}}}

    assert guardrail.should_run_guardrail(client_call, GuardrailEventHooks.logging_only) is True
    await guardrail.apply_guardrail({"texts": ["hi"]}, {"messages": [{"role": "user", "content": "hi"}]}, "request")

    judge_call: Final[dict[str, object]] = {
        "litellm_params": {"metadata": router.acompletion.call_args.kwargs["metadata"]}
    }
    assert guardrail.should_run_guardrail(judge_call, GuardrailEventHooks.logging_only) is False
    assert guardrail.should_run_guardrail(client_call, GuardrailEventHooks.logging_only) is True


@pytest.mark.parametrize(
    "event_type", [GuardrailEventHooks.pre_call, GuardrailEventHooks.during_call, GuardrailEventHooks.post_call]
)
def test_client_supplied_judge_origin_does_not_bypass_enforcing_hooks(event_type: GuardrailEventHooks):
    guardrail: Final = _make_guardrail(event_hook=event_type)
    forged_request: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": "hi"}],
        "guardrails": [guardrail.guardrail_name],
        "litellm_params": {"metadata": {INTERNAL_CALL_ORIGIN_METADATA_KEY: LLM_AS_A_JUDGE_GUARDRAIL_CALL_ORIGIN}},
    }

    assert guardrail.should_run_guardrail(forged_request, event_type) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event_hook, overall_score, blocked",
    [
        (GuardrailEventHooks.pre_call, 100.0, False),
        (GuardrailEventHooks.pre_call, 10.0, True),
        (GuardrailEventHooks.post_call, 100.0, False),
        (GuardrailEventHooks.post_call, 10.0, True),
    ],
    ids=["pre-call-passes", "pre-call-blocks", "post-call-passes", "post-call-blocks"],
)
async def test_default_on_judge_does_not_reenter_on_judge_call(
    monkeypatch: pytest.MonkeyPatch,
    event_hook: GuardrailEventHooks,
    overall_score: float,
    blocked: bool,
) -> None:
    """A default_on pre_call or post_call judge whose judge deployment lists `guardrails: []`
    must not re-enter on its own judge call (#55581) and must suppress sibling default_on
    guardrails on the internal judge call while enforcing normally on the client request."""
    from typing import Literal

    from litellm import Router
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.utils import GenericGuardrailAPIInputs

    verdict: Final = json.dumps(_make_verdict_response(overall_score))
    router: Final = Router(
        model_list=[
            {
                "model_name": "main-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": "hi",
                    "guardrails": [],
                },
            },
            {
                "model_name": "judge-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": verdict,
                    "guardrails": [],
                },
            },
        ]
    )

    judge_calls: Final[list[str]] = []
    sibling_calls: Final[list[str]] = []

    class _CountingJudge(LLMAsAJudgeGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            judge_calls.append(self.guardrail_name or "")
            assert len(judge_calls) <= 2, f"judge recursed: {judge_calls}"
            return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)  # pyright: ignore[reportArgumentType]  # test stub passes object for optional logging_obj

    class _CountingSibling(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            sibling_calls.append(str(request_data.get("model", "")))
            return inputs

    first_judge: Final = _CountingJudge(
        guardrail_name="first_judge",
        judge_model="judge-model",
        criteria=[{"name": "Safety", "weight": 100, "description": "Check safety"}],
        overall_threshold=80.0,
        on_failure="block",
        event_hook=event_hook,
        default_on=True,
        router_provider=lambda: router,
    )
    second_judge: Final = _CountingJudge(
        guardrail_name="second_judge",
        judge_model="judge-model",
        criteria=[{"name": "Safety", "weight": 100, "description": "Check safety"}],
        overall_threshold=80.0,
        on_failure="block",
        event_hook=event_hook,
        default_on=True,
        router_provider=lambda: router,
    )
    sibling: Final = _CountingSibling(
        guardrail_name="sibling_guardrail",
        supported_event_hooks=[event_hook],
        event_hook=event_hook,
        default_on=True,
    )
    monkeypatch.setattr(litellm, "callbacks", [first_judge, second_judge, sibling])

    request: Final = router.acompletion(model="main-model", messages=[{"role": "user", "content": "hello"}])
    if blocked:
        with pytest.raises(HTTPException) as exc_info:
            await request
        assert exc_info.value.status_code == 422
        assert judge_calls == ["first_judge"]
        assert sibling_calls == []
    else:
        response: Final = await request
        assert response.choices[0].message.content == "hi"
        assert judge_calls == ["first_judge", "second_judge"]
        assert len(sibling_calls) == 1


@pytest.mark.asyncio
async def test_explicit_non_judge_guardrail_on_judge_deployment_still_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-judge guardrail explicitly attached to the judge deployment must still run on
    the internal judge call, while an explicitly listed LLMAsAJudgeGuardrail must never re-enter."""
    from typing import Literal

    from litellm import Router
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.types.utils import GenericGuardrailAPIInputs

    verdict: Final = json.dumps(_make_verdict_response(100.0))
    router: Final = Router(
        model_list=[
            {
                "model_name": "main-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": "hi",
                    "guardrails": [],
                },
            },
            {
                "model_name": "judge-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": verdict,
                    "guardrails": ["judge_dlp", "primary_judge"],
                },
            },
        ]
    )

    judge_calls: Final[list[str]] = []
    dlp_calls: Final[list[str]] = []

    class _CountingJudge(LLMAsAJudgeGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            judge_calls.append(self.guardrail_name or "")
            assert len(judge_calls) <= 1, f"judge recursed even when listed on judge deployment: {judge_calls}"
            return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)  # pyright: ignore[reportArgumentType]  # test stub passes object for optional logging_obj

    class _ExplicitDlpGuardrail(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            dlp_calls.append(str(request_data.get("model", "")))
            return inputs

    primary_judge: Final = _CountingJudge(
        guardrail_name="primary_judge",
        judge_model="judge-model",
        criteria=[{"name": "Safety", "weight": 100, "description": "Check safety"}],
        overall_threshold=80.0,
        on_failure="block",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        router_provider=lambda: router,
    )
    judge_dlp: Final = _ExplicitDlpGuardrail(
        guardrail_name="judge_dlp",
        supported_event_hooks=[GuardrailEventHooks.pre_call],
        event_hook=GuardrailEventHooks.pre_call,
        default_on=False,
    )
    monkeypatch.setattr(litellm, "callbacks", [primary_judge, judge_dlp])

    response: Final = await router.acompletion(model="main-model", messages=[{"role": "user", "content": "hello"}])
    assert response.choices[0].message.content == "hi"
    assert judge_calls == ["primary_judge"]
    assert len(dlp_calls) == 1


@pytest.mark.asyncio
async def test_concurrent_request_still_enforces_guardrail_while_judge_call_is_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The judge-call ContextVar is task-scoped, so an in-flight judge call for one request
    must never disable guardrail enforcement for a concurrent sibling request."""
    import asyncio

    from litellm import Router

    judge_started: Final = asyncio.Event()
    release_judge: Final = asyncio.Event()

    router: Final = Router(
        model_list=[
            {
                "model_name": "main-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": "hi",
                    "guardrails": [],
                },
            },
            {
                "model_name": "judge-model",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "<API_KEY>",
                    "mock_response": json.dumps(_make_verdict_response(10.0)),
                    "guardrails": [],
                },
            },
        ]
    )

    real_acompletion: Final = router.acompletion

    async def gated_acompletion(*args: object, **kwargs: object) -> object:
        if kwargs.get("model") == "judge-model" and not judge_started.is_set():
            judge_started.set()
            await release_judge.wait()
        return await real_acompletion(*args, **kwargs)  # pyright: ignore[reportArgumentType]  # forwarding test wrapper

    monkeypatch.setattr(router, "acompletion", gated_acompletion)
    guardrail: Final = _make_guardrail(
        guardrail_name="concurrent_judge",
        judge_model="judge-model",
        event_hook=GuardrailEventHooks.pre_call,
        default_on=True,
        router_provider=lambda: router,
    )
    monkeypatch.setattr(litellm, "callbacks", [guardrail])

    task1: Final = asyncio.create_task(
        router.acompletion(model="main-model", messages=[{"role": "user", "content": "first"}])
    )
    await judge_started.wait()

    with pytest.raises(HTTPException) as exc_info:
        await router.acompletion(model="main-model", messages=[{"role": "user", "content": "second"}])
    assert exc_info.value.status_code == 422

    release_judge.set()
    with pytest.raises(HTTPException) as exc_info_1:
        await task1
    assert exc_info_1.value.status_code == 422


@pytest.mark.asyncio
async def test_apply_guardrail_response_prompt_unchanged():
    router: Final = _judge_router(90.0)
    guardrail: Final = _make_guardrail(router_provider=lambda: router)
    request_data: Final[dict[str, object]] = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}

    await guardrail.apply_guardrail({"texts": ["hello there"]}, request_data, "response")

    judge_messages: Final = router.acompletion.call_args.kwargs["messages"]
    assert "assistant's response" in judge_messages[0]["content"]
    assert "Conversation:\nUSER: hi\n\nAssistant response to evaluate:\nhello there" in judge_messages[1]["content"]
    assert request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_mode"] == "post_call"


@pytest.mark.asyncio
async def test_apply_guardrail_empty_response_passthrough():
    guardrail = _make_guardrail()
    inputs = {"texts": []}
    result = await guardrail.apply_guardrail(inputs, {}, "response")
    assert result is inputs


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_passes_above_threshold(mock_completion):
    mock_completion.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(_make_verdict_response(90.0))))]
    )
    guardrail = _make_guardrail(overall_threshold=80.0)
    inputs = {"texts": ["good response"]}
    request_data: dict = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs
    assert request_data["metadata"]["eval_information"]["passed"] is True


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_blocks_below_threshold(mock_completion):
    mock_completion.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(_make_verdict_response(50.0))))]
    )
    guardrail = _make_guardrail(overall_threshold=80.0, on_failure="block")
    inputs = {"texts": ["bad response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs, request_data, "response")
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_log_mode_does_not_block(mock_completion):
    mock_completion.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(_make_verdict_response(50.0))))]
    )
    guardrail = _make_guardrail(overall_threshold=80.0, on_failure="log")
    inputs = {"texts": ["bad response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs
    assert request_data["metadata"]["eval_information"]["passed"] is False


# ---------------------------------------------------------------------------
# _parse_judge_verdict — tolerate fenced/prose-wrapped JSON
# ---------------------------------------------------------------------------


def test_parse_judge_verdict_plain_json():
    assert _parse_judge_verdict('{"overall_score": 90}')["overall_score"] == 90


def test_parse_judge_verdict_strips_json_fence_and_prose():
    raw = 'Here is my verdict:\n```json\n{"overall_score": 42}\n```\nHope that helps'
    assert _parse_judge_verdict(raw)["overall_score"] == 42


def test_parse_judge_verdict_strips_bare_fence():
    raw = '```\n{"overall_score": 7}\n```'
    assert _parse_judge_verdict(raw)["overall_score"] == 7


def test_parse_judge_verdict_extracts_json_from_surrounding_prose():
    raw = 'Sure, here it is: {"overall_score": 55} let me know'
    assert _parse_judge_verdict(raw)["overall_score"] == 55


def test_parse_judge_verdict_reraises_when_no_json():
    with pytest.raises(json.JSONDecodeError):
        _parse_judge_verdict("no json here")


def test_parse_judge_verdict_rejects_json_non_object():
    """Valid JSON that is not an object (e.g. a bare list) raises ValueError."""
    with pytest.raises(ValueError, match="judge response is not a JSON object"):
        _parse_judge_verdict("[1, 2, 3]")


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_enforces_fenced_verdict(mock_completion):
    """A failing verdict wrapped in a code fence blocks with a 422."""
    fenced = "```json\n" + json.dumps(_make_verdict_response(50.0)) + "\n```"
    mock_completion.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content=fenced))])
    guardrail = _make_guardrail(overall_threshold=80.0, on_failure="block", router_provider=lambda: None)
    inputs = {"texts": ["bad response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(inputs, request_data, "response")
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_non_object_verdict_fails_open_with_status(mock_completion):
    """A non-object verdict fails open and logs guardrail_failed_to_respond."""
    mock_completion.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content='[{"overall_score": 50}]'))])
    guardrail = _make_guardrail(overall_threshold=80.0, on_failure="block", router_provider=lambda: None)
    inputs = {"texts": ["response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs
    logged = request_data["metadata"]["standard_logging_guardrail_information"]
    assert logged[0]["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_parses_fenced_json_verdict(mock_completion):
    """Fencing-prone judge models wrap the verdict in a ```json fence; the guardrail
    must parse it and evaluate rather than failing open on json.loads."""
    fenced = "```json\n" + json.dumps(_make_verdict_response(90.0)) + "\n```"
    mock_completion.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content=fenced))])
    guardrail = _make_guardrail(overall_threshold=80.0)
    inputs = {"texts": ["good response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs
    assert request_data["metadata"]["eval_information"]["passed"] is True


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_judge_error_fails_open(mock_completion):
    mock_completion.side_effect = RuntimeError("judge down")
    guardrail = _make_guardrail()
    inputs = {"texts": ["response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs


# ---------------------------------------------------------------------------
# judge_model credential/provider resolution — route through the proxy Router
# ---------------------------------------------------------------------------


def _judge_response_mock() -> MagicMock:
    return MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps(_make_verdict_response(90.0))))])


def _real_router(model_list, **router_kwargs):
    """Build a real Router so the router-membership decision is exercised for
    real (wildcards, model_group_alias, exact names), stubbing only the outbound
    completion so no network call is made."""
    from litellm import Router

    router = Router(model_list=model_list, **router_kwargs)
    router.acompletion = AsyncMock(return_value=_judge_response_mock())
    return router


@pytest.mark.parametrize(
    "model_list, router_kwargs, judge_model",
    [
        (
            [
                {
                    "model_name": "my-judge-alias",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-6", "api_key": "sk-ant-test"},
                }
            ],
            {},
            "my-judge-alias",
        ),
        (
            [{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*", "api_key": "sk-ant-test"}}],
            {},
            "anthropic/claude-sonnet-4-6",
        ),
        (
            [
                {
                    "model_name": "backing-group",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-6", "api_key": "sk-ant-test"},
                }
            ],
            {"model_group_alias": {"my-judge-alias": "backing-group"}},
            "my-judge-alias",
        ),
        (
            [
                {
                    "model_name": "backing-group",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-6", "api_key": "sk-ant-test"},
                }
            ],
            {"model_group_alias": {"my-judge-alias": {"model": "backing-group", "hidden": True}}},
            "my-judge-alias",
        ),
    ],
    ids=["plain-deployment", "wildcard-route", "model-group-alias", "hidden-model-group-alias"],
)
@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion", new_callable=AsyncMock)
async def test_judge_routes_through_router_for_router_served_model(
    mock_sdk_completion, model_list, router_kwargs, judge_model
):
    """Any judge_model the Router can serve must resolve its credentials via the
    Router. Wildcard and alias shapes regress the naive `judge_model in
    get_model_names()` check, which reports patterns/aliases literally and so
    routes a servable model to the SDK, where deployment creds do not resolve."""
    router = _real_router(model_list, **router_kwargs)
    guardrail = _make_guardrail(judge_model=judge_model, router_provider=lambda: router)
    inputs = {"texts": ["good response"]}
    request_data: dict = {"messages": [{"role": "user", "content": "hi"}], "metadata": {}}

    result = await guardrail.apply_guardrail(inputs, request_data, "response")

    assert result is inputs
    router.acompletion.assert_awaited_once()
    call_kwargs = router.acompletion.await_args.kwargs
    assert call_kwargs["model"] == judge_model
    assert call_kwargs["num_retries"] == 0
    assert call_kwargs["fallbacks"] == []
    mock_sdk_completion.assert_not_called()


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion", new_callable=AsyncMock)
async def test_judge_call_falls_back_to_sdk_when_model_not_in_router(mock_sdk_completion):
    """A judge_model the Router cannot serve (e.g. a raw provider model resolved
    from the environment) must fall back to the SDK."""
    mock_sdk_completion.return_value = _judge_response_mock()
    router = _real_router(
        [{"model_name": "some-other-model", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test"}}]
    )
    guardrail = _make_guardrail(judge_model="gpt-4o-mini", router_provider=lambda: router)
    inputs = {"texts": ["good response"]}
    request_data: dict = {"messages": [], "metadata": {}}

    result = await guardrail.apply_guardrail(inputs, request_data, "response")

    assert result is inputs
    router.acompletion.assert_not_called()
    mock_sdk_completion.assert_awaited_once()
    assert mock_sdk_completion.await_args.kwargs["model"] == "gpt-4o-mini"


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion", new_callable=AsyncMock)
async def test_judge_call_uses_sdk_when_no_router(mock_sdk_completion):
    mock_sdk_completion.return_value = _judge_response_mock()
    guardrail = _make_guardrail(judge_model="gpt-4o-mini", router_provider=lambda: None)
    inputs = {"texts": ["good response"]}
    request_data: dict = {"messages": [], "metadata": {}}

    result = await guardrail.apply_guardrail(inputs, request_data, "response")

    assert result is inputs
    mock_sdk_completion.assert_awaited_once()


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion", new_callable=AsyncMock)
async def test_judge_resolves_router_lazily_per_call(mock_sdk_completion):
    """The Router is resolved at call time, not captured at construction. A
    guardrail built before the proxy Router exists (provider returns None) starts
    routing through the Router as soon as it is available, with no re-init. This
    regresses the config-less DB-backed startup order where the guardrail was
    created while the global Router was still None and then never recovered."""
    mock_sdk_completion.return_value = _judge_response_mock()
    holder: dict = {"router": None}
    guardrail = _make_guardrail(judge_model="my-judge-alias", router_provider=lambda: holder["router"])

    await guardrail.apply_guardrail({"texts": ["r"]}, {"messages": [], "metadata": {}}, "response")
    mock_sdk_completion.assert_awaited_once()

    holder["router"] = _real_router(
        [
            {
                "model_name": "my-judge-alias",
                "litellm_params": {"model": "anthropic/claude-sonnet-4-6", "api_key": "sk-ant-test"},
            }
        ]
    )
    await guardrail.apply_guardrail({"texts": ["r"]}, {"messages": [], "metadata": {}}, "response")
    holder["router"].acompletion.assert_awaited_once()
    mock_sdk_completion.assert_awaited_once()


def test_default_router_provider_returns_none_when_proxy_not_importable():
    """If the proxy dependency set is not importable, the provider must return None
    so the judge falls back to the SDK rather than the ImportError being swallowed
    by the fail-open handler and the guardrail silently no-opping."""
    import sys

    from litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge import _default_router_provider

    with patch.dict(sys.modules, {"litellm.proxy.proxy_server": None}):
        assert _default_router_provider() is None


def test_default_router_provider_reads_global_router():
    """The default provider must read the live proxy global so the router is
    resolved lazily rather than captured."""
    from litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge import _default_router_provider

    sentinel = object()
    with patch("litellm.proxy.proxy_server.llm_router", sentinel):
        assert _default_router_provider() is sentinel


@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.logging_callback_manager")
def test_initialize_guardrail_uses_default_router_provider(mock_mgr):
    from litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge import _default_router_provider

    lp = _make_litellm_params()
    g = _make_guardrail_dict(judge_model="my-judge-alias")
    instance = initialize_guardrail(lp, g)
    assert instance._router_provider is _default_router_provider


@pytest.mark.asyncio
@patch("litellm.proxy.guardrails.guardrail_hooks.llm_as_a_judge.litellm.acompletion")
async def test_apply_guardrail_clamps_score(mock_completion):
    response_payload = {"verdicts": [], "overall_score": 150}
    mock_completion.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content=json.dumps(response_payload)))]
    )
    guardrail = _make_guardrail(overall_threshold=80.0)
    inputs = {"texts": ["response"]}
    request_data: dict = {"messages": [], "metadata": {}}
    result = await guardrail.apply_guardrail(inputs, request_data, "response")
    assert result is inputs
    assert request_data["metadata"]["eval_information"]["overall_score"] == 100.0
