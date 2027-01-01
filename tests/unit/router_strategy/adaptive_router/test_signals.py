import json
from pathlib import Path
from typing import List, Tuple

import pytest

from litellm.router_strategy.adaptive_router.config import LOOP_REPEAT_THRESHOLD, TOOL_CALL_HISTORY_MAX
from litellm.router_strategy.adaptive_router.signals import (
    SessionState,
    SignalDelta,
    Turn,
    apply_turn,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _load(name: str) -> list:
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text())


def _replay(turns: list) -> Tuple[SessionState, List[SignalDelta]]:
    state = SessionState(
        session_id="s",
        router_name="r",
        model_name="m",
        classified_type="general",
    )
    deltas: List[SignalDelta] = []
    for t in turns:
        deltas.append(
            apply_turn(
                state,
                Turn(
                    user_content=t.get("user_content"),
                    assistant_content=t.get("assistant_content"),
                    tool_calls=t.get("tool_calls", []),
                    tool_results=t.get("tool_results", []),
                    response_status=t.get("response_status"),
                ),
            )
        )
    return state, deltas


def test_clean_satisfaction_fires_satisfaction_only():
    state, _ = _replay(_load("clean_satisfaction"))
    assert state.satisfaction_count >= 1
    assert state.failure_count == 0
    assert state.disengagement_count == 0


def test_misalignment_fires_on_rephrase():
    state, _ = _replay(_load("misalignment_rephrase"))
    assert state.misalignment_count >= 1


def test_stagnation_fires_on_repeated_assistant():
    state, _ = _replay(_load("stagnation_repeat"))
    assert state.stagnation_count >= 1


def test_disengagement_fires_on_giveup():
    state, _ = _replay(_load("disengagement_giveup"))
    assert state.disengagement_count >= 1


def test_failure_fires_on_tool_error():
    state, _ = _replay(_load("failure_tool_error"))
    assert state.failure_count == 1


def test_loop_fires_on_repeated_tool():
    state, _ = _replay(_load("loop_same_tool"))
    assert state.loop_count >= 1


@pytest.mark.parametrize("fixture", ["exhaustion_429", "exhaustion_context_overflow"])
def test_exhaustion_fires_on_infra_signal(fixture):
    state, _ = _replay(_load(fixture))
    assert state.exhaustion_count >= 1


@pytest.mark.parametrize("status", [503, 529])
def test_exhaustion_fires_on_an_overloaded_answer(status):
    state, _ = _replay([{"user_content": "fix the build", "response_status": status}])
    assert state.exhaustion_count == 1


def test_no_signals_on_clean_session():
    state, _ = _replay(_load("clean_no_signals"))
    assert state.misalignment_count == 0
    assert state.stagnation_count == 0
    assert state.disengagement_count == 0
    assert state.failure_count == 0
    assert state.loop_count == 0
    assert state.exhaustion_count == 0


def test_mixed_failure_then_satisfaction():
    state, _ = _replay(_load("mixed_failure_then_satisfaction"))
    assert state.failure_count >= 1
    assert state.satisfaction_count >= 1


def test_satisfaction_gated_by_min_turns_for_clean_credit():
    """'thanks' on turn 1 is noise, not a validated quality signal."""
    state = SessionState(
        session_id="s", router_name="r", model_name="m", classified_type="general"
    )
    apply_turn(state, Turn(user_content="thanks!"))
    assert state.satisfaction_count == 0
    assert state.clean_credit_awarded is False
    assert state.last_processed_turn == 1


def test_satisfaction_credit_awarded_once_per_session():
    """Even multiple satisfaction turns only award +1 alpha across the session."""
    state = SessionState(
        session_id="s", router_name="r", model_name="m", classified_type="general"
    )
    apply_turn(state, Turn(user_content="hi", assistant_content="hello"))
    apply_turn(state, Turn(user_content="help me", assistant_content="sure"))
    apply_turn(state, Turn(user_content="perfect, thanks"))
    assert state.satisfaction_count == 1
    assert state.clean_credit_awarded is True
    apply_turn(state, Turn(user_content="great, thank you"))
    assert state.satisfaction_count == 1


def test_empty_tool_content_does_not_fire_failure():
    """Zero-result searches / silent commands return empty but valid output."""
    state = SessionState(
        session_id="s", router_name="r", model_name="m", classified_type="general"
    )
    apply_turn(
        state,
        Turn(
            tool_calls=[{"name": "grep", "arguments": {"q": "x"}}],
            tool_results=[{"tool_call_id": "c1", "content": ""}],
        ),
    )
    apply_turn(
        state,
        Turn(
            tool_calls=[{"name": "list", "arguments": {}}],
            tool_results=[{"tool_call_id": "c2", "content": []}],
        ),
    )
    apply_turn(
        state,
        Turn(
            tool_calls=[{"name": "noop", "arguments": {}}],
            tool_results=[{"tool_call_id": "c3", "content": None}],
        ),
    )
    assert state.failure_count == 0


def test_is_error_still_fires_failure():
    state = SessionState(
        session_id="s", router_name="r", model_name="m", classified_type="general"
    )
    apply_turn(
        state,
        Turn(
            tool_calls=[{"name": "read", "arguments": {"p": "x"}}],
            tool_results=[{"tool_call_id": "c1", "content": "boom", "is_error": True}],
        ),
    )
    assert state.failure_count == 1


def test_apply_turn_is_o1_does_not_grow_history_unbounded():
    state = SessionState(
        session_id="s",
        router_name="r",
        model_name="m",
        classified_type="general",
    )
    for i in range(100):
        apply_turn(
            state,
            Turn(tool_calls=[{"name": f"tool_{i}", "arguments": {}}]),
        )
    assert len(state.tool_call_history) <= TOOL_CALL_HISTORY_MAX


def _function_tool_call(name: str, arguments: str) -> dict[str, object]:
    return {"id": "call", "type": "function", "function": {"name": name, "arguments": arguments}}


@pytest.mark.parametrize(
    ("names", "arguments", "expected_loops"),
    [
        (("read_file",) * LOOP_REPEAT_THRESHOLD, ('{"path": "/x"}',) * LOOP_REPEAT_THRESHOLD, 1),
        (
            tuple(f"tool_{i}" for i in range(LOOP_REPEAT_THRESHOLD)),
            ('{"path": "/x"}',) * LOOP_REPEAT_THRESHOLD,
            0,
        ),
        (
            ("read_file",) * LOOP_REPEAT_THRESHOLD,
            tuple(f'{{"path": "/{i}"}}' for i in range(LOOP_REPEAT_THRESHOLD)),
            0,
        ),
    ],
    ids=["same_call", "different_names", "different_arguments"],
)
def test_loop_detection_reads_name_and_arguments_of_function_tool_calls(
    names: Tuple[str, ...], arguments: Tuple[str, ...], expected_loops: int
):
    state, _ = _replay(
        [{"tool_calls": [_function_tool_call(name, args)]} for name, args in zip(names, arguments, strict=True)]
    )
    assert state.loop_count == expected_loops


def test_loop_detection_canonicalizes_json_string_arguments_across_key_order_and_whitespace():
    calls = [
        _function_tool_call("read_file", '{"path": "/x", "line": 10}'),
        _function_tool_call("read_file", '{"line": 10, "path": "/x"}'),
        _function_tool_call("read_file", '{"path":"/x","line":10}'),
    ]
    state, _ = _replay([{"tool_calls": [c]} for c in calls])
    assert state.loop_count == 1


def test_loop_detection_matches_openai_json_string_and_dict_arguments():
    calls = [
        _function_tool_call("read_file", '{"filter": {"b": 2, "a": 1}, "path": "/x"}'),
        {"name": "read_file", "arguments": {"path": "/x", "filter": {"a": 1, "b": 2}}},
        _function_tool_call("read_file", '{"path":"/x","filter":{"a":1,"b":2}}'),
    ]
    state, _ = _replay([{"tool_calls": [c]} for c in calls])
    assert state.loop_count == 1


def test_loop_detection_survives_malformed_json_string_arguments():
    bad = _function_tool_call("read_file", '{"path": "/x"')
    state, _ = _replay([{"tool_calls": [bad]} for _ in range(LOOP_REPEAT_THRESHOLD)])
    assert state.loop_count == 1


def test_loop_detection_catches_repeated_parallel_tool_calls_in_same_turn():
    same_call = _function_tool_call("search", '{"q": "litellm"}')
    state, deltas = _replay([{"tool_calls": [same_call] * LOOP_REPEAT_THRESHOLD}])
    assert deltas[0].loop == 1
    assert state.loop_count == 1


def test_loop_detection_combines_prior_history_and_multiple_calls_in_current_turn():
    same_call = _function_tool_call("search", '{"q": "litellm"}')
    state, deltas = _replay([
        {"tool_calls": [same_call]},
        {"tool_calls": [same_call, same_call]},
    ])
    assert deltas[0].loop == 0
    assert deltas[1].loop == 1
    assert state.loop_count == 1


def test_loop_detection_does_not_false_positive_below_threshold_in_same_turn():
    same_call = _function_tool_call("search", '{"q": "litellm"}')
    state, deltas = _replay([{"tool_calls": [same_call] * (LOOP_REPEAT_THRESHOLD - 1)}])
    assert deltas[0].loop == 0
    assert state.loop_count == 0


def test_loop_detection_canonicalizes_list_arguments_and_nested_key_order():
    calls = [
        _function_tool_call("batch", '[{"b": 2, "a": 1}, 3]'),
        {"name": "batch", "arguments": [{"a": 1, "b": 2}, 3]},
        _function_tool_call("batch", '[{"a":1,"b":2},3]'),
    ]
    state, _ = _replay([{"tool_calls": [c]} for c in calls])
    assert state.loop_count == 1


def test_loop_detection_keeps_scalar_json_string_arguments_stable():
    calls = [
        _function_tool_call("lookup", "42"),
        {"name": "lookup", "arguments": 42},
        _function_tool_call("lookup", "42"),
    ]
    state, _ = _replay([{"tool_calls": [c]} for c in calls])
    assert state.loop_count == 1


def test_loop_detection_handles_mapping_arguments_with_mixed_key_types():
    calls = [
        {"name": "lookup", "arguments": {1: "x", "b": 2}},
        {"name": "lookup", "arguments": {"b": 2, 1: "x"}},
        {"name": "lookup", "arguments": {1: "x", "b": 2}},
    ]
    state, _ = _replay([{"tool_calls": [c]} for c in calls])
    assert state.loop_count == 1


def test_loop_detection_respects_sliding_window_across_same_turn_calls():
    same_call = _function_tool_call("search", '{"q": "litellm"}')
    # Distinct filler calls push the first occurrence out of the bounded window before the third one arrives.
    fillers = [_function_tool_call("other", f'{{"i": {i}}}') for i in range(TOOL_CALL_HISTORY_MAX)]
    turn = [same_call] + fillers + [same_call, same_call]
    state, deltas = _replay([{"tool_calls": turn}])
    assert deltas[0].loop == 0
    assert state.loop_count == 0
