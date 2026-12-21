"""
Incremental signal detection for the adaptive router.

Each session maintains a SessionState. On every turn, we call apply_turn(state, turn)
which mutates the state in place and returns a SignalDelta listing which signals
fired on THIS turn. The router then queues the delta to be flushed to DB.

Design constraint: O(1) work per turn. No re-scanning the full session history.
We keep small bounded windows: last_user_content, last_assistant_content, and a
bounded list of recent tool call signatures.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

from litellm.litellm_core_utils.core_helpers import as_str_mapping, require_attributes
from litellm.router_strategy.adaptive_router.config import (
    LOOP_REPEAT_THRESHOLD,
    MIN_TURNS_FOR_CLEAN_CREDIT,
    MISALIGNMENT_JACCARD_THRESHOLD,
    STAGNATION_JACCARD_NEAR_DUP,
    TOOL_CALL_HISTORY_MAX,
)

# ---- Public types ---------------------------------------------------------


@dataclass
class SignalDelta:
    """Which signals fired on a single turn. Counts are 0 or 1 (one delta per turn)."""

    misalignment: int = 0
    stagnation: int = 0
    disengagement: int = 0
    satisfaction: int = 0
    failure: int = 0
    loop: int = 0
    exhaustion: int = 0

    def any_fired(self) -> bool:
        return any(
            [
                self.misalignment,
                self.stagnation,
                self.disengagement,
                self.satisfaction,
                self.failure,
                self.loop,
                self.exhaustion,
            ]
        )


@dataclass
class SessionState:
    """In-memory rolling state for one session.

    Mirrors the LiteLLM_AdaptiveRouterSession DB row (Wave 0 schema). The flusher
    later persists this. We keep this as a plain dataclass — no DB coupling.
    """

    session_id: str
    router_name: str
    model_name: str
    classified_type: str

    misalignment_count: int = 0
    stagnation_count: int = 0
    disengagement_count: int = 0
    satisfaction_count: int = 0
    failure_count: int = 0
    loop_count: int = 0
    exhaustion_count: int = 0

    last_user_content: str | None = None
    last_assistant_content: str | None = None
    tool_call_history: list[str] = field(default_factory=list)
    pending_tool_calls: dict[str, str] = field(default_factory=dict)

    turn_count: int = 0
    last_processed_turn: int = -1
    clean_credit_awarded: bool = False
    terminal_status: int | None = None


@dataclass
class Turn:
    """One turn of input. Caller assembles this from the request/response."""

    user_content: str | None = None
    assistant_content: str | None = None
    tool_calls: Sequence[Mapping[str, object]] = field(default_factory=list[Mapping[str, object]])
    tool_results: Sequence[Mapping[str, object]] = field(default_factory=list[Mapping[str, object]])
    response_status: int | None = None


# ---- Detection helpers ----------------------------------------------------

_TOKEN_RE: Final = re.compile(r"[A-Za-z0-9]+")


def _tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    return {match.group(0).lower() for match in _TOKEN_RE.finditer(text)}


def _jaccard(a: set[str], b: set[str]) -> float:
    union: Final = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


_DISENGAGEMENT_PATTERNS: Final = [
    re.compile(r"\b(forget it|never mind|give up|talk to (?:a )?human|cancel)\b", re.IGNORECASE),
    re.compile(r"\b(this (?:isn'?t|is not) working|stop|abort)\b", re.IGNORECASE),
    re.compile(r"\bi'?ll do it (?:myself|manually)\b", re.IGNORECASE),
]

_SATISFACTION_PATTERNS: Final = [
    re.compile(
        r"\b(that worked|that did it|works now|fixed it|solved it|nice)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(thanks|thank you|thx|appreciated|appreciate it)\b", re.IGNORECASE),
    re.compile(r"\b(perfect|great|excellent|exactly)\b", re.IGNORECASE),
]


def _detect_misalignment(prev_user: str | None, curr_user: str | None) -> bool:
    """Fires when consecutive user messages share *some* topic (jaccard > 0)
    but are sufficiently different (jaccard < threshold) — i.e. user is
    rephrasing, not changing topic, not repeating."""
    if not prev_user or not curr_user:
        return False
    j: Final = _jaccard(_tokens(prev_user), _tokens(curr_user))
    return 0.0 < j < MISALIGNMENT_JACCARD_THRESHOLD


def _detect_stagnation(prev_asst: str | None, curr_asst: str | None) -> bool:
    """Fires when consecutive assistant messages are near-duplicates."""
    if not prev_asst or not curr_asst:
        return False
    j: Final = _jaccard(_tokens(prev_asst), _tokens(curr_asst))
    return j >= STAGNATION_JACCARD_NEAR_DUP


def _detect_disengagement(curr_user: str | None) -> bool:
    if not curr_user:
        return False
    return any(p.search(curr_user) for p in _DISENGAGEMENT_PATTERNS)


def _detect_satisfaction(curr_user: str | None) -> bool:
    if not curr_user:
        return False
    return any(p.search(curr_user) for p in _SATISFACTION_PATTERNS)


def _detect_failure(tool_results: Sequence[Mapping[str, object]]) -> bool:
    """Any tool result explicitly flagged as an error.

    We do NOT treat empty content as failure — many tools legitimately return
    empty output (zero-result searches, silent bash commands, void writes) and
    penalizing the model for those would corrupt the bandit posterior.
    """
    for r in tool_results:
        if r.get("is_error"):
            return True
    return False


class _SupportsGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def _function_field(call: Mapping[str, object], key: str) -> object:
    return require_attributes(call.get("function", {}), _SupportsGet, "get").get(key, "")


def _parse_json_arguments(raw: str) -> object:
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return raw


def _signature(call: Mapping[str, object]) -> str:
    """Stable signature for loop detection: name + canonicalized JSON args."""
    name: Final = call.get("name") or _function_field(call, "name")
    raw_args: Final = call.get("arguments")
    call_args: Final = _function_field(call, "arguments") if raw_args is None else raw_args
    parsed_args: Final = _parse_json_arguments(call_args) if isinstance(call_args, str) else call_args
    if isinstance(parsed_args, (Mapping, list)):
        try:
            canonical: Final = json.dumps(parsed_args, sort_keys=True, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            canonical = _fallback_canonical(parsed_args)
        return f"{name}({canonical})"
    return f"{name}({parsed_args})"


def _fallback_canonical(args: Mapping[str, object] | list[object]) -> str:
    """Render arguments that json.dumps cannot sort, e.g. mappings with mixed key types."""
    args_mapping: Final = as_str_mapping(args)
    if args_mapping is not None:
        joined: Final = ",".join(sorted(f"{k}={args_mapping[k]}" for k in args_mapping))
        return f"{{{joined}}}"
    return str(args)


def _detect_loop(history: list[str], new_calls: Sequence[Mapping[str, object]]) -> bool:
    """Fires if any new call's signature reaches LOOP_REPEAT_THRESHOLD occurrences
    across recent history and earlier calls in the same turn."""
    if not new_calls:
        return False
    window: Final = list(history[-TOOL_CALL_HISTORY_MAX:])
    for call in new_calls:
        sig = _signature(call)
        if window.count(sig) >= LOOP_REPEAT_THRESHOLD - 1:
            return True
        window.append(sig)
        if len(window) > TOOL_CALL_HISTORY_MAX:
            del window[0]
    return False


_EXHAUSTION_STATUSES: Final = {408, 413, 429, 503, 504, 529}

_EXHAUSTION_KEYWORDS: Final = (
    "context length",
    "context window",
    "token limit",
    "rate limit",
    "too many requests",
    "timeout",
)


def _detect_exhaustion(status: int | None, tool_results: Sequence[Mapping[str, object]]) -> bool:
    if status is not None and status in _EXHAUSTION_STATUSES:
        return True
    for r in tool_results:
        content = str(r.get("content", "")).lower()
        if any(kw in content for kw in _EXHAUSTION_KEYWORDS):
            return True
    return False


def detect_user_feedback(
    previous_user_content: str | None,
    current_user_content: str | None,
    tool_results: Sequence[Mapping[str, object]],
    allow_satisfaction: bool,
) -> SignalDelta:
    return SignalDelta(
        misalignment=int(_detect_misalignment(previous_user_content, current_user_content)),
        disengagement=int(_detect_disengagement(current_user_content)),
        satisfaction=int(allow_satisfaction and _detect_satisfaction(current_user_content)),
        failure=int(_detect_failure(tool_results)),
    )


def detect_response_signals(
    previous_assistant_content: str | None,
    current_assistant_content: str | None,
    tool_call_history: list[str],
    tool_calls: Sequence[Mapping[str, object]],
    tool_results: Sequence[Mapping[str, object]],
    response_status: int | None,
) -> SignalDelta:
    return SignalDelta(
        stagnation=int(
            _detect_stagnation(
                previous_assistant_content,
                current_assistant_content,
            )
        ),
        loop=int(_detect_loop(tool_call_history, tool_calls)),
        exhaustion=int(_detect_exhaustion(response_status, tool_results)),
    )


def merge_signal_deltas(*deltas: SignalDelta) -> SignalDelta:
    return SignalDelta(
        misalignment=sum(delta.misalignment for delta in deltas),
        stagnation=sum(delta.stagnation for delta in deltas),
        disengagement=sum(delta.disengagement for delta in deltas),
        satisfaction=sum(delta.satisfaction for delta in deltas),
        failure=sum(delta.failure for delta in deltas),
        loop=sum(delta.loop for delta in deltas),
        exhaustion=sum(delta.exhaustion for delta in deltas),
    )


def apply_signal_delta(state: SessionState, delta: SignalDelta) -> None:
    state.misalignment_count += delta.misalignment
    state.stagnation_count += delta.stagnation
    state.disengagement_count += delta.disengagement
    state.satisfaction_count += delta.satisfaction
    state.failure_count += delta.failure
    state.loop_count += delta.loop
    state.exhaustion_count += delta.exhaustion


def advance_session_state(state: SessionState, turn: Turn) -> None:
    if turn.user_content:
        state.last_user_content = turn.user_content
    if turn.assistant_content:
        state.last_assistant_content = turn.assistant_content

    for call in turn.tool_calls:
        state.tool_call_history.append(_signature(call))
    if len(state.tool_call_history) > TOOL_CALL_HISTORY_MAX:
        state.tool_call_history = state.tool_call_history[-TOOL_CALL_HISTORY_MAX:]

    if turn.response_status is not None:
        state.terminal_status = turn.response_status

    state.turn_count += 1
    state.last_processed_turn = state.turn_count


# ---- Public entrypoint ----------------------------------------------------


def apply_turn(state: SessionState, turn: Turn) -> SignalDelta:
    """
    Detect signals on this turn, mutate state, return the delta.

    O(1) per turn (no full-history rescan). Only inspects last_*, recent tool history
    (which is bounded at TOOL_CALL_HISTORY_MAX), and the new turn payload.
    """
    feedback_delta: Final = detect_user_feedback(
        state.last_user_content,
        turn.user_content,
        turn.tool_results,
        allow_satisfaction=(not state.clean_credit_awarded and state.turn_count + 1 >= MIN_TURNS_FOR_CLEAN_CREDIT),
    )
    response_delta: Final = detect_response_signals(
        state.last_assistant_content,
        turn.assistant_content,
        state.tool_call_history,
        turn.tool_calls,
        turn.tool_results,
        turn.response_status,
    )
    delta: Final = merge_signal_deltas(
        feedback_delta,
        response_delta,
    )
    apply_signal_delta(state, delta)
    if delta.satisfaction:
        state.clean_credit_awarded = True
    advance_session_state(state, turn)

    return delta
