from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.agentic_followup_kwargs import build_agentic_followup_kwargs


def _build(
    *,
    request_kwargs: dict[str, object],
    patch_kwargs: dict[str, object],
    request_params: set[str],
    fingerprints: list[str] | None = None,
) -> Mapping[str, object]:
    return build_agentic_followup_kwargs(
        request_kwargs=request_kwargs,
        patch_kwargs=patch_kwargs,
        request_params=request_params,
        depth=0,
        max_loops=3,
        fingerprints=fingerprints if fingerprints is not None else [],
        fingerprint="fp",
    )


def test_followup_kwargs_never_repeat_a_request_param():
    """Neither source may re-add a key the caller already sends as a request param, or the follow-up call raises a duplicate keyword"""
    followup: Final = _build(
        request_kwargs={"prompt_cache_key": "thread-1", "api_base": "https://a"},
        patch_kwargs={"prompt_cache_key": "thread-1", "metadata": {"user": "u1"}},
        request_params={"prompt_cache_key", "model", "input"},
    )

    assert followup.keys().isdisjoint({"prompt_cache_key", "model", "input"})
    assert followup["api_base"] == "https://a"
    assert followup["metadata"] == {"user": "u1"}


def test_followup_kwargs_let_the_plan_override_the_request():
    followup: Final = _build(
        request_kwargs={"api_base": "https://request", "timeout": 5},
        patch_kwargs={"api_base": "https://plan"},
        request_params=set(),
    )

    assert followup["api_base"] == "https://plan"
    assert followup["timeout"] == 5


def test_followup_kwargs_carry_the_loop_bookkeeping_without_touching_the_inputs():
    fingerprints: Final = ["earlier"]
    request_kwargs: Final = {"_agentic_loop_depth": 0, "max_agentic_loops": 9}
    patch_kwargs: Final = {"_agentic_loop_fingerprints": ["stale"]}

    followup: Final = _build(
        request_kwargs=request_kwargs,
        patch_kwargs=patch_kwargs,
        request_params=set(),
        fingerprints=fingerprints,
    )

    assert followup["_agentic_loop_depth"] == 1
    assert followup["max_agentic_loops"] == 3
    assert followup["_agentic_loop_fingerprints"] == ["earlier", "fp"]
    assert fingerprints == ["earlier"]
    assert request_kwargs == {"_agentic_loop_depth": 0, "max_agentic_loops": 9}
    assert patch_kwargs == {"_agentic_loop_fingerprints": ["stale"]}


def test_followup_kwargs_log_under_their_own_record_id_beside_the_request():
    """The follow-up logs as its own record, so it keeps the request's trace and identity but none of the log
    record ids the request was sent with, in either metadata bucket or in a Langfuse request header."""
    record_ids: Final = {"generation_id": "gen-1", "run_id": "run-1", "dotted_order": "20261224T000000000000Zrun-1"}
    kept: Final = {"trace_id": "trace-1", "parent_run_id": "parent-1", "user_api_key_team_id": "team-a"}
    request_kwargs: Final = {
        "metadata": {**kept, **record_ids},
        "proxy_server_request": {
            "url": "http://proxy/v1/messages",
            "headers": {"langfuse_generation_id": "gen-header", "langfuse_trace_id": "trace-header", "x-team": "a"},
        },
    }

    followup: Final = _build(
        request_kwargs=request_kwargs,
        patch_kwargs={"litellm_metadata": {**kept, **record_ids, "_agentic_loop_marker": True}},
        request_params=set(),
    )

    assert followup["metadata"] == kept
    assert followup["litellm_metadata"] == {**kept, "_agentic_loop_marker": True}
    assert followup["proxy_server_request"] == {
        "url": "http://proxy/v1/messages",
        "headers": {"langfuse_trace_id": "trace-header", "x-team": "a"},
    }
    assert request_kwargs["metadata"]["generation_id"] == "gen-1"
