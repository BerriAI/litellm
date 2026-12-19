"""SpendLogs accounting delivery backlog gate: sends steady 5 rps traffic against a gateway whose
`LiteLLM_SpendLogDelivery` table is pre-seeded with 200,000 fresh pending rows, 50 due retry rows, and
50,000 applied rows. Any regression that makes the delivery worker scan the table on retry claim, fresh
claim, storage reporting, or applied cleanup shows up in `postgres_slowest_statement_seconds`,
`postgres_active_sessions`, or growing `accounting_pending_delta`."""

from __future__ import annotations

from typing import Final

from setup.performance_test_case import (
    Guardrail,
    Limit,
    MockLatency,
    PerformanceTestCase,
    RequestShape,
    SpendLogDeliverySeed,
    Team,
    Traffic,
    User,
    VirtualKey,
)

TINY: Final = RequestShape("tiny", input_tokens=(2_500, 4_000))

CASE: Final = PerformanceTestCase(
    name="spend_logs_ledger_backlog_5rps",
    teams=(
        Team("team-a", models=("gpt-6-luna", "claude-sonnet-5"), max_budget=5000.0, rpm_limit=6000),
        Team("team-b", models=("claude-sonnet-5-bedrock", "claude-sonnet-5"), max_budget=5000.0),
    ),
    users=(
        User("alice", team="team-a"),
        User("bob", team="team-a"),
        User("dave", team="team-b"),
        User("erin", team="team-b"),
        User("grace"),
        User("judy", max_budget=1000.0),
    ),
    virtual_keys=(
        VirtualKey("key-a1", team="team-a", models=("gpt-6-luna",), rpm_limit=1200),
        VirtualKey("key-a2", team="team-a", user="alice"),
        VirtualKey("key-b1", team="team-b"),
        VirtualKey("key-b2", team="team-b", user="dave"),
        VirtualKey("key-plain"),
    ),
    model_groups=("gpt-6-luna", "claude-sonnet-5", "claude-sonnet-5-bedrock"),
    mock_latency=MockLatency(seconds=1.0, jitter_seconds=0.25),
    guardrails=(Guardrail("perf-pre", mode="pre_call"), Guardrail("perf-post", mode="post_call")),
    spend_log_delivery_seed=SpendLogDeliverySeed(
        pending_fresh=200_000,
        pending_retry=50,
        applied=50_000,
    ),
    traffic=Traffic(
        seed=23,
        rps=5.0,
        total_requests=600,
        endpoints={"chat_completions": 0.6, "responses": 0.2, "messages": 0.2},
        shapes={TINY: 1.0},
        stream_share=0.5,
        intervene_share=0.0,
        block_share=0.0,
        concurrency=20,
    ),
    limits=(
        Limit("unexpected_status_count", max=3),
        Limit("accounting_pending_delta", max=500),
        Limit("accounting_parked_delta", max=0),
        Limit("postgres_slowest_statement_seconds", max=0.25),
        Limit("postgres_active_sessions", max=0.5),
        Limit("gateway_added_seconds", percentile=99, max=1.0),
    ),
)
