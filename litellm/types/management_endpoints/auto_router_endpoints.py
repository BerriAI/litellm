"""
Types for auto-router management endpoints
"""

import importlib
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Final, Literal, TypeAlias

from pydantic import ConfigDict, Field, TypeAdapter, computed_field, field_validator, model_validator

from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.utils import StandardLoggingRoutingDecision

DEFAULT_ROUTING_TEST_ROUTER_NAME: Final[str] = "auto_router_routing_test"

_REQUEST_MODELS_MODULE: Final = "litellm.router_strategy.complexity_router.request_models"
_REQUEST_MODELS_EXPORTS: Final = frozenset({"RequestComplexityRouterConfig", "AutoRouterRoutingTestRequest"})
_LAZY_EXPORT: Final = TypeAdapter(object)


class ComplexityRouterConfigValidationRequest(LiteLLMBaseModel):
    """A complexity-router config to validate without saving, so a form can surface the
    backend's own verdict inline instead of a raw 400 at write time."""

    complexity_router_config: Mapping[str, object]
    team_id: str | None = Field(
        default=None,
        description="Team the router is being created for. Required for a team admin, who may only validate their own team's routers",
    )


class ComplexityRouterConfigValidationResponse(LiteLLMBaseModel):
    valid: bool
    error: str | None = None


class AutoRouterAvailabilityRequest(LiteLLMBaseModel):
    team_id: str | None = None
    saved_model_id: str | None = None
    complexity_router_config: Mapping[str, object] | None = None


class EmissaryRouterModelsRequest(LiteLLMBaseModel):
    """Where to list Emissary router models from: a saved Emissary auto router, or a key and base to try."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key: str | None = Field(
        default=None, description="Emissary API key. Falls back to EMISSARY_API_KEY only when api_base is not set"
    )
    api_base: str | None = Field(default=None, description="Emissary API base. Falls back to EMISSARY_API_BASE")
    model_id: str | None = Field(
        default=None,
        description="A saved Emissary auto router whose stored key and base to use. Cannot be combined with "
        "api_key or api_base",
    )


class EmissaryRouterModelsResponse(LiteLLMBaseModel):
    """Emissary's router models, with a suggested LiteLLM model group for each Emissary model label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default: str | None = Field(description="The router model Emissary recommends")
    router_models: tuple[Mapping[str, object], ...] = Field(
        description="Emissary's router models, as Emissary sent them"
    )
    suggested_mapping: Mapping[str, Mapping[str, str]] = Field(
        description="Router model id to {Emissary label: LiteLLM model group}, for labels that exactly one "
        "model group serves",
    )


class AutoRouterAllowance(LiteLLMBaseModel):
    key: str
    limit: int | None
    remaining: int | None
    used_by_this_router: bool = False
    available: bool = True


class AutoRouterAvailabilityResponse(LiteLLMBaseModel):
    allowances: tuple[AutoRouterAllowance, ...]
    error: str | None = None


class AutoRouterRoutingTestResponse(LiteLLMBaseModel):
    """Where one prompt would have been routed, and why."""

    routed_model: str = Field(description="The model group the router picked")
    routed_model_configured: bool = Field(
        description="Whether routed_model is a model group available to the caller, scoped to team_id when given. Never confirms models the caller could not use",
    )
    routing_decision: StandardLoggingRoutingDecision = Field(
        description="The decision record this request would have written to its log row",
    )


class AutoRouterCacheBucket(LiteLLMBaseModel):
    """One prompt-caching bucket of turns, with how often those turns hit the cache."""

    turns: int = Field(description="Turns classified into this bucket")
    hits: int = Field(description="Turns in this bucket whose response reported cache-read tokens")
    hit_rate_pct: float = Field(description="hits over this bucket's turns, as a percentage")


class AutoRouterCacheStats(LiteLLMBaseModel):
    """Prompt-caching behaviour of auto-routed turns, bucketed by what the router did.

    Every in-order turn falls in exactly one bucket: the session stayed on the same model,
    visited a model for the first time (cold by design), or returned to a model it had
    already used. Out-of-order turns (cross-pod flush races) are counted but not bucketed.
    """

    coverage_pct: float = Field(description="Share of turns that carried cache telemetry")
    hit_rate_pct: float = Field(description="All cache hits over telemetry-bearing turns")
    same_model: AutoRouterCacheBucket
    first_visit: AutoRouterCacheBucket
    return_to_tier: AutoRouterCacheBucket
    unordered_turns: int = Field(description="Turns that arrived out of order and were not bucketed")
    return_misses_expired: int = Field(
        description="Return-to-tier misses where the model's recorded cache TTL had lapsed"
    )
    return_misses_within_ttl: int = Field(
        description="Return-to-tier misses inside the recorded TTL: the prefix changed or the provider "
        "evicted the entry early; billing telemetry cannot distinguish the two"
    )
    return_misses_unknown: int = Field(description="Return-to-tier misses with no recorded TTL to attribute against")
    ttl_5m_turns: int = Field(description="Turns whose cache write used the five-minute TTL")
    ttl_1h_turns: int = Field(description="Turns whose cache write used the one-hour TTL")


class AutoRouterBenchmarkTotals(LiteLLMBaseModel):
    """Auto-routed traffic in the window. Turns, spend and savings count requests on the selected UTC days;
    the session averages and cache stats describe every session overlapping the window, whole."""

    sessions: int = Field(description="Sessions overlapping the window, counted whole")
    turns: int = Field(description="Auto-routed requests on the selected UTC days")
    total_tokens: int | None = Field(
        default=None,
        description="Input and output tokens of routed generation requests on the selected UTC days, excluding "
        "classifier tokens; null when any selected requests predate daily token recording",
    )
    avg_turns_per_session: float | None = Field(
        description="Lifetime turns per overlapping session; null when the window has routed requests but no session "
        "rows for this router type, such as an alias whose router type changed mid-session"
    )
    avg_session_seconds: float | None = Field(description="Lifetime seconds per overlapping session; null as above")
    avg_tokens_per_session: float | None = Field(description="Lifetime tokens per overlapping session; null as above")
    spend: float = Field(description="What the selected days' routed traffic actually cost")
    classifier_cost: float | None = Field(
        description="Recorded LLM classifier cost already included in spend; null when any session turns predate "
        "subtotal recording, and zero for an empty window"
    )
    savings_estimated_turns: int = Field(
        description="Requests compared against the baseline: every request on complexity routers that recorded savings"
    )
    savings_estimated_actual_spend: float = Field(
        description="Actual spend, including classifier cost, for the compared requests"
    )
    savings_estimated_classifier_cost: float | None = Field(
        default=None,
        description="Classifier cost included in the compared actual spend; "
        "null when classification costs for those requests are unavailable",
    )
    compared_routers_turns: int = Field(
        description="Every request on the complexity and Switchyard routers that recorded savings, including the "
        "Switchyard requests with no savings estimate"
    )
    compared_routers_spend: float = Field(
        description="Actual spend, including classifier cost, for compared_routers_turns"
    )
    compared_routers_classifier_cost: float | None = Field(
        description="Classifier cost included in compared_routers_spend; "
        "null when any of those requests predate subtotal recording"
    )
    saved_spend: float | None = Field(
        description="Recorded savings on the selected UTC days; null when traffic has no recorded savings estimates. "
        "On totals this is the same daily figure the Overall savings view reports"
    )
    unattributed_saved_spend: float | None = Field(
        default=None,
        description="Part of saved_spend no router's daily rows account for, such as history recorded before "
        "per-router daily tracking; when set, baseline_spend and saved_pct are null",
    )
    baseline_spend: float | None = Field(
        description="Estimated single-model cost: compared actual spend plus recorded savings; "
        "null when traffic has no recorded savings"
    )
    saved_pct: float | None = Field(description="Recorded savings over baseline_spend, as a percentage")
    cache: AutoRouterCacheStats


class AutoRouterBenchmarkGroup(AutoRouterBenchmarkTotals):
    """One auto-router's slice of the benchmarks."""

    router_name: str = Field(description="The auto-router alias requests were sent to")
    router_type: str = Field(description="complexity, adaptive or quality")
    tier_turns: Mapping[str, int] = Field(
        default_factory=dict,
        description="Turns per tier, keyed by the tier name the routing decision recorded at "
        "request time (never re-derived at read time, since the tier-to-model mapping is "
        "mutable config). Tier names are scoped to this group's router_type and are not "
        "comparable across types: a complexity router reports 'SIMPLE'/'MEDIUM'/'COMPLEX'/"
        "'REASONING', a quality router reports its numeric quality tier, and an adaptive router "
        "records no tier at all. Turns no tier served (the classifier fell back to default_model) "
        "are absent rather than pooled under a sentinel key, so the values may sum to less than turns",
    )


class AutoRouterSessionResponse(LiteLLMBaseModel):
    """One auto-routed session as its own key sees it: what the last turn ran on, and what the session cost
    against the router's savings baseline (the priciest model in its hardest tier)."""

    session_id: str
    router_name: str = Field(description="The auto-router alias the session's requests were sent to")
    router_type: str = Field(description="complexity, adaptive or quality")
    turns: int = Field(description="Auto-routed turns the rollup has recorded for this session so far")
    last_model: str = Field(description="The deployment model the most recent turn was routed to")
    spend: float = Field(description="What the session's routed traffic actually cost, classifier calls included")
    total_spend: float | None = Field(
        default=None,
        description="Spend billed to this key under the session id, routed or not, from a shared Redis counter "
        "whose one-hour expiry every billed request resets. None without a shared Redis or once the counter "
        "expired. A best-effort figure, not a lifetime total: a session idle past the expiry restarts from zero, "
        "and a failed Redis write, eviction or flush drops spend without notice",
    )
    savings_estimated_turns: int = Field(description="Requests whose savings estimate recorded its baseline cost")
    savings_estimated_actual_spend: float = Field(
        description="Actual spend, including classifier cost, for requests whose estimate recorded its baseline cost"
    )
    saved_spend: float | None = Field(
        description="Recorded historical savings plus newer estimates, net of classifier cost. None until a turn is "
        "estimated. A turn that starts within the longest prompt-cache TTL its breakpoints use (5 minutes, or 1 hour "
        "with a 1h breakpoint) of the session's first observed turn, or of the last turn whose observation was "
        "incomplete, is not estimated, because the baseline's cache state is unknown then. Two kinds of turn are "
        "still estimated inside that window: turns that took the identical baseline path, and turns whose whole "
        "cached prefix the session had already written"
    )
    baseline_spend: float | None = Field(description="Estimated single-model cost: spend plus recorded savings")
    savings_estimated_baseline_spend: float | None = Field(
        description="Estimated single-model cost for requests whose estimate recorded its baseline cost"
    )
    baseline_model: str | None = Field(
        description="The savings baseline recorded by most session turns, including historical turns, recorded turn by "
        "turn, so it still names the counterfactual after the router is reconfigured or removed. None when no "
        "turn recorded one: rows from before the baseline was recorded, and adaptive and quality routers, "
        "which derive no baseline and so report no savings"
    )
    baseline_models: Mapping[str, int] = Field(
        description="Session turns recording each baseline model; more than one entry means the router's "
        "baseline changed mid-session; these counts do not imply savings coverage"
    )


class AutoRouterBenchmarksResponse(LiteLLMBaseModel):
    """Benchmarks for the auto-router dashboard, aggregated from the per-session and per-day rollups."""

    start_date: str = Field(description="Window start day, YYYY-MM-DD UTC, inclusive")
    end_date: str = Field(description="Window end day, YYYY-MM-DD UTC, inclusive")
    routers_in_scope: int = Field(
        description="How many groups this response carries. Every auto-router configured on the "
        "proxy counts, whether or not it served anything in the window. To count only the routers "
        "that did serve traffic, filter `groups` to the entries whose `sessions` is above zero"
    )
    totals: AutoRouterBenchmarkTotals
    groups: tuple[AutoRouterBenchmarkGroup, ...] = Field(
        description="One entry per auto-router, listed from the model registry rather than from "
        "the rollup, so a router appears as soon as it is configured and reads zero until it "
        "serves traffic. Semantic auto-routers are absent: they record no routing decision, so no "
        "session can ever be attributed to them"
    )


ShadowEvalStatus: TypeAlias = Literal["running", "completed", "stopped"]

ShadowEvalDirection: TypeAlias = Literal["forward", "reverse"]

ShadowEvalTargetType: TypeAlias = Literal["key", "team", "user"]

DEFAULT_SHADOW_EVAL_JUDGE_MODEL: Final[str] = "anthropic/claude-sonnet-5"

# Sample-count ceiling written on every new job: a zero-cost error loop (a shadow arm that
# fails before billing) never consumes spend budget, so it must terminate on count instead.
# A multi-router job writes one attempt row per router arm, so the valve is reached
# proportionally sooner; it is a safety valve, not a sample budget.
SHADOW_EVAL_TURN_VALVE: Final[int] = 10_000

SHADOW_EVAL_MAX_ROUTERS: Final[int] = 4

SHADOW_EVAL_RUBRIC_MAX_CHARS: Final[int] = 4_000

# Identifies the rubric grading contract (prompt, anchors, 1-5 scale) a job was created
# under. A sampler only runs rubric jobs whose version it implements.
SHADOW_EVAL_RUBRIC_VERSION: Final[int] = 1


class StartShadowEvalRequest(LiteLLMBaseModel):
    """Start duplicating one or more targets' traffic for blind comparison against an auto-router.

    A target is a virtual key, a team, or a user; each becomes its own leg with its own
    budget and stop state. Team and user targets match on the identity every request
    carries after auth (user_api_key_team_id / user_api_key_user_id), so they cover
    JWT-authenticated traffic, which presents no virtual key at all."""

    api_key_ids: tuple[str, ...] = Field(
        default=(),
        max_length=100,
        description=(
            "Hashed virtual keys whose traffic will be shadowed. Combined with team_ids and user_ids the job "
            "needs at least one target and at most 100, which also bounds every read the job's endpoints make. "
            "Each target carries its own max_budget spend budget, so one exhausting its budget leaves the "
            "others sampling."
        ),
    )
    team_ids: tuple[str, ...] = Field(
        default=(),
        max_length=100,
        description=(
            "Teams whose traffic will be shadowed, matched on the team every authenticated request resolves "
            "to, so a team's JWT-auth and virtual-key traffic are both sampled"
        ),
    )
    user_ids: tuple[str, ...] = Field(
        default=(),
        max_length=100,
        description=(
            "Users whose traffic will be shadowed, matched on the user every authenticated request resolves "
            "to across all their teams: JWT requests carrying their subject claim and virtual keys they own"
        ),
    )
    models: tuple[str, ...] = Field(
        default=(),
        max_length=100,
        description=(
            "Model groups to narrow the sampled traffic to, matched on the group the caller "
            "requested and resolved through model_group_alias, so an alias and its target are one "
            "name. Empty samples every model the targets use. This ANDs with the targets: a job "
            "over a user and one model samples that user's requests on that model across every key "
            "they own, and none of their other traffic. Forward jobs only: a reverse job samples "
            "exactly the traffic its own router served, which no other model group can name"
        ),
    )
    router_name: str | None = Field(
        default=None,
        description=(
            "The auto-router under evaluation, in either direction: the single-router spelling of "
            "router_names. Provide exactly one of the two fields"
        ),
    )
    router_names: tuple[str, ...] = Field(
        default=(),
        max_length=SHADOW_EVAL_MAX_ROUTERS,
        description=(
            "The auto-routers under evaluation, at most "
            f"{SHADOW_EVAL_MAX_ROUTERS}. Every sampled request runs through every router listed and each "
            "arm is judged independently against the same real response, so routers compare head-to-head "
            "on identical traffic. More than one router requires direction 'forward'. After validation "
            "this field always carries the full deduplicated set, whichever spelling the caller used"
        ),
    )
    direction: ShadowEvalDirection = Field(
        default="forward",
        description=(
            "forward answers 'should this key adopt router_name': it samples the requests the key did NOT "
            "route through the router and duplicates them through it. reverse answers 'is the router still "
            "worth it for a key already on it': it samples the requests the router did serve and duplicates "
            "them against baseline_model. The response the caller received is always the real arm"
        ),
    )
    baseline_model: str | None = Field(
        default=None,
        description=(
            "Required when direction is reverse and rejected otherwise: the fixed model the router's own "
            "responses are judged against. Must be a plain model rather than another auto-router"
        ),
    )
    skip_same_model: bool = Field(
        default=False,
        description=(
            "Reverse jobs only. When true, a sampled request whose response came from baseline_model's own "
            "model group (aliases resolved) is skipped instead of judged, so no shadow or judge call is made "
            "or billed for it and it never counts toward win, tie, or error rates. Skips are reported as "
            "same_model_skipped_count. Different model group names stay distinct even when they share a "
            "provider model"
        ),
    )
    shadow_percentage: float = Field(
        ge=0.1,
        le=100.0,
        description="Percentage of each target's requests to duplicate through the router",
    )
    judge_model: str = Field(
        default=DEFAULT_SHADOW_EVAL_JUDGE_MODEL,
        description=(
            "Model used to blindly judge real vs. shadow responses. The judge only compares two answers, so a "
            "mid-tier model (Claude Sonnet or GPT-4o class) is the sweet spot: small/nano-class models produce "
            "unreliable or malformed verdicts, while frontier reasoning models add cost without changing outcomes."
        ),
    )
    duration_days: int = Field(
        default=7,
        ge=1,
        le=30,
        description="How many days the job samples traffic before completing on its own",
    )
    max_budget: float = Field(
        default=10.0,
        ge=0.01,
        le=10_000,
        description=(
            "Per-target USD budget for the eval's own overhead, the shadow-arm and judge calls, priced with "
            "the same figures the spend pipeline bills. EACH scoped target samples until its recorded eval "
            "spend reaches this, so a job over N targets spends at most about N times max_budget; in-flight "
            "samples can overshoot the cap by one sampling cache window. Every router arm draws from the "
            "same per-target budget, so a multi-router job reaches it proportionally sooner"
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _reject_the_retired_turn_budget(cls, values: object) -> object:
        """Pydantic ignores unknown fields, so a caller still sending max_turns would
        silently run on the default dollar budget instead of the bound they asked for."""
        if isinstance(values, Mapping) and "max_turns" in values:
            raise ValueError("max_turns was replaced by max_budget, the per-target USD cap on the eval's own spend")
        return values

    @field_validator("shadow_percentage")
    @classmethod
    def _round_percentage(cls, value: float) -> float:
        return round(value, 2)

    @field_validator("api_key_ids", "team_ids", "user_ids", "models")
    @classmethod
    def _dedupe_targets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """A target named twice would collide with itself on the one-active-per-(target, direction)
        index; a model named twice is one scope entry."""
        return tuple(dict.fromkeys(value))

    @field_validator("models")
    @classmethod
    def _models_are_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not all(name.strip() for name in value):
            raise ValueError("models must be non-empty model group names")
        return value

    @model_validator(mode="after")
    def _at_least_one_target_at_most_hundred(self) -> "StartShadowEvalRequest":
        total: Final = len(self.api_key_ids) + len(self.team_ids) + len(self.user_ids)
        if total < 1:
            raise ValueError("at least one target is required: pass api_key_ids, team_ids, or user_ids")
        if total > 100:
            raise ValueError("at most 100 targets per job across api_key_ids, team_ids, and user_ids")
        return self

    @model_validator(mode="after")
    def _model_scope_is_forward_only(self) -> "StartShadowEvalRequest":
        """A reverse job admits exactly the requests its own router served, so every one of
        them names that router and nothing else; any other scope would sample nothing and
        the router itself is a no-op. Both readings are rejected rather than shipped as a
        job that silently never samples."""
        if self.models and self.direction == "reverse":
            raise ValueError(
                "models is only meaningful for a forward job; a reverse job samples its own router's traffic"
            )
        return self

    @model_validator(mode="after")
    def _baseline_model_matches_direction(self) -> "StartShadowEvalRequest":
        if self.direction == "reverse" and self.baseline_model is None:
            raise ValueError("baseline_model is required when direction is 'reverse'")
        if self.direction == "forward" and self.baseline_model is not None:
            raise ValueError("baseline_model is only meaningful when direction is 'reverse'")
        if self.direction == "forward" and self.skip_same_model:
            raise ValueError("skip_same_model is only meaningful when direction is 'reverse'")
        return self

    @model_validator(mode="after")
    def _resolve_router_set(self) -> "StartShadowEvalRequest":
        """Whichever spelling the caller used, router_names leaves validation as the full
        deduplicated set, so every downstream reader consumes one field."""
        if (self.router_name is None) == (not self.router_names):
            raise ValueError("provide exactly one of router_name or router_names")
        single: Final = () if self.router_name is None else (self.router_name,)
        routers: Final = tuple(dict.fromkeys(self.router_names or single))
        if not all(name.strip() for name in routers):
            raise ValueError("router names must be non-empty strings")
        if len(routers) > 1 and self.direction == "reverse":
            raise ValueError("a reverse job evaluates one router against baseline_model; pass a single router")
        # A returned model_copy is ignored on the __init__ construction path, so the
        # normalization must land as a self attribute store to hold for every caller.
        self.router_names = routers
        return self


class StartShadowEvalRubricRequest(StartShadowEvalRequest):  # frozen-ok: parent validator assigns router_names
    """A shadow eval whose judge also grades each response from 1 to 5 against an operator rubric."""

    rubric: str = Field(
        min_length=1,
        max_length=SHADOW_EVAL_RUBRIC_MAX_CHARS,
        description=(
            "The criteria the judge grades both responses against, in plain language, at most "
            f"{SHADOW_EVAL_RUBRIC_MAX_CHARS} characters. Each response gets an integer grade on a fixed scale "
            "where 1 fails the criteria and 5 fully meets them. Stored unchanged with the job and never edited"
        ),
    )

    @field_validator("rubric")
    @classmethod
    def _rubric_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rubric must contain criteria, not only whitespace")
        return value


class ShadowEvalSlice(LiteLLMBaseModel):
    """Judge outcomes for one slice of a job's verdicts: a router tier, one of the
    models that served the real arm, or one scoped target (embedded on that target's
    own entry, so slices never need re-joining to a target by id)."""

    group: str
    turn_count: int
    real_win_rate_pct: float = Field(
        description=(
            "Share of judged turns the real arm won, meaning the response the caller actually received: "
            "the key's own model in forward mode, the router's pick in reverse"
        )
    )
    shadow_win_rate_pct: float = Field(
        description=(
            "Share of judged turns the shadow arm won, meaning the duplicated response nobody was served: "
            "the router's pick in forward mode, baseline_model in reverse"
        )
    )
    tie_rate_pct: float
    avg_judge_confidence: float
    real_spend: float = Field(
        default=0.0,
        description=(
            "USD the real arm billed on this slice's judged turns, completion plus its own routing "
            "classifier when it routed, excluding turns litellm's response cache served for free"
        ),
    )
    shadow_spend: float = Field(
        default=0.0,
        description=(
            "USD the shadow arm billed on the same turns, completion plus its own routing classifier, "
            "excluding the judge and the same cache-served turns, so the two spends compare like for like"
        ),
    )
    cache_hit_turns: int = Field(
        default=0,
        description=(
            "Judged turns litellm's response cache served, excluded from both spends: an adopted router "
            "would be served by the same cache, so those turns cost the same either way"
        ),
    )


class ShadowEvalResult(LiteLLMBaseModel):
    """Stratified results of a shadow-eval job's verdicts so far."""

    by_tier: tuple[ShadowEvalSlice, ...]
    by_current_model: tuple[ShadowEvalSlice, ...] = Field(
        description=(
            "Sliced by the model that served the real arm: the keys' incumbent models in forward mode, "
            "and in reverse the models the router itself picked"
        )
    )
    by_router: tuple[ShadowEvalSlice, ...] = Field(
        default=(),
        description=(
            "One slice per router arm, grouped on the router name. Every arm of a multi-router job is "
            "judged against the same real responses over the same sampled requests, so these slices "
            "compare routers head-to-head: like-for-like win rates and spends on identical traffic. "
            "Verdicts from before arm stamping existed count toward the job's own router"
        ),
    )
    overall_shadow_win_rate_pct: float
    overall_tie_rate_pct: float
    sampled_real_spend: float = Field(
        default=0.0,
        description=(
            "USD the real arm billed across all judged turns, cache-served turns excluded. A judged turn "
            "is one (request, router arm) verdict, so a multi-router job counts the real response once per "
            "arm it was judged against; per-router comparisons read by_router"
        ),
    )
    sampled_shadow_spend: float = Field(
        default=0.0,
        description="USD the shadow arms billed across the same turns, judge excluded, like for like",
    )
    not_sampled_count: int | None = Field(
        default=None,
        description=(
            "Eligible requests the sampling dice skipped, summed over legs: the judged rows stand for "
            "judged + this many requests. None for jobs from before the funnel existed"
        ),
    )
    unjudgeable_count: int | None = Field(
        default=None,
        description="Sampled requests whose shape could not be judged (tool-final turn, empty text)",
    )
    shed_count: int | None = Field(
        default=None,
        description="Sampled requests dropped by the per-pod concurrency cap, so quiet periods are overweighted",
    )
    withheld_count: int | None = Field(
        default=None,
        description=(
            "Sampled requests the pipeline declined to spend on: no database to record into, an over-budget "
            "key or team, or the eval budget unverifiable or already reached (the in-flight burst as a job "
            "crosses max_budget lands here rather than vanishing from coverage)"
        ),
    )


class ShadowEvalJobTargetResponse(LiteLLMBaseModel):
    """One target a job shadows (a key, team, or user), with its own budget and stop state."""

    target_type: ShadowEvalTargetType = Field(description="What kind of entity this entry scopes")
    target_id: str = Field(description="The hashed virtual key, team id, or user id whose traffic this entry scopes")
    max_turns: int = Field(
        description=(
            "This target's sample-count ceiling: the whole budget for jobs created before max_budget "
            "existed, and the error-loop safety valve otherwise"
        )
    )
    max_budget: float | None = Field(
        default=None,
        description=(
            "This target's own USD budget for the eval's shadow and judge spend, independent of its "
            "siblings'; None on jobs created before spend budgets existed, which max_turns alone bounds"
        ),
    )
    stopped_at: datetime | None = Field(
        default=None,
        description=(
            "When this target's slot was stamped free, whether its own budget ran out, the window closed, "
            "or an operator stopped the job; status is derived, so a spent budget reads completed even "
            "while this is still unset"
        ),
    )
    attempt_count: int | None = Field(
        default=None,
        description=(
            "This target's sampled attempts so far, judged and errored alike, the same count the sampler "
            "budgets against max_turns; populated on list and detail responses. Frozen at stopped_at "
            "once the target is stamped, so in-flight attempts landing after a stop never reclassify it"
        ),
    )
    spend: float | None = Field(
        default=None,
        description=(
            "This target's recorded shadow plus judge spend in USD, the same figure the sampler budgets "
            "against max_budget; populated on list and detail responses and frozen at stopped_at "
            "exactly like attempt_count"
        ),
    )

    verdicts: "ShadowEvalSlice | None" = Field(
        default=None,
        description="This target's own judged-verdict slice; detail endpoint only, None until a turn is judged",
    )

    @property
    def budget_spent(self) -> bool:
        over_spend: Final = self.max_budget is not None and self.spend is not None and self.spend >= self.max_budget
        return over_spend or (self.attempt_count is not None and self.attempt_count >= self.max_turns)

    target_alias: str | None = Field(
        default=None,
        description=(
            "Display label resolved from the target's own row at read time: the key's alias, the team's "
            "alias, or the user's email; None when unset or deleted"
        ),
    )
    key_name: str | None = Field(
        default=None,
        description="Masked display name (sk-...) for key targets, resolved at read time; None for teams and users",
    )


class ShadowEvalJobResponse(LiteLLMBaseModel):
    """A shadow-eval job over one or more targets, each with its own budget and stop state;
    status is derived from stopped_by, the targets' stop and budget state, and ends_at,
    never stored, so no writer anywhere can produce an inconsistent one. Aggregate
    fields are populated by the detail endpoint only and stay None on list responses."""

    job_id: str
    targets: tuple[ShadowEvalJobTargetResponse, ...] = Field(
        min_length=1,
        description="The targets whose traffic this job evaluates, and only theirs, each with its own budget",
    )
    router_names: tuple[str, ...] = Field(
        min_length=1,
        description=(
            "Every auto-router this job runs as a shadow arm. Multi-router jobs sample one slice of "
            "traffic and judge every arm against the same real responses"
        ),
    )
    models: tuple[str, ...] = Field(
        default=(),
        description="Model groups the sampled traffic is narrowed to; empty means every model the targets use",
    )
    direction: ShadowEvalDirection = "forward"
    baseline_model: str | None = None
    skip_same_model: bool = Field(
        default=False,
        description="Whether this reverse job skips samples that baseline_model's own model group served",
    )
    judge_model: str
    shadow_percentage: float
    created_at: datetime
    ends_at: datetime
    stopped_by: str | None = Field(
        default=None,
        description=(
            "The operator who stopped the job early, recorded by the stop endpoint; 'unknown' backfilled "
            "by migration for jobs that displayed stopped when the column arrived; None when the job "
            "ended on its own. Its presence is what makes a job read stopped rather than completed"
        ),
    )

    judged_count: int | None = Field(default=None, description="Verdicts recorded; detail endpoint only")
    error_count: int | None = Field(default=None, description="Sampled attempts that errored; detail endpoint only")
    judge_spend: float | None = Field(default=None, description="Judge cost so far; detail endpoint only")
    last_error: str | None = Field(default=None, description="Most recent attempt error; detail endpoint only")
    results: ShadowEvalResult | None = Field(default=None, description="Stratified verdicts; detail endpoint only")
    same_model_skipped_count: int | None = Field(
        default=None,
        description=(
            "Sampled requests skipped because baseline_model's own model group served them, summed over "
            "targets; detail endpoint only and reported even before any turn is judged. None when coverage "
            "counts are unknown for any target"
        ),
    )

    @computed_field
    @property
    def router_name(self) -> str:
        """The first router, kept for callers that predate router_names; derived so the
        two fields can never disagree."""
        return self.router_names[0]

    @computed_field
    @property
    def status(self) -> ShadowEvalStatus:
        """Three recorded facts, no history-guessing: a stop is stopped_by (the migration
        backfills it for every job that displayed stopped when the column arrived, so the
        pre-column population is closed), completion is the window passing or every target
        spending its budget, and anything else is running. The all-targets-stamped fallback
        covers only stops written by pre-column pods during a rolling deploy."""
        if self.stopped_by is not None:
            return "stopped"
        if datetime.now(timezone.utc) >= (
            self.ends_at if self.ends_at.tzinfo else self.ends_at.replace(tzinfo=timezone.utc)
        ):
            return "completed"
        if all(target.budget_spent for target in self.targets):
            return "completed"
        if all(target.stopped_at is not None for target in self.targets):
            return "stopped"
        return "running"


class ShadowEvalRubricJobResponse(ShadowEvalJobResponse):
    """A rubric shadow eval job: the regular job view plus the rubric it grades against."""

    model_config = ConfigDict(frozen=True)

    rubric: str = Field(description="The criteria both responses are graded against, as stored at start")
    rubric_version: int = Field(description="The grading contract (prompt, anchors, 1-5 scale) the job runs under")


class ShadowEvalGradePair(LiteLLMBaseModel):
    """How many judged turns gave the real and shadow responses this pair of grades."""

    model_config = ConfigDict(frozen=True)

    real_grade: int = Field(description="Grade of the response the caller actually received, 1 to 5")
    shadow_grade: int = Field(description="Grade of the duplicated response nobody was served, 1 to 5")
    turn_count: int


class ShadowEvalRubricSlice(LiteLLMBaseModel):
    """Rubric grades for one router arm, or for every arm together."""

    model_config = ConfigDict(frozen=True)

    group: str
    graded_count: int = Field(description="Judged turns that carry both grades")
    ungraded_count: int = Field(
        description=(
            "Judged turns with a preference but no grades, such as turns a worker without rubric support "
            "judged. They are excluded from grade_distribution, never counted as low grades"
        )
    )
    grade_distribution: tuple[ShadowEvalGradePair, ...] = Field(
        description=(
            "Joint counts of (real_grade, shadow_grade) over graded turns, ordered by real then shadow grade, "
            "so turns where both responses were good or both were bad stay distinguishable"
        )
    )


class ShadowEvalRubricResultResponse(LiteLLMBaseModel):
    """A rubric job's grades so far. Error attempts are excluded, like the job's preference results."""

    model_config = ConfigDict(frozen=True)

    job_id: str
    rubric: str
    rubric_version: int
    overall: ShadowEvalRubricSlice = Field(
        description=(
            "Every arm together. A judged turn is one (request, router arm) pair, so a multi-router job "
            "counts each real response once per arm; compare routers with by_router"
        )
    )
    by_router: tuple[ShadowEvalRubricSlice, ...] = Field(
        description="One slice per router arm, ordered by router name, each graded against the same real responses"
    )


def __getattr__(name: str) -> object:
    if name in _REQUEST_MODELS_EXPORTS:
        return _LAZY_EXPORT.validate_python(getattr(importlib.import_module(_REQUEST_MODELS_MODULE), name))
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
