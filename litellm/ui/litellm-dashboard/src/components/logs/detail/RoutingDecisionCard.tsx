"use client";

import type { ParseKeys, TFunction } from "i18next";
import { ChevronDown, ChevronRight, Waypoints } from "lucide-react";
import { useState } from "react";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";
import { Card, CardAction, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import i18n from "@/i18n/i18n";
import { cn } from "@/lib/cva.config";
import {
  formatRoutingDuration,
  partitionRoutingSignals,
  resolveRoutingTiming,
  sortClassifierProbabilities,
  type RoutingTiming,
} from "./routingTiming";

export interface RoutingDecisionTierBoundaries {
  simple_medium?: number;
  medium_complex?: number;
  complex_reasoning?: number;
}

export interface RoutingDecision {
  router_model_name?: string;
  router_type?: string;
  routed_model?: string;
  cause?: string;
  tier?: string;
  tier_label?: string;
  request_type?: string;
  score?: number;
  signals?: string[];
  matched_keyword?: string;
  escalation_keyword?: string;
  classifier_model?: string;
  classifier_p_solve?: number;
  classifier_calibrated_p_solve?: number;
  classifier_threshold?: number;
  classifier_capability_boundary?: string;
  classifier_primary_rule?: string;
  classifier_calibration_version?: string;
  classifier_efficient_p_solve?: number;
  classifier_capable_p_solve?: number;
  classifier_calibrated_efficient_p_solve?: number;
  classifier_calibrated_capable_p_solve?: number;
  classifier_max_quality_gap?: number;
  classifier_confidence?: number;
  classifier_probabilities?: Record<string, number>;
  classifier_cost?: number;
  classifier_latency_ms?: number;
  escalated?: boolean;
  tier_boundaries?: RoutingDecisionTierBoundaries;
  reasoning_override_min_score?: number;
  heuristic_v2_forecast?: {
    probabilities: Record<string, number>;
    threshold: number;
    predicted_tier: string;
    request_type: string;
  };
}

const ROUTER_TYPE_LABELS: Record<string, ParseKeys> = {
  complexity: "logs.detail.routing.routerType.complexity",
  adaptive: "logs.detail.routing.routerType.adaptive",
  quality: "logs.detail.routing.routerType.quality",
};

/**
 * The tier the score alone would have produced, given the boundaries in effect when
 * the decision was made. Rendered as the bracket that explains a score, so it must
 * use the snapshot rather than today's config.
 */
function describeScoreAgainstBoundaries(
  score: number,
  boundaries?: RoutingDecisionTierBoundaries,
  renamed?: boolean,
  t: TFunction = i18n.t.bind(i18n),
): string | null {
  if (!boundaries) return null;
  const {
    simple_medium: simpleMedium,
    medium_complex: mediumComplex,
    complex_reasoning: complexReasoning,
  } = boundaries;
  if (simpleMedium === undefined || mediumComplex === undefined || complexReasoning === undefined) return null;

  const named = (range: string, tier: string): string => (renamed ? range : `${range}, ${tier}`);
  if (score < simpleMedium) return named(t("logs.detail.routing.scoreRange.below", { value: simpleMedium }), "SIMPLE");
  if (score < mediumComplex)
    return named(t("logs.detail.routing.scoreRange.between", { from: simpleMedium, to: mediumComplex }), "MEDIUM");
  if (score < complexReasoning)
    return named(t("logs.detail.routing.scoreRange.between", { from: mediumComplex, to: complexReasoning }), "COMPLEX");
  return named(t("logs.detail.routing.scoreRange.atOrAbove", { value: complexReasoning }), "REASONING");
}

function describePlanModeFloor(matchedKeyword: string | undefined, t: TFunction): string {
  if (matchedKeyword === "exit_plan_mode") return t("logs.detail.routing.cause.planModeExitTool");
  if (matchedKeyword) return t("logs.detail.routing.cause.planModeKeyword", { keyword: matchedKeyword });
  return t("logs.detail.routing.cause.planMode");
}

/**
 * The sentinel is the whole reason this row is worth reading: it is the string an operator
 * would add to housekeeping_patterns to cover another client, so naming it turns the row into
 * the instruction. Without it the drawer says only that the classifier was skipped.
 */
function describeHousekeeping(matchedKeyword: string | undefined, t: TFunction): string {
  if (matchedKeyword) return t("logs.detail.routing.cause.housekeepingKeyword", { keyword: matchedKeyword });
  return t("logs.detail.routing.cause.housekeeping");
}

/** Rows logged before the floor was recorded name what it tracked back then instead of a number. */
function describeReasoningOverride(tierLabel: string | undefined, floor: number | undefined, t: TFunction): string {
  const stated = floor === undefined ? t("logs.detail.routing.cause.simpleMediumBoundary") : String(floor);
  return t("logs.detail.routing.cause.reasoningOverride", { tier: tierLabel ?? "REASONING", floor: stated });
}

const CONSTANT_CAUSE_LABELS: Record<string, ParseKeys> = {
  heuristic_scorer: "logs.detail.routing.cause.heuristicScorer",
  heuristic_v2: "logs.detail.routing.cause.heuristicV2",
  capability_classifier: "logs.detail.routing.cause.capabilityClassifier",
  capability_classifier_fallback: "logs.detail.routing.cause.capabilityClassifierFallback",
  llm_v2_fallback: "logs.detail.routing.cause.llmV2Fallback",
  heuristic_first_short_circuit: "logs.detail.routing.cause.heuristicFirstShortCircuit",
  hybrid_short_circuit: "logs.detail.routing.cause.hybridShortCircuit",
  classifier_plugin: "logs.detail.routing.cause.classifierPlugin",
  semantic_keyword_match: "logs.detail.routing.cause.semanticKeywordMatch",
  session_affinity_pin: "logs.detail.routing.cause.sessionAffinityPin",
  session_affinity_escalation: "logs.detail.routing.cause.sessionAffinityEscalation",
  user_turn_continuation: "logs.detail.routing.cause.userTurnContinuation",
  modality_escalation: "logs.detail.routing.cause.modalityEscalation",
  modality_pin_override: "logs.detail.routing.cause.modalityPinOverride",
  quality_tier: "logs.detail.routing.cause.qualityTier",
  bandit: "logs.detail.routing.cause.bandit",
  default_fallback: "logs.detail.routing.cause.defaultFallback",
  classifier_fallback: "logs.detail.routing.cause.classifierFallback",
  default_model_fallback: "logs.detail.routing.cause.defaultModelFallback",
};

function describeCause(decision: RoutingDecision, t: TFunction): string {
  const {
    cause,
    classifier_model: classifierModel,
    matched_keyword: matchedKeyword,
    tier_label: tierLabel,
    reasoning_override_min_score: overrideFloor,
  } = decision;

  const constant = cause && Object.hasOwn(CONSTANT_CAUSE_LABELS, cause) ? CONSTANT_CAUSE_LABELS[cause] : undefined;
  if (constant) return t(constant);

  switch (cause) {
    case "llm_v2_classifier":
      return "FUSE v2";
    case "reasoning_override":
      return describeReasoningOverride(tierLabel, overrideFloor, t);
    case "llm_classifier":
      return classifierModel
        ? t("logs.detail.routing.cause.llmClassifierModel", { model: classifierModel })
        : t("logs.detail.routing.cause.llmClassifier");
    case "jev_classifier":
      return t("logs.detail.routing.cause.ossClassifier");
    case "literal_keyword_match":
    case "keyword":
      return matchedKeyword
        ? t("logs.detail.routing.cause.keywordMatchKeyword", { keyword: matchedKeyword })
        : t("logs.detail.routing.cause.keywordMatch");
    case "plan_mode":
      return describePlanModeFloor(matchedKeyword, t);
    case "housekeeping":
      return describeHousekeeping(matchedKeyword, t);
    default:
      return cause ?? t("logs.detail.routing.cause.unknown");
  }
}

/**
 * A request can ask to escalate and get nowhere, when its tier is already the highest
 * one configured. That row still has to say the caller asked, otherwise it reads as an
 * ordinary route; it just must not claim a bump that did not happen. Only called when
 * the request escalated or asked to, so there is no "did not escalate" case.
 */
function describeEscalation(escalated: boolean, keyword: string | undefined, t: TFunction): string {
  if (escalated)
    return keyword
      ? t("logs.detail.routing.escalation.yesKeyword", { keyword })
      : t("logs.detail.routing.escalation.yes");
  return keyword
    ? t("logs.detail.routing.escalation.requestedKeyword", { keyword })
    : t("logs.detail.routing.escalation.requested");
}

function DetailField({ label, children, className }: { label: string; children: React.ReactNode; className?: string }) {
  return (
    <div className={cn("min-w-0 space-y-0.5", className)}>
      <dt className="text-xs text-muted-foreground">{label}</dt>
      <dd className="min-w-0 break-words text-sm text-foreground">{children}</dd>
    </div>
  );
}

function PercentageField({ label, value, unit = "%" }: { label: string; value?: number; unit?: string }) {
  if (value === undefined) return null;
  return (
    <DetailField label={label}>
      <span className="tabular-nums">{`${(value * 100).toFixed(1)}${unit}`}</span>
    </DetailField>
  );
}

function TimingSummary({ timing }: { timing: RoutingTiming }) {
  const { t } = useTranslation();
  if (timing.totalDurationMs !== null) {
    return (
      <div className="shrink-0 space-y-0.5 text-left sm:text-right">
        <div className="text-xs text-muted-foreground">{t("logs.detail.routing.totalRequestTime")}</div>
        <div className="text-base font-semibold tabular-nums text-foreground">
          {formatRoutingDuration(timing.totalDurationMs)}
        </div>
      </div>
    );
  }
  if (timing.classifierLatencyMs !== null) {
    return (
      <div className="shrink-0 space-y-0.5 text-left sm:text-right">
        <div className="text-xs text-muted-foreground">{t("logs.detail.routing.routingTime")}</div>
        <div className="text-base font-semibold tabular-nums text-foreground">
          {formatRoutingDuration(timing.classifierLatencyMs)}
        </div>
      </div>
    );
  }
  return null;
}

function HeuristicV2ForecastSection({ forecast }: { forecast?: RoutingDecision["heuristic_v2_forecast"] }) {
  const { t } = useTranslation();
  if (!forecast) return null;

  return (
    <div className="border-t border-border pt-3">
      <div className="mb-2.5 text-sm font-medium text-foreground">{t("logs.detail.routing.heuristicV2.title")}</div>
      <dl className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2">
        <DetailField label={t("logs.detail.routing.heuristicV2.successByTier")} className="sm:col-span-2">
          <span className="flex flex-wrap gap-1.5 pt-0.5">
            {["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"].map((predictedTier) => (
              <Badge key={predictedTier} variant="outline" className="font-normal tabular-nums">
                {predictedTier} {(forecast.probabilities[predictedTier] * 100).toFixed(1)}%
              </Badge>
            ))}
          </span>
        </DetailField>
        <DetailField label={t("logs.detail.routing.heuristicV2.threshold")}>
          <span className="tabular-nums">{(forecast.threshold * 100).toFixed(1)}%</span>
        </DetailField>
        <DetailField label={t("logs.detail.routing.heuristicV2.predictedTier")}>{forecast.predicted_tier}</DetailField>
        <DetailField label={t("logs.detail.routing.requestType")}>{forecast.request_type}</DetailField>
      </dl>
    </div>
  );
}

function TimingBreakdown({ timing }: { timing: RoutingTiming }) {
  const { t } = useTranslation();
  if (timing.totalDurationMs === null || timing.classifierLatencyMs === null || timing.modelDurationMs === null) {
    return null;
  }

  return (
    <div className="space-y-1.5">
      <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-muted">
        {timing.classifierLatencyMs > 0 && (
          <div
            className="h-full bg-primary"
            style={{ width: `${Math.max(timing.routingSharePct, 2)}%` }}
            aria-hidden="true"
          />
        )}
        {timing.modelDurationMs > 0 && (
          <div
            className="h-full bg-muted-foreground/35"
            style={{ width: `${timing.modelSharePct}%` }}
            aria-hidden="true"
          />
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-xs text-muted-foreground tabular-nums">
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block size-2 rounded-[2px] bg-primary" aria-hidden="true" />
          <span>{t("logs.detail.routing.routingTime")}</span>
          <span className="font-medium text-foreground">{formatRoutingDuration(timing.classifierLatencyMs)}</span>
        </span>
        <span className="inline-flex items-center gap-1.5">
          <span className="inline-block size-2 rounded-[2px] bg-muted-foreground/35" aria-hidden="true" />
          <span>{t("logs.detail.routing.modelTime")}</span>
          <span className="font-medium text-foreground">{formatRoutingDuration(timing.modelDurationMs)}</span>
        </span>
      </div>
    </div>
  );
}

function ProbabilitiesSection({
  probabilities,
  selectedTier,
}: {
  probabilities: Record<string, number>;
  selectedTier?: string;
}) {
  const { t } = useTranslation();
  const entries = sortClassifierProbabilities(probabilities);
  if (entries.length === 0) return null;

  const selectedKey = selectedTier?.toUpperCase();

  return (
    <div className="border-t border-border pt-3">
      <div className="mb-2 text-xs font-medium text-muted-foreground">{t("logs.detail.routing.probabilities")}</div>
      <div className="space-y-1.5">
        {entries.map(([name, probability]) => {
          const pct = Math.max(0, Math.min(100, probability * 100));
          const isSelected = selectedKey !== undefined && name.toUpperCase() === selectedKey;
          return (
            <div key={name} className="grid grid-cols-[minmax(0,6.5rem)_1fr_3.5rem] items-center gap-3">
              <span
                className={cn("truncate text-xs", isSelected ? "font-medium text-foreground" : "text-muted-foreground")}
              >
                {name}
              </span>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                <div
                  role="meter"
                  aria-label={name}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={Number(pct.toFixed(1))}
                  className={cn("h-full rounded-full", isSelected ? "bg-primary" : "bg-muted-foreground/35")}
                  style={{ width: `${pct}%` }}
                />
              </div>
              <span
                className={cn(
                  "text-right text-xs tabular-nums",
                  isSelected ? "font-medium text-foreground" : "text-muted-foreground",
                )}
              >
                {pct.toFixed(1)}%
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function CapabilityForecast({ decision }: { decision: RoutingDecision }) {
  const { t } = useTranslation();
  const {
    classifier_p_solve: raw,
    classifier_calibrated_p_solve: calibrated,
    classifier_threshold: threshold,
    classifier_capability_boundary: boundary,
    classifier_primary_rule: rule,
    classifier_calibration_version: version,
  } = decision;
  if ([raw, calibrated, threshold, boundary, rule].every((value) => value === undefined)) return null;

  return (
    <div className="border-t border-border pt-3">
      <div className="mb-0.5 text-sm font-medium text-foreground">{t("logs.detail.routing.capability.title")}</div>
      <div className="mb-2.5 text-xs text-muted-foreground">{t("logs.detail.routing.capability.subtitle")}</div>
      <dl className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2">
        <PercentageField label={t("logs.detail.routing.capability.raw")} value={raw} />
        <PercentageField label={t("logs.detail.routing.capability.calibrated")} value={calibrated} />
        <PercentageField label={t("logs.detail.routing.capability.threshold")} value={threshold} />
        {boundary && <DetailField label={t("logs.detail.routing.capability.boundary")}>{boundary}</DetailField>}
        {rule && <DetailField label={t("logs.detail.routing.capability.rule")}>{rule}</DetailField>}
        {version && <DetailField label={t("logs.detail.routing.calibration")}>{version}</DetailField>}
      </dl>
    </div>
  );
}

function FuseV2Forecast({ decision }: { decision: RoutingDecision }) {
  const { t } = useTranslation();
  const {
    classifier_efficient_p_solve: rawEfficient,
    classifier_capable_p_solve: rawCapable,
    classifier_calibrated_efficient_p_solve: calibratedEfficient,
    classifier_calibrated_capable_p_solve: calibratedCapable,
    classifier_max_quality_gap: allowedGap,
    classifier_calibration_version: version,
  } = decision;
  if ([rawEfficient, rawCapable, calibratedEfficient, calibratedCapable, allowedGap].every((v) => v === undefined)) {
    return null;
  }
  const isCalibrated = [calibratedEfficient, calibratedCapable, version].some((value) => value !== undefined);
  const efficient = isCalibrated ? calibratedEfficient : rawEfficient;
  const capable = isCalibrated ? calibratedCapable : rawCapable;
  const gap = efficient !== undefined && capable !== undefined ? capable - efficient : undefined;

  return (
    <div className="border-t border-border pt-3">
      <div className="mb-2.5 text-sm font-medium text-foreground">{t("logs.detail.routing.fuseV2.title")}</div>
      <dl className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2">
        <PercentageField label={t("logs.detail.routing.fuseV2.efficientRaw")} value={rawEfficient} />
        <PercentageField label={t("logs.detail.routing.fuseV2.capableRaw")} value={rawCapable} />
        <PercentageField label={t("logs.detail.routing.fuseV2.efficientCalibrated")} value={calibratedEfficient} />
        <PercentageField label={t("logs.detail.routing.fuseV2.capableCalibrated")} value={calibratedCapable} />
        <PercentageField
          label={t("logs.detail.routing.fuseV2.appliedGap")}
          value={gap}
          unit={t("logs.detail.routing.fuseV2.percentagePoints")}
        />
        <PercentageField
          label={t("logs.detail.routing.fuseV2.allowedGap")}
          value={allowedGap}
          unit={t("logs.detail.routing.fuseV2.percentagePoints")}
        />
        {version && <DetailField label={t("logs.detail.routing.calibration")}>{version}</DetailField>}
      </dl>
    </div>
  );
}

function SignalsSection({ decision }: { decision: RoutingDecision }) {
  const { t } = useTranslation();
  const [showRawSignals, setShowRawSignals] = useState(false);
  const { primary, raw } = partitionRoutingSignals(decision.signals, decision);
  if (primary.length === 0 && raw.length === 0) return null;

  return (
    <div className="space-y-2 border-t border-border pt-3">
      {primary.length > 0 && (
        <div className="space-y-1.5">
          <div className="text-xs font-medium text-muted-foreground">{t("logs.detail.routing.signals")}</div>
          <div className="flex flex-wrap gap-1.5">
            {primary.map((signal) => (
              <Badge key={signal} variant="outline" className="font-normal">
                {signal}
              </Badge>
            ))}
          </div>
        </div>
      )}

      {raw.length > 0 && (
        <div>
          <button
            type="button"
            onClick={() => setShowRawSignals((open) => !open)}
            aria-expanded={showRawSignals}
            className="inline-flex items-center gap-1 rounded-sm text-xs text-muted-foreground transition-colors hover:text-foreground active:text-foreground/80 disabled:pointer-events-none disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
          >
            {showRawSignals ? (
              <ChevronDown className="size-3.5" aria-hidden />
            ) : (
              <ChevronRight className="size-3.5" aria-hidden />
            )}
            <span>{t("logs.detail.routing.rawSignals", { count: raw.length })}</span>
          </button>
          {showRawSignals && (
            <div className="mt-2 flex flex-wrap gap-1.5">
              {raw.map((signal) => (
                <Badge key={signal} variant="outline" className="font-normal text-muted-foreground">
                  {signal}
                </Badge>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function DecisionDetailsGrid({
  decision,
  scoreExplanation,
}: {
  decision: RoutingDecision;
  scoreExplanation: string | null;
}) {
  const { t } = useTranslation();
  const { request_type: requestType, score, escalated, escalation_keyword: escalationKeyword } = decision;

  return (
    <dl className="grid grid-cols-1 gap-x-6 gap-y-2.5 sm:grid-cols-2">
      <DetailField label={t("logs.detail.routing.decidedBy")}>{describeCause(decision, t)}</DetailField>

      {decision.classifier_model && (
        <DetailField label={t("logs.detail.routing.classifierModel")}>{decision.classifier_model}</DetailField>
      )}

      {decision.classifier_confidence != null && (
        <DetailField label={t("logs.detail.routing.confidence")}>
          <span className="tabular-nums">{(decision.classifier_confidence * 100).toFixed(1)}%</span>
        </DetailField>
      )}

      {decision.classifier_cost != null && (
        <DetailField label={t("logs.detail.routing.classifierCost")}>
          <span className="tabular-nums">${decision.classifier_cost.toFixed(8)}</span>
        </DetailField>
      )}

      {requestType && <DetailField label={t("logs.detail.routing.requestType")}>{requestType}</DetailField>}

      {score !== undefined && (
        <DetailField label={t("logs.detail.routing.score")}>
          <span className="tabular-nums">{score.toFixed(2)}</span>
          {scoreExplanation && <span className="ml-2 text-muted-foreground">({scoreExplanation})</span>}
        </DetailField>
      )}

      {escalated !== undefined && (
        <DetailField label={t("logs.detail.routing.escalated")}>
          {describeEscalation(escalated, escalationKeyword, t)}
        </DetailField>
      )}
    </dl>
  );
}

export function RoutingDecisionCard({
  decision,
  modelDurationMs,
  fallbackClassifierDurationMs,
  durationIncludesClassifier = false,
  className,
}: {
  decision?: RoutingDecision | null;
  modelDurationMs?: number | null;
  fallbackClassifierDurationMs?: number | null;
  durationIncludesClassifier?: boolean;
  className?: string;
}) {
  const { t } = useTranslation();
  if (!decision || !decision.cause) return null;

  const {
    router_model_name: routerModelName,
    router_type: routerType,
    routed_model: routedModel,
    tier,
    tier_label: tierLabel,
    score,
    tier_boundaries: tierBoundaries,
    heuristic_v2_forecast: forecast,
  } = decision;

  const timingInput = {
    decision,
    modelDurationMs,
    fallbackClassifierDurationMs,
    durationIncludesClassifier,
  };
  const timing = resolveRoutingTiming(timingInput);

  // On an override row the score did not decide the tier, so showing it against a
  // boundary would claim something untrue. Keyed off the cause rather than a marker
  // inside `signals`, which redaction can remove.
  const scoreExplanation =
    score !== undefined && decision.cause !== "reasoning_override" && decision.cause !== "plan_mode"
      ? describeScoreAgainstBoundaries(score, tierBoundaries, tierLabel !== undefined, t)
      : null;

  const hasTimingSummary = timing.totalDurationMs !== null || timing.classifierLatencyMs !== null;
  const hasSummaryBand = Boolean(routedModel) || hasTimingSummary;

  return (
    <Card size="sm" className={cn("mb-6 w-full max-w-full overflow-hidden", className)}>
      <CardHeader className="border-b border-border pb-3">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
          <CardTitle>{t("logs.detail.routing.title")}</CardTitle>
          {routerModelName && (
            <div className="inline-flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
              <Waypoints className="size-3.5 shrink-0" aria-hidden />
              <span className="truncate font-medium text-foreground">{routerModelName}</span>
              {routerType && (
                <span>
                  ({Object.hasOwn(ROUTER_TYPE_LABELS, routerType) ? t(ROUTER_TYPE_LABELS[routerType]) : routerType})
                </span>
              )}
            </div>
          )}
        </div>
        {tier && (
          <CardAction>
            <Badge variant="secondary" className="font-normal">
              {tierLabel ?? tier}
            </Badge>
          </CardAction>
        )}
      </CardHeader>

      <CardContent className="space-y-3.5">
        {hasSummaryBand && (
          <div className="space-y-3 border-b border-border pb-3.5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              {routedModel && (
                <div className="min-w-0 space-y-0.5">
                  <div className="text-xs text-muted-foreground">{t("logs.detail.routing.routedTo")}</div>
                  <div className="break-all text-sm font-medium text-foreground">{routedModel}</div>
                </div>
              )}
              <TimingSummary timing={timing} />
            </div>
            <TimingBreakdown timing={timing} />
          </div>
        )}

        <DecisionDetailsGrid decision={decision} scoreExplanation={scoreExplanation} />

        {decision.classifier_probabilities && (
          <ProbabilitiesSection probabilities={decision.classifier_probabilities} selectedTier={tier} />
        )}

        <HeuristicV2ForecastSection forecast={forecast} />

        <CapabilityForecast decision={decision} />
        <FuseV2Forecast decision={decision} />
        <SignalsSection decision={decision} />
      </CardContent>
    </Card>
  );
}

export default RoutingDecisionCard;
