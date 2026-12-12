import { AUTOROUTER_CLASSIFIER_ORIGIN } from "./ClassifyTag";
import type { RoutingDecision } from "./RoutingDecisionCard";

const CLASSIFIER_CAUSES = new Set([
  "jev_classifier",
  "llm_classifier",
  "llm_v2_classifier",
  "llm_v2_fallback",
  "capability_classifier",
  "capability_classifier_fallback",
  "classifier_plugin",
  "classifier_fallback",
  "default_model_fallback",
]);

export interface RoutingTiming {
  classifierLatencyMs: number | null;
  modelDurationMs: number | null;
  totalDurationMs: number | null;
  routingSharePct: number;
  modelSharePct: number;
}

export interface SessionLogTimingLike {
  request_id: string;
  model?: string;
  startTime?: string;
  endTime?: string;
  request_duration_ms?: number | null;
  metadata?: {
    internal_call_origin?: string;
    [key: string]: unknown;
  };
}

export interface SiblingClassifierInfo {
  durationMs: number;
  model?: string;
}

function finiteNonNegative(value: number | null | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return null;
  return value;
}

export function isDecisionModelRouting(decision?: RoutingDecision | null): boolean {
  if (!decision) return false;
  if (finiteNonNegative(decision.classifier_latency_ms) !== null) return true;
  if (decision.classifier_model || decision.classifier_probabilities || decision.classifier_cost != null) return true;
  return decision.cause != null && CLASSIFIER_CAUSES.has(decision.cause);
}

export function resolveRoutingTiming({
  decision,
  modelDurationMs,
  fallbackClassifierDurationMs,
}: {
  decision?: RoutingDecision | null;
  modelDurationMs?: number | null;
  fallbackClassifierDurationMs?: number | null;
}): RoutingTiming {
  const recordedClassifierMs = finiteNonNegative(decision?.classifier_latency_ms);
  const classifierLatencyMs =
    recordedClassifierMs ?? (isDecisionModelRouting(decision) ? finiteNonNegative(fallbackClassifierDurationMs) : null);
  const cleanModelMs = finiteNonNegative(modelDurationMs);
  const hasBothDurations = classifierLatencyMs !== null && cleanModelMs !== null;
  const totalDurationMs = hasBothDurations ? classifierLatencyMs + cleanModelMs : null;

  if (!hasBothDurations || totalDurationMs === null || totalDurationMs <= 0) {
    return {
      classifierLatencyMs,
      modelDurationMs: cleanModelMs,
      totalDurationMs,
      routingSharePct: 0,
      modelSharePct: 0,
    };
  }

  const routingSharePct = (classifierLatencyMs / totalDurationMs) * 100;
  const modelSharePct = 100 - routingSharePct;
  return {
    classifierLatencyMs,
    modelDurationMs: cleanModelMs,
    totalDurationMs,
    routingSharePct,
    modelSharePct,
  };
}

function getLogDurationMs(row: SessionLogTimingLike): number | null {
  const explicit = finiteNonNegative(row.request_duration_ms);
  if (explicit !== null) return explicit;
  if (!row.startTime || !row.endTime) return null;
  const diff = Date.parse(row.endTime) - Date.parse(row.startTime);
  return finiteNonNegative(diff);
}

export function findSiblingClassifierLog(
  currentLog: SessionLogTimingLike | null | undefined,
  sessionLogs: readonly SessionLogTimingLike[],
): SiblingClassifierInfo | undefined {
  if (!currentLog || sessionLogs.length < 2) return undefined;
  if (currentLog.metadata?.internal_call_origin === AUTOROUTER_CLASSIFIER_ORIGIN) return undefined;

  const classifiers = sessionLogs.filter(
    (row) =>
      row.request_id !== currentLog.request_id && row.metadata?.internal_call_origin === AUTOROUTER_CLASSIFIER_ORIGIN,
  );
  if (classifiers.length === 0) return undefined;

  const nonClassifiers = sessionLogs.filter(
    (row) => row.metadata?.internal_call_origin !== AUTOROUTER_CLASSIFIER_ORIGIN,
  );
  if (classifiers.length === 1 && nonClassifiers.length === 1) {
    const durationMs = getLogDurationMs(classifiers[0]);
    if (durationMs === null) return undefined;
    return { durationMs, model: classifiers[0].model };
  }

  const currentStartMs = currentLog.startTime ? Date.parse(currentLog.startTime) : Number.NaN;
  if (!Number.isFinite(currentStartMs)) return undefined;

  let best: { durationMs: number; model?: string; gapMs: number } | null = null;
  for (const candidate of classifiers) {
    const candidateEndMs = candidate.endTime ? Date.parse(candidate.endTime) : Number.NaN;
    if (!Number.isFinite(candidateEndMs)) continue;
    const gapMs = currentStartMs - candidateEndMs;
    if (gapMs < -250 || gapMs > 30_000) continue;
    const durationMs = getLogDurationMs(candidate);
    if (durationMs === null) continue;
    if (!best || Math.abs(gapMs) < Math.abs(best.gapMs)) {
      best = { durationMs, model: candidate.model, gapMs };
    }
  }
  return best ? { durationMs: best.durationMs, model: best.model } : undefined;
}

export function formatRoutingDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "-";
  if (ms < 1000) {
    return `${Math.round(ms)} ms`;
  }
  return `${(ms / 1000).toFixed(2)} s`;
}
