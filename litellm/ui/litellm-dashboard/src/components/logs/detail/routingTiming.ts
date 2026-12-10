import { AUTOROUTER_CLASSIFIER_ORIGIN } from "./ClassifyTag";
import type { RoutingDecision } from "./RoutingDecisionCard";

const CANONICAL_TIER_ORDER = ["SIMPLE", "MEDIUM", "COMPLEX", "REASONING"] as const;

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
  startTime?: string;
  endTime?: string;
  completionStartTime?: string | null;
  proxy_server_request?: unknown;
  request_duration_ms?: number | null;
  metadata?: {
    internal_call_origin?: string;
    [key: string]: unknown;
  };
}

function finiteNonNegative(value: number | null | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) return null;
  return value;
}

function parseStreamFlag(rawRequest: unknown): boolean | null {
  if (rawRequest && typeof rawRequest === "object" && !Array.isArray(rawRequest)) {
    const stream = (rawRequest as Record<string, unknown>).stream;
    if (typeof stream === "boolean") return stream;
  }
  if (typeof rawRequest === "string") {
    try {
      const parsed: unknown = JSON.parse(rawRequest);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        const stream = (parsed as Record<string, unknown>).stream;
        if (typeof stream === "boolean") return stream;
      }
    } catch {
      return null;
    }
  }
  return null;
}

export function isStreamingLogEntry(
  logEntry?: {
    proxy_server_request?: unknown;
    completionStartTime?: string | null;
    endTime?: string | null;
  } | null,
): boolean {
  if (!logEntry) return false;
  const explicit = parseStreamFlag(logEntry.proxy_server_request);
  if (explicit !== null) return explicit;
  return Boolean(logEntry.completionStartTime && logEntry.endTime && logEntry.completionStartTime !== logEntry.endTime);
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
  durationIncludesClassifier = false,
}: {
  decision?: RoutingDecision | null;
  modelDurationMs?: number | null;
  fallbackClassifierDurationMs?: number | null;
  durationIncludesClassifier?: boolean;
}): RoutingTiming {
  const recordedClassifierMs = finiteNonNegative(decision?.classifier_latency_ms);
  const classifierLatencyMs =
    recordedClassifierMs ?? (isDecisionModelRouting(decision) ? finiteNonNegative(fallbackClassifierDurationMs) : null);
  const cleanDurationMs = finiteNonNegative(modelDurationMs);
  const hasBothDurations = classifierLatencyMs !== null && cleanDurationMs !== null;

  if (!hasBothDurations) {
    return {
      classifierLatencyMs,
      modelDurationMs: cleanDurationMs,
      totalDurationMs: null,
      routingSharePct: 0,
      modelSharePct: 0,
    };
  }

  const resolvedModelMs = durationIncludesClassifier
    ? Math.max(0, cleanDurationMs - classifierLatencyMs)
    : cleanDurationMs;
  const totalDurationMs = durationIncludesClassifier
    ? Math.max(cleanDurationMs, classifierLatencyMs)
    : classifierLatencyMs + cleanDurationMs;

  if (totalDurationMs <= 0) {
    return {
      classifierLatencyMs,
      modelDurationMs: resolvedModelMs,
      totalDurationMs,
      routingSharePct: 0,
      modelSharePct: 0,
    };
  }

  const routingSharePct = (classifierLatencyMs / totalDurationMs) * 100;
  const modelSharePct = 100 - routingSharePct;
  return {
    classifierLatencyMs,
    modelDurationMs: resolvedModelMs,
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

function parseTimestamp(value?: string): number {
  return value ? Date.parse(value) : Number.NaN;
}

function hasOverlappingNonClassifier(
  currentLog: SessionLogTimingLike,
  currentStartMs: number,
  currentEndMs: number,
  nonClassifiers: readonly SessionLogTimingLike[],
): boolean {
  if (!Number.isFinite(currentEndMs)) return false;
  return nonClassifiers.some((other) => {
    if (other.request_id === currentLog.request_id) return false;
    const otherStartMs = parseTimestamp(other.startTime);
    const otherEndMs = parseTimestamp(other.endTime);
    if (!Number.isFinite(otherStartMs) || !Number.isFinite(otherEndMs)) return false;
    return otherStartMs < currentEndMs && currentStartMs < otherEndMs;
  });
}

interface SiblingMatchContext {
  currentStartMs: number;
  currentEndMs: number;
  isStreaming: boolean;
  otherNonClassifierStarts: readonly number[];
}

function matchesSiblingClassifier(candidate: SessionLogTimingLike, ctx: SiblingMatchContext): boolean {
  const candidateStartMs = parseTimestamp(candidate.startTime);
  const candidateEndMs = parseTimestamp(candidate.endTime);
  if (!Number.isFinite(candidateEndMs)) return false;

  if (ctx.isStreaming) {
    if (!Number.isFinite(ctx.currentEndMs) || !Number.isFinite(candidateStartMs)) return false;
    return candidateStartMs >= ctx.currentStartMs && candidateEndMs <= ctx.currentEndMs;
  }

  const gapMs = ctx.currentStartMs - candidateEndMs;
  if (gapMs < 0 || gapMs > 30_000) return false;
  return !ctx.otherNonClassifierStarts.some(
    (otherStartMs) => otherStartMs >= candidateEndMs && otherStartMs <= ctx.currentStartMs,
  );
}

export function findSiblingClassifierDurationMs(
  currentLog: SessionLogTimingLike | null | undefined,
  sessionLogs: readonly SessionLogTimingLike[],
): number | undefined {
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
    return getLogDurationMs(classifiers[0]) ?? undefined;
  }

  const currentStartMs = parseTimestamp(currentLog.startTime);
  if (!Number.isFinite(currentStartMs)) return undefined;
  const currentEndMs = parseTimestamp(currentLog.endTime);
  if (hasOverlappingNonClassifier(currentLog, currentStartMs, currentEndMs, nonClassifiers)) {
    return undefined;
  }

  const otherNonClassifierStarts = nonClassifiers
    .filter((row) => row.request_id !== currentLog.request_id)
    .map((row) => parseTimestamp(row.startTime))
    .filter(Number.isFinite);

  const matchContext: SiblingMatchContext = {
    currentStartMs,
    currentEndMs,
    isStreaming: isStreamingLogEntry(currentLog),
    otherNonClassifierStarts,
  };
  const matchedDurations = classifiers
    .filter((candidate) => matchesSiblingClassifier(candidate, matchContext))
    .map(getLogDurationMs)
    .filter((duration): duration is number => duration !== null);

  return matchedDurations.length === 1 ? matchedDurations[0] : undefined;
}

export function formatRoutingDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "-";
  if (ms < 1000) {
    return `${Math.round(ms)} ms`;
  }
  return `${(ms / 1000).toFixed(2)} s`;
}

export function sortClassifierProbabilities(probabilities: Record<string, number>): Array<[string, number]> {
  const entries = Object.entries(probabilities);
  const canonicalLookup = new Map<string, number>(CANONICAL_TIER_ORDER.map((tier, index) => [tier, index]));
  const allCanonical = entries.every(([name]) => canonicalLookup.has(name.toUpperCase()));
  if (allCanonical) {
    return entries.sort(
      ([a], [b]) => (canonicalLookup.get(a.toUpperCase()) ?? 99) - (canonicalLookup.get(b.toUpperCase()) ?? 99),
    );
  }
  return entries.sort(([, a], [, b]) => b - a);
}

const REDUNDANT_CLASSIFIER_SIGNAL_PATTERN = /^(?:tier-probability:|[a-z0-9_-]+-confidence=|[a-z0-9_-]+-classifier:)/i;

export function partitionRoutingSignals(
  signals: readonly string[] | undefined,
  decision: RoutingDecision,
): { primary: string[]; raw: string[] } {
  if (!signals || signals.length === 0) return { primary: [], raw: [] };
  const hasStructuredClassifierView =
    decision.classifier_probabilities != null || decision.classifier_confidence != null;
  if (!hasStructuredClassifierView) {
    return { primary: [...signals], raw: [] };
  }

  const primary: string[] = [];
  const raw: string[] = [];
  for (const signal of signals) {
    if (REDUNDANT_CLASSIFIER_SIGNAL_PATTERN.test(signal)) {
      raw.push(signal);
    } else {
      primary.push(signal);
    }
  }
  return { primary, raw };
}
