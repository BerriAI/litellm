import React, { useState, useMemo } from "react";
import type { ParseKeys, TFunction } from "i18next";
import { useTranslation } from "react-i18next";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import PresidioDetectedEntities from "./PresidioDetectedEntities";
import BedrockGuardrailDetails, {
  BedrockGuardrailResponse,
} from "@/components/logs/detail/sections/GuardrailViewer/BedrockGuardrailDetails";
import ContentFilterDetails from "./ContentFilterDetails";
import CompliancePanel from "./CompliancePanel";
import { getSpendString } from "@/utils/dataUtils";

// ── Interfaces ──────────────────────────────────────────────────────────────

interface RecognitionMetadata {
  recognizer_name: string;
  recognizer_identifier: string;
}

interface GuardrailEntity {
  end: number;
  score: number;
  start: number;
  entity_type: string;
  analysis_explanation: string | null;
  recognition_metadata: RecognitionMetadata;
}

interface MaskedEntityCount {
  [key: string]: number;
}

interface MatchDetail {
  type: string;
  detection_method?: string;
  action_taken?: string;
  snippet?: string;
  category?: string;
  position?: number;
}

interface GuardrailInformation {
  duration: number | null;
  end_time: number | null;
  start_time: number | null;
  guardrail_mode: string | string[] | Record<string, unknown> | null;
  guardrail_name: string;
  guardrail_status: string;
  guardrail_response: GuardrailEntity[] | BedrockGuardrailResponse | any;
  masked_entity_count: MaskedEntityCount;
  guardrail_provider?: string;
  guardrail_id?: string;
  policy_template?: string;
  detection_method?: string;
  confidence_score?: number;
  classification?: Record<string, any> | string;
  match_details?: MatchDetail[] | string;
  patterns_checked?: number;
  alert_recipients?: string[];
  risk_score?: number;
  guardrail_usage?: Record<string, number>;
  guardrail_cost?: number;
  guardrail_cost_in_spend?: boolean;
}

interface GuardrailViewerProps {
  data: GuardrailInformation | GuardrailInformation[];
  accessToken?: string | null;
  logEntry?: {
    request_id: string;
    user?: string;
    model?: string;
    startTime?: string;
    metadata?: Record<string, any>;
  };
}

// ── Helpers ─────────────────────────────────────────────────────────────────

const PROVIDERS_WITH_CUSTOM_RENDERERS = new Set(["presidio", "bedrock", "litellm_content_filter"]);

/**
 * Extracts a plain string from guardrail_mode for display purposes.
 * Returns the first mode when multiple are present.
 */
const resolveMode = (mode: GuardrailInformation["guardrail_mode"]): string | null => {
  if (mode == null) return null;
  if (typeof mode === "string") return mode;
  if (Array.isArray(mode)) {
    const first = mode[0];
    return typeof first === "string" ? first : null;
  }
  if (typeof mode === "object" && "default" in mode) {
    const def = mode.default;
    if (typeof def === "string") return def;
    if (Array.isArray(def)) {
      const first = def[0];
      return typeof first === "string" ? first : null;
    }
  }
  return null;
};

/**
 * Checks whether guardrail_mode includes the given target stage.
 * Handles arrays (multi-stage guardrails) by checking all elements.
 */
const modeMatches = (mode: GuardrailInformation["guardrail_mode"], target: string): boolean => {
  if (mode == null) return false;
  if (typeof mode === "string") return mode === target;
  if (Array.isArray(mode)) return mode.includes(target);
  if (typeof mode === "object" && "default" in mode) {
    const def = mode.default;
    if (typeof def === "string") return def === target;
    if (Array.isArray(def)) return def.some((x) => typeof x === "string" && x === target);
  }
  return false;
};

const formatMode = (mode: GuardrailInformation["guardrail_mode"]): string => {
  const s = resolveMode(mode);
  if (s == null || s === "") return "—";
  return s.replace(/_/g, "-").toUpperCase();
};

const formatDurationMs = (seconds: number | null, t: TFunction): string => {
  if (seconds == null) return "—";
  const ms = Math.round(seconds * 1000);
  return t("logs.detail.guardrails.durationMs", { ms });
};

const getTotalMasked = (entry: GuardrailInformation): number => {
  return Object.values(entry.masked_entity_count || {}).reduce(
    (sum, count) => sum + (typeof count === "number" ? count : 0),
    0,
  );
};

type EntryOutcome = "passed" | "flagged" | "intervened" | "failed" | "not_run";

const getEntryOutcome = (entry: GuardrailInformation): EntryOutcome => {
  const status = (entry.guardrail_status ?? "").toLowerCase();
  if (status === "success") return "passed";
  if (status === "guardrail_flagged") return "flagged";
  if (status === "guardrail_intervened") return "intervened";
  if (status === "not_run") return "not_run";
  return "failed";
};

const isEntrySuccess = (entry: GuardrailInformation): boolean => getEntryOutcome(entry) === "passed";

const OUTCOME_LABEL: Record<EntryOutcome, ParseKeys> = {
  passed: "logs.detail.guardrails.outcome.passed",
  flagged: "logs.detail.guardrails.outcome.flagged",
  intervened: "logs.detail.guardrails.outcome.intervened",
  failed: "logs.detail.guardrails.outcome.failed",
  not_run: "logs.detail.guardrails.outcome.notRun",
};

const OUTCOME_BADGE_CLASS: Record<EntryOutcome, string> = {
  passed: "bg-success/15 text-success border border-success/20",
  flagged: "bg-warning/15 text-warning border border-warning/20",
  intervened: "bg-destructive/15 text-destructive border border-destructive/20",
  failed: "bg-destructive/15 text-destructive border border-destructive/20",
  not_run: "bg-muted text-muted-foreground border border-border",
};

const getHeaderOutcome = (counts: { evaluated: number; passed: number; flagged: number }): EntryOutcome => {
  if (counts.evaluated === 0) return "not_run";
  if (counts.passed === counts.evaluated) return "passed";
  if (counts.passed + counts.flagged === counts.evaluated) return "flagged";
  return "failed";
};

const getRiskColor = (score: number): string => {
  if (score <= 3) return "text-success bg-success/10 border-success/20";
  if (score <= 6) return "text-warning bg-warning/10 border-warning/20";
  return "text-destructive bg-destructive/10 border-destructive/20";
};

const getRiskScore = (entry: GuardrailInformation): number | null => {
  const outcome = getEntryOutcome(entry);
  if (outcome === "intervened" || outcome === "flagged") return entry.risk_score ?? null;
  if (outcome !== "passed") return null;

  // Prefer backend-computed score
  if (entry.risk_score != null) return entry.risk_score;
  if (entry.patterns_checked == null && entry.confidence_score == null) return null;

  // Fallback: compute from available data
  const totalMasked = getTotalMasked(entry);
  const patternsChecked = entry.patterns_checked ?? 0;
  const confidence = entry.confidence_score ?? 0;

  if (patternsChecked === 0 && confidence === 0) return 0;

  const matchRatio = patternsChecked > 0 ? totalMasked / patternsChecked : 0;
  let score = matchRatio * 7 + confidence * 3;
  if (totalMasked > 0 && score < 2) score = 2;
  return Math.min(10, Math.round(score * 10) / 10);
};

const getDisplayName = (entry: GuardrailInformation): string => {
  return entry.policy_template || entry.guardrail_name;
};

// ── Icons (inline SVGs) ─────────────────────────────────────────────────────

const ShieldIcon = () => (
  <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
    <circle cx="20" cy="20" r="20" fill="#EEF2FF" />
    <path
      d="M20 10l8 4v6c0 5.25-3.4 10.15-8 11.5C15.4 30.15 12 25.25 12 20v-6l8-4z"
      stroke="#6366F1"
      strokeWidth="1.5"
      fill="none"
    />
    <path
      d="M16 20l3 3 5-6"
      stroke="#6366F1"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      fill="none"
    />
  </svg>
);

const CheckCircleIcon = ({ className }: { className?: string }) => (
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none" className={className}>
    <circle cx="11" cy="11" r="10" stroke="#16A34A" strokeWidth="1.5" fill="#F0FDF4" />
    <path d="M7 11l3 3 5-6" stroke="#16A34A" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

const FailCircleIcon = ({ className }: { className?: string }) => (
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none" className={className}>
    <circle cx="11" cy="11" r="10" stroke="#DC2626" strokeWidth="1.5" fill="#FEF2F2" />
    <path d="M8 8l6 6M14 8l-6 6" stroke="#DC2626" strokeWidth="1.5" strokeLinecap="round" />
  </svg>
);

const FlagCircleIcon = ({ className }: { className?: string }) => (
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none" className={className}>
    <circle cx="11" cy="11" r="10" stroke="#D97706" strokeWidth="1.5" fill="#FFFBEB" />
    <path d="M11 6.5v5M11 14.5v.5" stroke="#D97706" strokeWidth="1.5" strokeLinecap="round" />
  </svg>
);

const OutcomeIcon = ({ outcome }: { outcome: EntryOutcome }) => {
  if (outcome === "passed") return <CheckCircleIcon />;
  if (outcome === "flagged") return <FlagCircleIcon />;
  if (outcome === "not_run") return <GrayDotIcon />;
  return <FailCircleIcon />;
};

const PlayCircleIcon = () => (
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none">
    <circle cx="11" cy="11" r="10" stroke="#3B82F6" strokeWidth="1.5" fill="#EFF6FF" />
    <path d="M9 7.5l6 3.5-6 3.5V7.5z" fill="#3B82F6" />
  </svg>
);

const GrayDotIcon = () => (
  <svg width="22" height="22" viewBox="0 0 22 22" fill="none">
    <circle cx="11" cy="11" r="5" fill="#9CA3AF" />
  </svg>
);

const ChevronIcon = ({ expanded }: { expanded: boolean }) => (
  <svg
    width="20"
    height="20"
    viewBox="0 0 20 20"
    fill="none"
    className={`transition-transform ${expanded ? "rotate-180" : ""}`}
  >
    <path d="M6 8l4 4 4-4" stroke="#6B7280" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

const DownloadIcon = () => (
  <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
    <path
      d="M8 2v8m0 0l-3-3m3 3l3-3M3 12h10"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
    />
  </svg>
);

// ── Sub-components ──────────────────────────────────────────────────────────

const REDACTED_GUARDRAIL_RESPONSE = "redacted-by-litellm";

const structuredClassification = (value: GuardrailInformation["classification"]) =>
  value !== null && typeof value === "object" ? value : undefined;

const structuredMatchDetails = (value: GuardrailInformation["match_details"]) => (Array.isArray(value) ? value : []);

const MatchDetailsTable = ({ matchDetails }: { matchDetails: MatchDetail[] }) => {
  const { t } = useTranslation();
  if (!matchDetails || matchDetails.length === 0) return null;

  return (
    <div className="mt-3">
      <h5 className="text-sm font-medium mb-2 text-foreground">
        {t("logs.detail.guardrails.matchDetails.title", { count: matchDetails.length })}
      </h5>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b text-left text-muted-foreground">
              <th className="pb-2 pr-4 font-medium">{t("logs.detail.guardrails.matchDetails.type")}</th>
              <th className="pb-2 pr-4 font-medium">{t("logs.detail.guardrails.matchDetails.method")}</th>
              <th className="pb-2 pr-4 font-medium">{t("logs.detail.guardrails.matchDetails.action")}</th>
              <th className="pb-2 font-medium">{t("logs.detail.guardrails.matchDetails.detail")}</th>
            </tr>
          </thead>
          <tbody>
            {matchDetails.map((match, idx) => (
              <tr key={idx} className="border-b border-border">
                <td className="py-2 pr-4">{match.type}</td>
                <td className="py-2 pr-4">
                  <span className="px-2 py-0.5 bg-muted text-foreground rounded-sm text-xs">
                    {match.detection_method ?? "-"}
                  </span>
                </td>
                <td className="py-2 pr-4">
                  <span
                    className={`px-2 py-0.5 rounded text-xs font-medium ${
                      match.action_taken === "BLOCK" ? "bg-destructive/15 text-destructive" : "bg-info/10 text-info"
                    }`}
                  >
                    {match.action_taken ?? "-"}
                  </span>
                </td>
                <td className="py-2 font-mono text-xs text-muted-foreground break-all">
                  {match.category ? `[${match.category}] ` : ""}
                  {match.snippet ?? "-"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

const GenericGuardrailResponse = ({ response }: { response: any }) => {
  const { t } = useTranslation();
  const [showRaw, setShowRaw] = useState(false);
  return (
    <div className="mt-3">
      <div className="border rounded-lg overflow-hidden">
        <div
          className="flex items-center justify-between p-3 bg-muted cursor-pointer hover:bg-accent"
          onClick={() => setShowRaw(!showRaw)}
        >
          <div className="flex items-center">
            <ChevronIcon expanded={showRaw} />
            <h5 className="font-medium text-sm ml-1">{t("logs.detail.guardrails.rawResponse")}</h5>
          </div>
        </div>
        {showRaw && (
          <div className="p-3 border-t bg-card">
            <pre className="bg-muted rounded-sm p-3 text-xs overflow-x-auto">{JSON.stringify(response, null, 2)}</pre>
          </div>
        )}
      </div>
    </div>
  );
};

// ── Timeline entry types ────────────────────────────────────────────────────

interface TimelineEntry {
  type: "request" | "guardrail" | "llm" | "response";
  label: string;
  offsetMs: number | null;
  outcome?: EntryOutcome;
}

type TimedGuardrailInformation = GuardrailInformation & { start_time: number; end_time: number };

const isTimed = (e: GuardrailInformation): e is TimedGuardrailInformation =>
  typeof e.start_time === "number" && typeof e.end_time === "number";

const belongsOnLifecycle = (e: GuardrailInformation): boolean => isTimed(e) || getEntryOutcome(e) !== "not_run";

// Sorts a phase's timed entries by start time while leaving its untimed entries in the
// slots they were recorded in. Applied per phase, never globally: an entry can land in
// more than one phase bucket, so a global pass can reorder one phase by another's clock.
const orderWithinPhase = (group: GuardrailInformation[]): GuardrailInformation[] => {
  const byStart = group.filter(isTimed).sort((a, b) => a.start_time - b.start_time);
  const timedSlots = new Map(group.flatMap((e, i) => (isTimed(e) ? [i] : [])).map((slot, k) => [slot, byStart[k]]));
  return group.map((e, i) => timedSlots.get(i) ?? e);
};

const RequestLifecycle = ({ entries }: { entries: GuardrailInformation[] }) => {
  const { t } = useTranslation();
  const sorted = useMemo(() => entries.filter(belongsOnLifecycle), [entries]);

  const timeline = useMemo(() => {
    if (sorted.length === 0) return [];

    const timed = sorted.filter(isTimed);
    const baseTime = timed.length > 0 ? Math.min(...timed.map((e) => e.start_time)) : null;
    const offsetOf = (e: GuardrailInformation): number | null =>
      baseTime === null || !isTimed(e) ? null : Math.round((e.end_time - baseTime) * 1000);
    const items: TimelineEntry[] = [];

    // Request received
    items.push({
      type: "request",
      label: t("logs.detail.guardrails.lifecycle.requestReceived"),
      offsetMs: baseTime === null ? null : 0,
    });

    // Pre-call guardrails — use modeMatches so array modes (e.g. ["pre_call", "post_call"])
    // place the entry in every matching bucket.
    const preCalls = orderWithinPhase(sorted.filter((e) => modeMatches(e.guardrail_mode, "pre_call")));
    const postCalls = orderWithinPhase(
      sorted.filter((e) => modeMatches(e.guardrail_mode, "post_call") || modeMatches(e.guardrail_mode, "logging_only")),
    );
    const duringCalls = orderWithinPhase(sorted.filter((e) => modeMatches(e.guardrail_mode, "during_call")));

    for (const e of preCalls) {
      items.push({
        type: "guardrail",
        label: t("logs.detail.guardrails.lifecycle.preCall", { name: getDisplayName(e) }),
        offsetMs: offsetOf(e),
        outcome: getEntryOutcome(e),
      });
    }

    // LLM call — infer from gap between pre-call end and post-call start
    const timedPre = preCalls.filter(isTimed);
    const timedPost = postCalls.filter(isTimed);
    const lastPreEnd = timedPre.length > 0 ? Math.max(...timedPre.map((e) => e.end_time)) : baseTime;
    const firstPostStart = timedPost.length > 0 ? Math.min(...timedPost.map((e) => e.start_time)) : undefined;
    const llmEndTime = firstPostStart ?? (lastPreEnd === null ? null : lastPreEnd + 1);

    items.push({
      type: "llm",
      label: t("logs.detail.guardrails.lifecycle.llmCall"),
      offsetMs: llmEndTime === null || baseTime === null ? null : Math.round((llmEndTime - baseTime) * 1000),
    });

    // During-call guardrails (rare)
    for (const e of duringCalls) {
      items.push({
        type: "guardrail",
        label: t("logs.detail.guardrails.lifecycle.duringCall", { name: getDisplayName(e) }),
        offsetMs: offsetOf(e),
        outcome: getEntryOutcome(e),
      });
    }

    // Post-call guardrails
    for (const e of postCalls) {
      items.push({
        type: "guardrail",
        label: t("logs.detail.guardrails.lifecycle.postCall", { name: getDisplayName(e) }),
        offsetMs: offsetOf(e),
        outcome: getEntryOutcome(e),
      });
    }

    // Response returned
    const maxEnd = timed.length > 0 ? Math.max(...timed.map((e) => e.end_time)) : null;
    const responseOffsetMs = maxEnd === null || baseTime === null ? null : Math.round((maxEnd - baseTime) * 1000) + 1;
    items.push({
      type: "response",
      label: t("logs.detail.guardrails.lifecycle.responseReturned"),
      offsetMs: responseOffsetMs,
    });

    return items;
  }, [sorted, t]);

  return (
    <div>
      <h4 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-4">
        {t("logs.detail.guardrails.lifecycle.title")}
      </h4>
      <div className="relative">
        {timeline.map((item, idx) => (
          <div key={idx} data-testid="lifecycle-row" className="flex items-start gap-3 relative">
            {/* Vertical line */}
            <div className="flex flex-col items-center">
              <div className="shrink-0">
                {item.type === "request" || item.type === "response" ? (
                  <GrayDotIcon />
                ) : item.type === "llm" ? (
                  <PlayCircleIcon />
                ) : (
                  <OutcomeIcon outcome={item.outcome ?? "failed"} />
                )}
              </div>
              {idx < timeline.length - 1 && <div className="w-0.5 bg-border grow" style={{ minHeight: "24px" }} />}
            </div>

            {/* Content */}
            <div className="pb-4 flex-1 min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className={`text-sm ${item.type === "llm" ? "text-info font-medium" : "text-foreground"}`}>
                  {item.label}
                </span>
                {item.outcome && (
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] font-bold uppercase ${OUTCOME_BADGE_CLASS[item.outcome]}`}
                  >
                    {t(OUTCOME_LABEL[item.outcome])}
                  </span>
                )}
                <span className="text-xs text-muted-foreground font-mono ml-auto shrink-0">
                  {item.offsetMs === null ? "—" : t("logs.detail.guardrails.lifecycle.offset", { ms: item.offsetMs })}
                </span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

// ── Evaluation Card ─────────────────────────────────────────────────────────

// Shared spend formatter so this chip renders the same dollar string as the
// Cost Breakdown panel above it (and never falls into JS e-notation below 1e-6).
const formatGuardrailCost = (cost: number): string => {
  if (cost === 0) return "$0.00";
  return getSpendString(cost, 8);
};

const EvaluationCard = ({ entry }: { entry: GuardrailInformation }) => {
  const { t } = useTranslation();
  const [expanded, setExpanded] = useState(false);
  const outcome = getEntryOutcome(entry);
  const totalMasked = getTotalMasked(entry);
  const displayName = getDisplayName(entry);
  const durationStr = formatDurationMs(entry.duration, t);
  const modeStr = formatMode(entry.guardrail_mode);
  const riskScore = getRiskScore(entry);
  const textRecords = entry.guardrail_usage?.["text_records"];

  const guardrailProvider = entry.guardrail_provider ?? "presidio";
  const guardrailResponse = entry.guardrail_response;
  const responseRedacted = guardrailResponse === REDACTED_GUARDRAIL_RESPONSE;
  const detailsRedacted = [guardrailResponse, entry.match_details, entry.classification].includes(
    REDACTED_GUARDRAIL_RESPONSE,
  );
  const shownResponse = responseRedacted ? undefined : guardrailResponse;
  const classification = structuredClassification(entry.classification);
  const matchDetails = structuredMatchDetails(entry.match_details);
  const presidioEntities = Array.isArray(guardrailResponse) ? guardrailResponse : [];
  const bedrockResponse =
    guardrailProvider === "bedrock" &&
    guardrailResponse !== null &&
    typeof guardrailResponse === "object" &&
    !Array.isArray(guardrailResponse)
      ? (guardrailResponse as BedrockGuardrailResponse)
      : undefined;

  // Match count string: "X/Y matched" or "X matched"
  const matchCountStr =
    entry.patterns_checked != null
      ? t("logs.detail.guardrails.card.matchedOfChecked", { matched: totalMasked, checked: entry.patterns_checked })
      : totalMasked > 0
        ? t("logs.detail.guardrails.card.matched", { count: totalMasked })
        : null;

  return (
    <div className="border border-border rounded-lg bg-card">
      {/* Collapsed header row */}
      <div
        className="flex items-center gap-3 px-4 py-3 cursor-pointer hover:bg-accent transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        {/* Status icon */}
        <div className="shrink-0">
          <OutcomeIcon outcome={outcome} />
        </div>

        {/* Name + badges */}
        <div className="flex items-center gap-2 flex-wrap flex-1 min-w-0">
          <span className="font-semibold text-foreground text-sm truncate">{displayName}</span>

          <span className="px-2 py-0.5 border border-info/20 bg-info/10 text-info rounded-sm text-[11px] font-semibold uppercase shrink-0">
            {modeStr}
          </span>

          <span
            className={`px-2 py-0.5 rounded text-[11px] font-semibold uppercase shrink-0 ${OUTCOME_BADGE_CLASS[outcome]}`}
          >
            {t(OUTCOME_LABEL[outcome])}
          </span>

          {matchCountStr && (
            <span
              className={`px-2 py-0.5 rounded text-[11px] font-medium shrink-0 ${
                totalMasked === 0
                  ? "bg-success/10 text-success border border-success/20"
                  : "bg-warning/10 text-warning border border-warning/20"
              }`}
            >
              {matchCountStr}
            </span>
          )}

          {entry.confidence_score != null && (
            <span className="px-2 py-0.5 bg-muted text-muted-foreground border border-border rounded-sm text-[11px] font-medium shrink-0">
              {t("logs.detail.guardrails.card.confidence", { value: (entry.confidence_score * 100).toFixed(0) })}
            </span>
          )}

          {riskScore != null && (
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger
                  render={
                    <span
                      className={`px-2 py-0.5 border rounded-sm text-[11px] font-semibold shrink-0 ${getRiskColor(riskScore)}`}
                    />
                  }
                >
                  {t("logs.detail.guardrails.card.risk", { score: riskScore })}
                </TooltipTrigger>
                <TooltipContent>{t("logs.detail.guardrails.card.riskTooltip", { score: riskScore })}</TooltipContent>
              </Tooltip>
            </TooltipProvider>
          )}

          {textRecords != null && (
            <span className="px-2 py-0.5 bg-muted text-muted-foreground border border-border rounded-sm text-[11px] font-medium shrink-0">
              {t("logs.detail.guardrails.card.textRecords", {
                count: textRecords,
                value: textRecords.toLocaleString(),
              })}
            </span>
          )}

          {entry.guardrail_cost != null && (
            <TooltipProvider>
              <Tooltip>
                <TooltipTrigger
                  render={
                    <span className="px-2 py-0.5 bg-muted text-muted-foreground border border-border rounded-sm text-[11px] font-semibold shrink-0" />
                  }
                >
                  {formatGuardrailCost(entry.guardrail_cost)}
                </TooltipTrigger>
                <TooltipContent>
                  {entry.guardrail_cost_in_spend === false
                    ? t("logs.detail.guardrails.card.costEstimated")
                    : t("logs.detail.guardrails.card.cost")}
                </TooltipContent>
              </Tooltip>
            </TooltipProvider>
          )}
        </div>

        {/* Right side: duration + method + chevron */}
        <div className="flex items-center gap-3 shrink-0">
          <span className="text-sm text-muted-foreground font-mono">{durationStr}</span>
          {entry.detection_method && (
            <span className="px-2 py-0.5 bg-muted text-muted-foreground border border-border rounded-sm text-[11px] font-medium">
              {entry.detection_method.split(",")[0].trim()}
            </span>
          )}
          <ChevronIcon expanded={expanded} />
        </div>
      </div>

      {/* Expanded details */}
      {expanded && (
        <div className="border-t border-border px-4 py-3">
          {/* Classification details for llm-judge */}
          {classification && (
            <div className="mb-3 bg-muted rounded-lg p-3 space-y-1">
              <h5 className="text-sm font-medium text-foreground mb-2">
                {t("logs.detail.guardrails.classification.title")}
              </h5>
              {classification.category && (
                <div className="flex text-sm">
                  <span className="font-medium w-1/3 text-muted-foreground">
                    {t("logs.detail.guardrails.classification.category")}
                  </span>
                  <span>{classification.category}</span>
                </div>
              )}
              {classification.article_reference && (
                <div className="flex text-sm">
                  <span className="font-medium w-1/3 text-muted-foreground">
                    {t("logs.detail.guardrails.classification.reference")}
                  </span>
                  <span className="font-mono">{classification.article_reference}</span>
                </div>
              )}
              {classification.confidence != null && (
                <div className="flex text-sm">
                  <span className="font-medium w-1/3 text-muted-foreground">
                    {t("logs.detail.guardrails.classification.confidence")}
                  </span>
                  <span>{(classification.confidence * 100).toFixed(0)}%</span>
                </div>
              )}
              {classification.reason && (
                <div className="flex text-sm">
                  <span className="font-medium w-1/3 text-muted-foreground">
                    {t("logs.detail.guardrails.classification.reason")}
                  </span>
                  <span>{classification.reason}</span>
                </div>
              )}
            </div>
          )}

          {/* Match details table */}
          {matchDetails.length > 0 && <MatchDetailsTable matchDetails={matchDetails} />}

          {/* Masked entity summary */}
          {totalMasked > 0 && (
            <div className="mt-3">
              <h5 className="text-sm font-medium text-foreground mb-2">
                {t("logs.detail.guardrails.card.maskedEntities")}
              </h5>
              <div className="flex flex-wrap gap-2">
                {Object.entries(entry.masked_entity_count || {}).map(([entityType, count]) => (
                  <span key={entityType} className="px-2 py-1 bg-info/10 text-info rounded-sm text-xs font-medium">
                    {entityType}: {count}
                  </span>
                ))}
              </div>
            </div>
          )}

          {detailsRedacted && (
            <p className="mt-3 text-sm text-muted-foreground">{t("logs.detail.guardrails.detailsRedacted")}</p>
          )}
          {outcome === "not_run" && typeof shownResponse === "string" && (
            <p className="text-sm text-muted-foreground">{shownResponse}</p>
          )}

          {/* Provider-specific details */}
          {guardrailProvider === "presidio" && presidioEntities.length > 0 && (
            <div className="mt-3">
              <PresidioDetectedEntities entities={presidioEntities} />
            </div>
          )}
          {guardrailProvider === "bedrock" && bedrockResponse && (
            <div className="mt-3">
              <BedrockGuardrailDetails response={bedrockResponse} />
            </div>
          )}
          {guardrailProvider === "litellm_content_filter" && shownResponse && (
            <div className="mt-3">
              <ContentFilterDetails response={shownResponse} />
            </div>
          )}
          {guardrailProvider && !PROVIDERS_WITH_CUSTOM_RENDERERS.has(guardrailProvider) && shownResponse && (
            <GenericGuardrailResponse response={shownResponse} />
          )}
        </div>
      )}
    </div>
  );
};

// ── Main Component ──────────────────────────────────────────────────────────

const GuardrailViewer = ({ data, accessToken, logEntry }: GuardrailViewerProps) => {
  const { t } = useTranslation();
  const guardrailEntries = useMemo(() => {
    return Array.isArray(data)
      ? data.filter((entry): entry is GuardrailInformation => Boolean(entry))
      : data
        ? [data]
        : [];
  }, [data]);

  const passedCount = guardrailEntries.filter(isEntrySuccess).length;
  const flaggedCount = guardrailEntries.filter((e) => getEntryOutcome(e) === "flagged").length;
  const notRunCount = guardrailEntries.filter((e) => getEntryOutcome(e) === "not_run").length;
  const evaluatedCount = guardrailEntries.length - notRunCount;
  const allPassed = evaluatedCount > 0 && passedCount === evaluatedCount;
  const headerOutcome = getHeaderOutcome({ evaluated: evaluatedCount, passed: passedCount, flagged: flaggedCount });

  const totalOverheadMs = useMemo(() => {
    return Math.round(guardrailEntries.reduce((sum, e) => sum + (e.duration ?? 0), 0) * 1000);
  }, [guardrailEntries]);

  if (guardrailEntries.length === 0) {
    return null;
  }

  const handleExport = () => {
    const blob = new Blob([JSON.stringify(guardrailEntries, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `guardrail-compliance-log-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bg-card rounded-xl border border-border shadow-xs w-full max-w-full overflow-hidden mb-6">
      {/* ── Header ─────────────────────────────────────────────── */}
      <div className="flex items-center justify-between px-6 py-4 border-b border-border">
        <div className="flex items-center gap-4">
          <ShieldIcon />
          <div>
            <h3 className="text-lg font-semibold text-foreground">{t("logs.detail.guardrails.title")}</h3>
            <div className="flex items-center gap-2 mt-0.5">
              <span className="text-sm text-muted-foreground">
                {t("logs.detail.guardrails.evaluated", { count: evaluatedCount })}
              </span>
              <span className="text-muted-foreground">|</span>
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-semibold ${OUTCOME_BADGE_CLASS[headerOutcome]}`}
              >
                {allPassed ? (
                  <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                    <path
                      d="M3 6l2.5 2.5L9 4"
                      stroke="currentColor"
                      strokeWidth="1.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                ) : null}
                {t("logs.detail.guardrails.passedCount", { count: passedCount })}
              </span>
              {flaggedCount > 0 && (
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-semibold ${OUTCOME_BADGE_CLASS.flagged}`}
                >
                  {t("logs.detail.guardrails.flaggedCount", { count: flaggedCount })}
                </span>
              )}
              {notRunCount > 0 && (
                <span
                  className={`inline-flex items-center px-2 py-0.5 rounded-full text-xs font-semibold ${OUTCOME_BADGE_CLASS.not_run}`}
                >
                  {t("logs.detail.guardrails.notRunCount", { count: notRunCount })}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-6">
          <div className="text-right">
            <div className="text-sm font-medium text-foreground">
              {t("logs.detail.guardrails.totalOverhead", { ms: totalOverheadMs })}
            </div>
          </div>

          <button
            onClick={handleExport}
            className="inline-flex items-center gap-2 px-4 py-2 border border-border rounded-lg text-sm font-medium text-foreground bg-card hover:bg-accent transition-colors"
          >
            <DownloadIcon />
            {t("logs.detail.guardrails.exportLog")}
          </button>
        </div>
      </div>

      {/* ── Compliance Panel ──────────────────────────────────── */}
      {accessToken && logEntry && (
        <div className="px-6 py-4 border-b border-border">
          <CompliancePanel accessToken={accessToken} logEntry={logEntry} />
        </div>
      )}

      {/* ── Body: stacked ──────────────────────────────────────── */}
      <div className="flex flex-col">
        {/* Request Lifecycle */}
        <div className="border-b border-border px-6 py-5">
          <RequestLifecycle entries={guardrailEntries} />
        </div>

        {/* Evaluation Details */}
        <div className="px-6 py-5">
          <h4 className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-4">
            {t("logs.detail.guardrails.evaluationDetails")}
          </h4>
          <div className="space-y-3">
            {guardrailEntries.map((entry, index) => (
              <EvaluationCard key={`${entry.guardrail_name ?? "guardrail"}-${index}`} entry={entry} />
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export default GuardrailViewer;
