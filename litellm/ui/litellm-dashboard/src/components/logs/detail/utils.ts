import type { TFunction } from "i18next";
import type { LogEntry } from "../types";

export const readMetaString = (metadata: Record<string, unknown> | undefined, key: string): string | undefined => {
  const value = metadata?.[key];
  return typeof value === "string" && value !== "" ? value : undefined;
};

/**
 * Utility functions for LogDetailsDrawer component.
 * These functions handle data formatting, validation, and guardrail calculations.
 */

export type SessionLogSortMode = "duration" | "start_time";

type SortableSessionLog = { startTime: string; endTime: string; request_duration_ms?: number };

const durationMs = (row: SortableSessionLog): number =>
  row.request_duration_ms ?? Date.parse(row.endTime) - Date.parse(row.startTime);

export function sortSessionLogs<T extends SortableSessionLog>(rows: T[], mode: SessionLogSortMode): T[] {
  if (mode === "start_time") {
    return [...rows].sort((a, b) => new Date(a.startTime).getTime() - new Date(b.startTime).getTime());
  }
  return [...rows].sort((a, b) => durationMs(b) - durationMs(a));
}

// Realtime and pass-through rows can span a whole session, so their duration does not measure generation
const TEXT_GENERATION_CALL_TYPES: ReadonlySet<string> = new Set([
  "completion",
  "acompletion",
  "text_completion",
  "atext_completion",
  "responses",
  "aresponses",
  "anthropic_messages",
  "aanthropic_messages",
  "generate_content",
  "agenerate_content",
  "generate_content_stream",
  "agenerate_content_stream",
]);

type OutputSpeedLog = Pick<
  LogEntry,
  "call_type" | "completion_tokens" | "request_duration_ms" | "cache_hit" | "metadata" | "status"
>;

export function getOutputTokensPerSecond({
  call_type,
  completion_tokens,
  request_duration_ms,
  cache_hit,
  metadata,
  status,
}: OutputSpeedLog): number | undefined {
  if (!TEXT_GENERATION_CALL_TYPES.has(call_type)) return undefined;
  if (status === "failure" || metadata?.status === "failure") return undefined;
  if (String(cache_hit).toLowerCase() === "true") return undefined;
  if (!Number.isFinite(completion_tokens) || completion_tokens <= 0) return undefined;
  if (!request_duration_ms || request_duration_ms < 0 || !Number.isFinite(request_duration_ms)) return undefined;
  const rate = (completion_tokens * 1000) / request_duration_ms;
  return Number.isFinite(rate) ? rate : undefined;
}

/**
 * Formats data for display. If input is a string, attempts to parse as JSON.
 * @param input - Data to format (string or object)
 * @returns Parsed JSON object or original input
 */
export function formatData(input: any) {
  if (typeof input === "string") {
    try {
      return JSON.parse(input);
    } catch {
      return input;
    }
  }
  return input;
}

/**
 * Checks if messages array/object contains data.
 * @param messages - Messages to check
 * @returns True if messages exist and have content
 */
export function checkHasMessages(messages: any): boolean {
  if (!messages) return false;
  if (Array.isArray(messages)) return messages.length > 0;
  if (typeof messages === "object") return Object.keys(messages).length > 0;
  return false;
}

/**
 * Checks if response object contains data.
 * @param response - Response to check
 * @returns True if response exists and has content
 */
export function checkHasResponse(response: any): boolean {
  if (!response) return false;
  return Object.keys(formatData(response)).length > 0;
}

/**
 * Normalizes guardrail information into an array.
 * @param guardrailInfo - Guardrail data (may be array, object, or null)
 * @returns Array of guardrail entries
 */
export function normalizeGuardrailEntries(guardrailInfo: any): any[] {
  if (Array.isArray(guardrailInfo)) return guardrailInfo;
  if (guardrailInfo) return [guardrailInfo];
  return [];
}

/**
 * Calculates total number of masked entities across all guardrail entries.
 * @param entries - Array of guardrail entries
 * @returns Total count of masked entities
 */
export function calculateTotalMaskedEntities(entries: any[]): number {
  return entries.reduce((sum, entry) => {
    const maskedCounts = entry?.masked_entity_count;
    if (!maskedCounts) return sum;
    return (
      sum +
      Object.values(maskedCounts).reduce<number>((acc, count) => (typeof count === "number" ? acc + count : acc), 0)
    );
  }, 0);
}

/**
 * Gets a display label for guardrail(s).
 * @param entries - Array of guardrail entries
 * @returns Display string for guardrail label
 */
export function getGuardrailLabel(entries: any[], t: TFunction): string {
  if (entries.length === 0) return "-";
  if (entries.length === 1) return entries[0]?.guardrail_name ?? "-";
  return t("logs.detail.guardrailLabel.count", { count: entries.length });
}

/**
 * Checks if vector store data exists in metadata.
 * @param metadata - Metadata object to check
 * @returns True if vector store data exists and is non-empty
 */
export function checkHasVectorStoreData(metadata: Record<string, any>): boolean {
  return (
    metadata.vector_store_request_metadata &&
    Array.isArray(metadata.vector_store_request_metadata) &&
    metadata.vector_store_request_metadata.length > 0
  );
}
