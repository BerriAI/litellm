import type { ColumnFiltersState } from "@tanstack/react-table";
import { createParser, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useCallback } from "react";

import { uiHref } from "@/utils/uiHref";
import type { LogsTimeRange } from "./LogsTableToolbar";
import { LOG_FILTER_IDS } from "./useLogFilterLogic";

export const LOG_STATUS_FILTER_VALUES = ["success", "failure"] as const;
export type LogStatusFilterValue = (typeof LOG_STATUS_FILTER_VALUES)[number];

const ISO_INSTANT_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})$/;

export const parseAsIsoTimestamp = createParser<string>({
  parse: (value) => {
    const trimmed = value.trim();
    if (!ISO_INSTANT_RE.test(trimmed)) return null;
    const ms = Date.parse(trimmed);
    return Number.isFinite(ms) ? trimmed : null;
  },
  serialize: (value) => value,
});

export const logFilterParsers = {
  user_id: parseAsString,
  status: parseAsStringLiteral(LOG_STATUS_FILTER_VALUES),
  start_time: parseAsIsoTimestamp,
  end_time: parseAsIsoTimestamp,
};

export interface LogsSessionsLinkParams {
  userId: string;
  startTime: string;
  endTime: string;
  status?: LogStatusFilterValue;
}

export function logsSessionsHref({ userId, startTime, endTime, status }: LogsSessionsLinkParams): string {
  const query = new URLSearchParams({
    user_id: userId,
    start_time: startTime,
    end_time: endTime,
  });
  if (status) query.set("status", status);
  return `${uiHref("logs")}?${query.toString()}`;
}

function toIsoInstant(value: string): string | null {
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? new Date(ms).toISOString().replace(/\.000Z$/, "Z") : null;
}

export interface ParsedLogFilterUrlState {
  initialFilters: ColumnFiltersState;
  initialTimeRange: LogsTimeRange | null;
  hasCustomUrlWindow: boolean;
  urlUserId: string | null;
  urlStatus: LogStatusFilterValue | null;
  filterUrlKey: string;
  windowUrlKey: string;
  syncUrlFilters: (filters: ColumnFiltersState) => string;
  syncUrlTimeRange: (range: LogsTimeRange) => string;
  clearUrlFilters: () => void;
}

export function useLogFilterUrlState(): ParsedLogFilterUrlState {
  const [params, setParams] = useQueryStates(logFilterParsers, { history: "replace" });

  const urlUserId = params.user_id?.trim() || null;
  const urlStatus = params.status;

  const initialFilters: ColumnFiltersState = [];
  if (urlUserId) initialFilters.push({ id: LOG_FILTER_IDS.USER_ID, value: urlUserId });
  if (urlStatus) initialFilters.push({ id: LOG_FILTER_IDS.STATUS, value: urlStatus });

  const hasValidWindow =
    params.start_time !== null &&
    params.end_time !== null &&
    Date.parse(params.start_time) <= Date.parse(params.end_time);

  const initialTimeRange: LogsTimeRange | null = hasValidWindow
    ? {
        startTime: params.start_time!,
        endTime: params.end_time!,
        isCustomDate: true,
        interval: { value: 24, unit: "hours" },
      }
    : null;

  const filterUrlKey = `${urlUserId ?? ""}|${urlStatus ?? ""}`;
  const windowUrlKey = hasValidWindow ? `${params.start_time}|${params.end_time}` : "|";

  const hasAnyUrlParam = [params.user_id, params.status, params.start_time, params.end_time].some(
    (value) => value !== null,
  );

  const syncUrlFilters = useCallback(
    (filters: ColumnFiltersState): string => {
      if (!hasAnyUrlParam) return filterUrlKey;
      const userEntry = filters.find((filter) => filter.id === LOG_FILTER_IDS.USER_ID);
      const statusEntry = filters.find((filter) => filter.id === LOG_FILTER_IDS.STATUS);
      const nextUserId =
        typeof userEntry?.value === "string" && userEntry.value.trim() !== "" ? userEntry.value.trim() : null;
      const nextStatus =
        typeof statusEntry?.value === "string" &&
        (LOG_STATUS_FILTER_VALUES as readonly string[]).includes(statusEntry.value)
          ? (statusEntry.value as LogStatusFilterValue)
          : null;
      const nextKey = `${nextUserId ?? ""}|${nextStatus ?? ""}`;
      if (nextKey === filterUrlKey) return filterUrlKey;
      const nextParams = { user_id: nextUserId, status: nextStatus };
      void setParams(nextParams);
      return nextKey;
    },
    [filterUrlKey, hasAnyUrlParam, setParams],
  );

  const syncUrlTimeRange = useCallback(
    (range: LogsTimeRange): string => {
      if (!hasAnyUrlParam) return windowUrlKey;
      if (!range.isCustomDate) {
        const clearedRange = { start_time: null, end_time: null };
        void setParams(clearedRange);
        return "|";
      }
      const startIso = toIsoInstant(range.startTime);
      const endIso = toIsoInstant(range.endTime);
      if (!startIso || !endIso || Date.parse(startIso) > Date.parse(endIso)) {
        return windowUrlKey;
      }
      const nextParams = { start_time: startIso, end_time: endIso };
      void setParams(nextParams);
      return `${startIso}|${endIso}`;
    },
    [hasAnyUrlParam, setParams, windowUrlKey],
  );

  const clearUrlFilters = useCallback(() => {
    const clearedParams = { user_id: null, status: null, start_time: null, end_time: null };
    void setParams(clearedParams);
  }, [setParams]);

  return {
    initialFilters,
    initialTimeRange,
    hasCustomUrlWindow: hasValidWindow,
    urlUserId,
    urlStatus,
    filterUrlKey,
    windowUrlKey,
    syncUrlFilters,
    syncUrlTimeRange,
    clearUrlFilters,
  };
}
