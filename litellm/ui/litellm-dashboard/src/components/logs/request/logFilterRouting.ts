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

export interface ParsedLogFilterUrlState {
  initialFilters: ColumnFiltersState;
  initialTimeRange: LogsTimeRange | null;
  hasCustomUrlWindow: boolean;
  clearUrlFilters: () => void;
}

export function useLogFilterUrlState(): ParsedLogFilterUrlState {
  const [params, setParams] = useQueryStates(logFilterParsers, { history: "replace" });

  const initialFilters: ColumnFiltersState = [];
  const userId = params.user_id?.trim();
  if (userId) initialFilters.push({ id: LOG_FILTER_IDS.USER_ID, value: userId });
  if (params.status) initialFilters.push({ id: LOG_FILTER_IDS.STATUS, value: params.status });

  const hasValidWindow =
    params.start_time !== null &&
    params.end_time !== null &&
    Date.parse(params.start_time) < Date.parse(params.end_time);

  const initialTimeRange: LogsTimeRange | null = hasValidWindow
    ? {
        startTime: params.start_time!,
        endTime: params.end_time!,
        isCustomDate: true,
        interval: { value: 24, unit: "hours" },
      }
    : null;

  const clearUrlFilters = useCallback(() => {
    const clearedParams = { user_id: null, status: null, start_time: null, end_time: null };
    void setParams(clearedParams);
  }, [setParams]);

  return {
    initialFilters,
    initialTimeRange,
    hasCustomUrlWindow: hasValidWindow,
    clearUrlFilters,
  };
}
