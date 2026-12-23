import { eachDayOfInterval, formatISO } from "date-fns";
import { createContext, useContext, useMemo } from "react";
import type { DateRangePickerValue } from "@/components/shared/date_picker_types";
import type { ModelActivityData } from "./types";

export const ActivityChartRange = createContext<DateRangePickerValue | undefined>(undefined);

const inactiveMetrics: ModelActivityData["daily_data"][number]["metrics"] = {
  prompt_tokens: 0,
  completion_tokens: 0,
  total_tokens: 0,
  api_requests: 0,
  spend: 0,
  successful_requests: 0,
  failed_requests: 0,
  cache_read_input_tokens: 0,
  cache_creation_input_tokens: 0,
  avg_response_time_ms: null,
};

export function useActivityChartDays(rows: ModelActivityData["daily_data"]): ModelActivityData["daily_data"] {
  const range = useContext(ActivityChartRange);
  return useMemo(() => {
    if (!rows.length || !range?.from || !range.to || range.to < range.from) return rows;
    const byDate = new Map(rows.map((row) => [row.date, row]));
    return eachDayOfInterval({ start: range.from, end: range.to }).map((day) => {
      const date = formatISO(day, { representation: "date" });
      return byDate.get(date) ?? { date, metrics: inactiveMetrics };
    });
  }, [range, rows]);
}
