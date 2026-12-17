import { useMemo } from "react";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import {
  EMPTY_DAILY_ACTIVITY_METADATA,
  EMPTY_DAILY_ACTIVITY_RESPONSE,
  toDailyData,
  type DailyActivityRequest,
} from "@/components/UsagePage/dailyActivityApi";
import { all_admin_roles } from "@/utils/roles";
import { useAggregatedDailyActivity } from "@/app/(dashboard)/usage/_components/hooks/useAggregatedDailyActivity";
import { ENTITY_API } from "@/app/(dashboard)/usage/_components/components/EntityUsage/entityFetchFns";
import type { DailyData } from "@/components/UsagePage/types";
import { overviewTotals } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

export interface HomeKey {
  key: string;
  label: string;
}

function availableKeys(results: readonly DailyData[]): HomeKey[] {
  const entries = results.flatMap((day) => Object.entries(day.breakdown.api_keys));
  const aliases = new Map(
    entries.flatMap(([key, { metadata }]) => (metadata.key_alias ? [[key, metadata.key_alias] as const] : [])),
  );
  return [...new Set(entries.map(([key]) => key))]
    .map((key) => ({ key, label: aliases.get(key) ?? `${key.slice(0, 6)}…${key.slice(-4)}` }))
    .sort((a, b) => a.label.localeCompare(b.label));
}

export function useHomeUsage(range: { start: string; end: string }, model: string | null, apiKey: string | null) {
  const { accessToken, userRole, userId } = useAuthorized();
  const isAdmin = all_admin_roles.includes(userRole || "");
  const request: DailyActivityRequest | null =
    accessToken && (isAdmin || userId)
      ? {
          accessToken,
          startTime: new Date(`${range.start}T12:00:00`),
          endTime: new Date(`${range.end}T12:00:00`),
          entityIds: !isAdmin && userId ? [userId] : null,
          apiKeyLimit: 1000,
        }
      : null;
  const rangeDeps = [accessToken, isAdmin, userId, range.start, range.end];
  const baseline = useAggregatedDailyActivity({
    fetch: () => (request ? ENTITY_API.user.aggregated(request) : Promise.resolve(EMPTY_DAILY_ACTIVITY_RESPONSE)),
    enabled: request !== null,
    deps: rangeDeps,
  });
  const filtered = useAggregatedDailyActivity({
    fetch: () =>
      request
        ? ENTITY_API.user.aggregated({ ...request, model, apiKey })
        : Promise.resolve(EMPTY_DAILY_ACTIVITY_RESPONSE),
    enabled: request !== null && (model !== null || apiKey !== null),
    deps: [...rangeDeps, model, apiKey],
  });
  const { data, loading, failed, reload } = model || apiKey ? filtered : baseline;
  const baselineResults = useMemo(() => toDailyData(baseline.data), [baseline.data]);
  const keys = useMemo(() => availableKeys(baselineResults), [baselineResults]);

  return {
    results: useMemo(
      () => (data === baseline.data ? baselineResults : toDailyData(data)),
      [data, baseline.data, baselineResults],
    ),
    keys,
    keysLoading: baseline.loading,
    totals: overviewTotals(data.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA, null),
    loading,
    failed,
    keysTruncated: (baseline.data.metadata?.total_api_keys ?? 0) > (baseline.data.metadata?.api_key_limit ?? 1000),
    retry: reload,
  };
}
