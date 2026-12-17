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
import { overviewTotals } from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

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
          model,
          apiKey,
        }
      : null;
  const { data, loading, failed, reload } = useAggregatedDailyActivity({
    fetch: () => (request ? ENTITY_API.user.aggregated(request) : Promise.resolve(EMPTY_DAILY_ACTIVITY_RESPONSE)),
    enabled: request !== null,
    deps: [accessToken, isAdmin, userId, range.start, range.end, model, apiKey],
  });

  return {
    results: useMemo(() => toDailyData(data), [data]),
    totals: overviewTotals(data.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA, null),
    loading,
    failed,
    keysTruncated: (data.metadata?.total_api_keys ?? 0) > (data.metadata?.api_key_limit ?? 1000),
    retry: reload,
  };
}
