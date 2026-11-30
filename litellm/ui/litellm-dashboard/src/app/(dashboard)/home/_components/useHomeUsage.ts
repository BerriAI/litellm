import { useEffect, useMemo, useState } from "react";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { defaultUsageDateRange } from "@/app/(dashboard)/usage/_components/usageUrlState";
import { getUsageTimeRangeOption, type RelativeTimeOption } from "@/components/shared/date_range_presets";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { useCurrentUser } from "@/app/(dashboard)/hooks/users/useCurrentUser";
import { gatewayDailyActivityCall } from "@/components/networking";
import { toDailyData } from "@/components/UsagePage/dailyActivityApi";
import type { DailyData } from "@/components/UsagePage/types";
import { all_admin_roles } from "@/utils/roles";
import { useAggregatedDailyActivity } from "@/app/(dashboard)/usage/_components/hooks/useAggregatedDailyActivity";
import { ENTITY_API } from "@/app/(dashboard)/usage/_components/components/EntityUsage/entityFetchFns";
import {
  fetchedRangeKey,
  selectGatewayActivity,
  type FetchedGatewayActivity,
  type GatewayActivity,
} from "@/app/(dashboard)/usage/_components/components/gatewayActivity";
import { EMPTY_DAILY_ACTIVITY_METADATA, type DailyActivityRequest } from "@/components/UsagePage/dailyActivityApi";
import {
  overviewTotals,
  type OverviewTotals,
} from "@/app/(dashboard)/usage/_components/components/overview/overviewData";

export interface HomeUsage {
  rangeLabel: RelativeTimeOption["label"] | null;
  results: readonly DailyData[];
  totals: OverviewTotals;
  loading: boolean;
  requestCountsPending: boolean;
  failed: boolean;
  budget: number | null;
  retry: () => void;
}

export function useHomeUsage(): HomeUsage {
  const { accessToken, userRole, userId } = useAuthorized();
  const { data: currentUser } = useCurrentUser();
  const isAdmin = all_admin_roles.includes(userRole || "");
  const [attempt, setAttempt] = useState(0);
  const { data: settings, isLoading: settingsLoading } = useUISettings();
  const setting = settings?.values?.usage_default_time_range;
  const range = useMemo(() => {
    const { value } = defaultUsageDateRange(setting);
    return { startTime: value.from, endTime: value.to };
  }, [setting]);

  const request = useMemo<DailyActivityRequest | null>(
    () =>
      !settingsLoading && accessToken && (isAdmin || userId)
        ? { accessToken, ...range, entityIds: isAdmin ? null : [userId as string] }
        : null,
    [accessToken, isAdmin, range, userId, settingsLoading],
  );
  const { data, loading, failed } = useAggregatedDailyActivity({
    fetch: () => ENTITY_API.user.aggregated(request as DailyActivityRequest),
    enabled: request !== null,
    deps: [accessToken, isAdmin, userId, range.startTime, range.endTime, attempt],
  });

  const rangeKey = fetchedRangeKey(range.startTime, range.endTime);
  const [gatewayResult, setGatewayResult] = useState<FetchedGatewayActivity | null>(null);
  const gateway = selectGatewayActivity(isAdmin, gatewayResult, rangeKey);
  useEffect(() => {
    if (settingsLoading || !isAdmin || !accessToken) return;
    let cancelled = false;
    gatewayDailyActivityCall(accessToken, range.startTime, range.endTime)
      .then((activity: GatewayActivity) => {
        const recorded = activity.total_successful_requests + activity.total_failed_requests > 0;
        if (!cancelled) setGatewayResult(recorded ? { rangeKey, value: activity } : null);
      })
      .catch(() => {
        if (!cancelled) setGatewayResult(null);
      });
    return () => {
      cancelled = true;
    };
  }, [isAdmin, accessToken, range, rangeKey, attempt, settingsLoading]);

  const results = useMemo(() => toDailyData(data), [data]);
  const totals = useMemo(
    () => overviewTotals(data.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA, gateway),
    [data.metadata, gateway],
  );

  return {
    rangeLabel: settingsLoading ? null : getUsageTimeRangeOption(setting).label,
    results,
    totals,
    loading: settingsLoading || loading,
    requestCountsPending: settingsLoading || (loading && gateway === null),
    failed,
    budget: currentUser?.max_budget ?? null,
    retry: () => setAttempt((n) => n + 1),
  };
}
