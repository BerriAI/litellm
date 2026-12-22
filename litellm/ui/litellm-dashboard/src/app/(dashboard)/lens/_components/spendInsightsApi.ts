import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { createApiClient } from "@/lib/http/client";
import { decodeToken } from "@/utils/jwtUtils";
import { DEMO_INSIGHTS, demoTeamPeople } from "./spendInsightsDemo";

// TODO: switch to schema.d.ts types (npm run gen:api) once the litellm_lens_spend_insights backend routes merge
export type TaskSpendMap = Readonly<Record<string, number>>;

export interface MonthRow {
  month: string;
  spend: number;
  merged_prs: number | null;
  total_tokens?: number | null;
}

export interface TeamRow {
  team_id: string;
  team_alias: string | null;
  spend: number;
  merged_prs: number | null;
  by_task: TaskSpendMap;
  gateway_spend?: number | null;
  sessions?: number | null;
}

export interface OutcomeTotals {
  spend: number;
  total_tokens: number;
  merged_prs: number;
  median_cycle_hours: number;
  post_release_defects: number;
}

export interface EngineeringOutcomes extends OutcomeTotals {
  team_id: string;
  gateway_spend: number;
  previous: OutcomeTotals;
  by_task: readonly { task: string; spend: number }[];
  by_month: readonly { month: string; total_tokens: number; merged_prs: number }[];
  delivery: {
    deployments_per_day: number;
    change_failure_rate: number;
    lead_time_hours: number;
    recovery_minutes: number;
  };
  cache: CacheUse;
}

export interface CacheUse {
  read_share: number;
  improvable_sessions: number;
}

export interface InsightsPeriod {
  start: string;
  end: string;
  previous_start?: string;
  previous_end?: string;
}

export interface SpendInsights {
  total_spend: number;
  labeled_spend: number;
  total_tokens: number;
  sessions: number;
  by_task: readonly { task: string; spend: number }[];
  by_team: readonly TeamRow[];
  by_month: readonly MonthRow[];
  optimize?: readonly OptimizeItem[];
  gateway_spend?: number | null;
  period?: InsightsPeriod;
  outcomes?: EngineeringOutcomes;
  cache?: CacheUse;
}

export interface OptimizeItem {
  kind: string;
  title: string;
  detail: string;
  monthly_savings: number;
  team_id?: string | null;
}

export interface TeamPerson {
  user_id: string;
  user_email: string | null;
  spend: number;
  merged_prs: number | null;
  by_task: TaskSpendMap;
  gateway_spend?: number | null;
  sessions?: number | null;
}

export interface ActivityCount {
  sessions: number;
  spend: number;
}

export interface ActivityDay {
  date: string;
  by_task: Readonly<Record<string, ActivityCount>>;
  by_model: Readonly<Record<string, ActivityCount>>;
}

export interface InsightsRange {
  start_date: string;
  end_date: string;
}

const useLensClient = () => {
  const { token, accessToken } = useAuthorized();
  const headerName = useMemo(
    () => (token ? sessionAuthHeaderName(decodeToken(token)) : getGlobalLitellmHeaderName()),
    [token],
  );
  const client = useMemo(
    () => createApiClient({ getBaseUrl: () => getProxyBaseUrl(), getAuthHeaderName: () => headerName }),
    [headerName],
  );
  return { client, accessToken };
};

export interface SpendInsightsResult {
  data: SpendInsights | undefined;
  isLoading: boolean;
  isDemo: boolean;
}

export const useSpendInsights = (range: InsightsRange | null): SpendInsightsResult => {
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsights", accessToken, range],
    queryFn: () => client.get<SpendInsights>("/lens/spend-insights", { accessToken, query: { ...range } }),
    enabled: Boolean(accessToken && range),
    retry: false,
  };
  const { data, isLoading, isError } = useQuery(options);
  const noSpend = data !== undefined && !(data.total_spend > 0);
  const isDemo = Boolean(range) && (isError || noSpend);
  return { data: isDemo ? DEMO_INSIGHTS : data, isLoading, isDemo };
};

export const useTeamPeople = (teamId: string | null, range: InsightsRange, isDemo: boolean) => {
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsightsPeople", accessToken, teamId, range],
    queryFn: () =>
      client.get<TeamPerson[]>(`/lens/spend-insights/teams/${encodeURIComponent(teamId ?? "")}/people`, {
        accessToken,
        query: { ...range },
      }),
    enabled: Boolean(accessToken && teamId) && !isDemo,
    retry: false,
  };
  const query = useQuery(options);
  const demo = useMemo(() => (isDemo && teamId ? demoTeamPeople(teamId) : undefined), [isDemo, teamId]);
  return demo ? { data: demo, isLoading: false, isError: false } : query;
};
