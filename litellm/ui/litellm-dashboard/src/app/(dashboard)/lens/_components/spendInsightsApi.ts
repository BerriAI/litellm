import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import { demoInsights, demoTeamPeople } from "./spendInsightsDemo";

// TODO: switch to schema.d.ts types (npm run gen:api) once the litellm_lens_spend_insights backend routes merge
export type TaskSpendMap = Readonly<Record<string, number>>;

export interface SpendInsights {
  total_spend: number;
  labeled_spend: number;
  total_tokens: number;
  sessions: number;
  by_task: readonly { task: string; spend: number }[];
  by_team: readonly {
    team_id: string;
    team_alias: string | null;
    spend: number;
    merged_prs: number | null;
    by_task: TaskSpendMap;
  }[];
  by_month: readonly { month: string; spend: number; merged_prs: number | null }[];
  optimize?: readonly OptimizeItem[];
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
}

export interface InsightsRange {
  start_date: string;
  end_date: string;
}

const quietClient = createApiClient({
  getBaseUrl: () => getProxyBaseUrl(),
  getAuthHeaderName: () => getGlobalLitellmHeaderName(),
});

/** The page shows real spend when the proxy has it, else the built-in demo (endpoint missing, failing or empty). */
export interface SpendInsightsResult {
  data: SpendInsights | undefined;
  isLoading: boolean;
  isDemo: boolean;
}

export const useSpendInsights = (range: InsightsRange | null): SpendInsightsResult => {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const options = {
    queryKey: ["lensSpendInsights", range],
    queryFn: () => quietClient.get<SpendInsights>("/lens/spend-insights", { accessToken, query: { ...range } }),
    enabled: Boolean(accessToken && range),
    retry: false,
  };
  const { data, isLoading, isError } = useQuery(options);
  const noSpend = data !== undefined && !(data.total_spend > 0);
  const isDemo = Boolean(range) && (isError || noSpend);
  const demo = useMemo(() => {
    if (!isDemo || !range) return undefined;
    const text = {
      routineTitle: t("lensSpendInsights.demo.routineTitle"),
      routineDetail: t("lensSpendInsights.demo.routineDetail"),
      cacheTitle: t("lensSpendInsights.demo.cacheTitle"),
      cacheDetail: t("lensSpendInsights.demo.cacheDetail"),
    };
    return demoInsights(range.end_date, text);
  }, [isDemo, range, t]);
  return { data: demo ?? data, isLoading, isDemo };
};

export const useTeamPeople = (teamId: string, range: InsightsRange, isDemo: boolean) => {
  const { accessToken } = useAuthorized();
  const options = {
    queryKey: ["lensSpendInsightsPeople", teamId, range],
    queryFn: () =>
      quietClient.get<TeamPerson[]>(`/lens/spend-insights/teams/${encodeURIComponent(teamId)}/people`, {
        accessToken,
        query: { ...range },
      }),
    enabled: Boolean(accessToken) && !isDemo,
    retry: false,
  };
  const query = useQuery(options);
  const demo = useMemo(() => (isDemo ? demoTeamPeople(teamId) : undefined), [isDemo, teamId]);
  return demo ? { data: demo, isLoading: false, isError: false } : query;
};
