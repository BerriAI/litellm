import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { createApiClient } from "@/lib/http/client";
import { decodeToken } from "@/utils/jwtUtils";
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
  const { t } = useTranslation();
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
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsightsPeople", accessToken, teamId, range],
    queryFn: () =>
      client.get<TeamPerson[]>(`/lens/spend-insights/teams/${encodeURIComponent(teamId)}/people`, {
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
