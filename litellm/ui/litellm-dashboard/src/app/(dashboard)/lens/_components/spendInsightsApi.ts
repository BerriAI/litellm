import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import { decodeToken } from "@/utils/jwtUtils";
import type { Period } from "./insightsTypes";

// TODO: switch to schema.d.ts types (npm run gen:api) once the Lens spend insights backend routes merge
export interface ApiSpendInsights {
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
    by_task: Readonly<Record<string, number>>;
  }[];
  by_month: readonly { month: string; spend: number; merged_prs: number | null }[];
}

export interface ApiTeamPerson {
  user_id: string;
  user_email: string | null;
  spend: number;
  merged_prs: number | null;
  by_task: Readonly<Record<string, number>>;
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

const rangeQuery = ({ start, end }: Period) => ({ start_date: start, end_date: end });

export const useApiInsights = (period: Period, enabled: boolean) => {
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsights", accessToken, period],
    queryFn: () => client.get<ApiSpendInsights>("/lens/spend-insights", { accessToken, query: rangeQuery(period) }),
    enabled: Boolean(accessToken) && enabled,
    retry: false,
  };
  return useQuery(options);
};

export const useApiTeamPeople = (teamId: string | null, period: Period) => {
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsightsPeople", accessToken, teamId, period],
    queryFn: () =>
      client.get<ApiTeamPerson[]>(`/lens/spend-insights/teams/${encodeURIComponent(teamId ?? "")}/people`, {
        accessToken,
        query: rangeQuery(period),
      }),
    enabled: Boolean(accessToken && teamId),
    retry: false,
  };
  return useQuery(options);
};
