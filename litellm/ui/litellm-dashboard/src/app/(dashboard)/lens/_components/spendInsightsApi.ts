import { useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { z } from "zod";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { sessionAuthHeaderName } from "@/components/lens/sessionAuthHeader";
import { getGlobalLitellmHeaderName, getProxyBaseUrl } from "@/components/networking";
import { createApiClient } from "@/lib/http/client";
import { decodeToken } from "@/utils/jwtUtils";
import type { Period } from "./insightsTypes";

// TODO: switch to schema.d.ts types (npm run gen:api) once the Lens spend insights backend routes merge
const spendFields = { spend: z.number(), merged_prs: z.number().nullable() };
const byTask = z.record(z.string(), z.number());
const teamFields = { ...spendFields, team_id: z.string(), team_alias: z.string().nullable(), by_task: byTask };
const personFields = { ...spendFields, user_id: z.string(), user_email: z.string().nullable(), by_task: byTask };
const insightsFields = {
  total_spend: z.number(),
  labeled_spend: z.number(),
  total_tokens: z.number(),
  sessions: z.number(),
  by_task: z.array(z.object({ task: z.string(), spend: z.number() })),
  by_team: z.array(z.object(teamFields)),
  by_month: z.array(z.object({ ...spendFields, month: z.string() })),
};
const spendInsightsReply = z.object(insightsFields);
const teamPeopleReply = z.array(z.object(personFields));

export type ApiSpendInsights = z.infer<typeof spendInsightsReply>;
export type ApiTeamPerson = z.infer<typeof teamPeopleReply>[number];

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
    queryFn: async () =>
      spendInsightsReply.parse(
        await client.get<unknown>("/lens/spend-insights", { accessToken, query: rangeQuery(period) }),
      ),
    enabled: Boolean(accessToken) && enabled,
    retry: false,
  };
  return useQuery(options);
};

export const useApiTeamPeople = (teamId: string | null, period: Period) => {
  const { client, accessToken } = useLensClient();
  const options = {
    queryKey: ["lensSpendInsightsPeople", accessToken, teamId, period],
    queryFn: async () =>
      teamPeopleReply.parse(
        await client.get<unknown>(`/lens/spend-insights/teams/${encodeURIComponent(teamId ?? "")}/people`, {
          accessToken,
          query: rangeQuery(period),
        }),
      ),
    enabled: Boolean(accessToken && teamId),
    retry: false,
  };
  return useQuery(options);
};
