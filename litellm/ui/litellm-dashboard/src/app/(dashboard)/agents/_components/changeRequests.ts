import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import type { Agent } from "@/components/agents/types";
import { backgroundFetchClient as client } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type ChangeDetail = components["schemas"]["AgentChangeDetail"];
export type ChangeSummary = components["schemas"]["AgentChangeSummary"];

export type ManagedAgent = Agent & { version: number };

const readOptions = { retry: false, gcTime: 0, refetchOnWindowFocus: false, refetchOnReconnect: false } as const;
const pageOptions = {
  ...readOptions,
  initialPageParam: undefined as string | undefined,
  getNextPageParam: (page: components["schemas"]["AgentChangePage"]) => page.next_cursor,
};

export function useChanges(status?: ChangeSummary["status"], enabled = true) {
  const options = { ...pageOptions, enabled, queryKey: ["agentChanges", status] };
  return useInfiniteQuery({
    ...options,
    queryFn: async ({ pageParam, signal }) => {
      const { data } = await client.GET("/v1/change_requests", {
        params: { query: { status, cursor: pageParam } },
        signal,
      });
      if (!data) throw new Error("Missing change request page");
      return data;
    },
  });
}

export function useChangeDetail(id: string) {
  const options = { ...readOptions, queryKey: ["agentChange", id] };
  return useQuery({
    ...options,
    queryFn: async ({ signal }) => {
      const { data } = await client.GET("/v1/change_requests/{id}", { params: { path: { id } }, signal });
      if (data?.id !== id) throw new Error("Missing change request detail");
      return data;
    },
  });
}
