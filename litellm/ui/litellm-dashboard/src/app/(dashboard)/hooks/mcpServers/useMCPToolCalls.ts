import { useInfiniteQuery } from "@tanstack/react-query";

import { backgroundFetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

import { createQueryKeys } from "../common/queryKeysFactory";

export type MCPToolCall = components["schemas"]["ToolCall"];

export interface MCPToolCallFilters {
  readonly days: number;
  readonly user: string;
  readonly server: string;
  readonly tool: string;
  readonly status: "success" | "failure" | "all";
}

interface PageRequest {
  readonly start: string;
  readonly end: string;
  readonly cursor: string;
}

const MS_PER_DAY = 24 * 60 * 60 * 1000;

const mcpToolCallKeys = createQueryKeys("mcpToolCalls");

const fetchPage = async ({ days, user, server, tool, status }: MCPToolCallFilters, next: PageRequest | null) => {
  const now = Date.now();
  const start = next?.start ?? new Date(now - days * MS_PER_DAY).toISOString();
  const end = next?.end ?? new Date(now).toISOString();
  const { data } = await backgroundFetchClient.GET("/v1/mcp/logs", {
    params: {
      query: {
        start_date: start,
        end_date: end,
        user_id: user || undefined,
        server: server || undefined,
        tool: tool || undefined,
        status: status === "all" ? undefined : status,
        cursor: next?.cursor,
      },
    },
  });
  const cursor = data?.next_cursor;
  return { calls: data?.calls ?? [], next: cursor ? { start, end, cursor } : null };
};

export const useMCPToolCalls = (filters: MCPToolCallFilters) => {
  // Every page covers the time range the first one was read with, so calls made meanwhile do not shift the list.
  const pagedQuery = {
    queryKey: mcpToolCallKeys.list({ filters: { ...filters } }),
    queryFn: ({ pageParam }: { pageParam: PageRequest | null }) => fetchPage(filters, pageParam),
    initialPageParam: null as PageRequest | null,
    getNextPageParam: (last: Awaited<ReturnType<typeof fetchPage>>) => last.next,
  };
  return useInfiniteQuery(pagedQuery);
};
