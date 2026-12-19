import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { z } from "zod";
import type { Agent } from "@/components/agents/types";
import { backgroundFetchClient as client } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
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

export function useChanges(status?: ChangeSummary["status"]) {
  const options = { ...pageOptions, queryKey: ["agentChanges", status] };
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

export type Action = { type: "withdraw"; id: string } | { type: "decide"; id: string; deploy: boolean; note: string };

function submit(action: Action) {
  switch (action.type) {
    case "withdraw":
      return client.POST("/v1/change_requests/{id}/withdraw", { params: { path: { id: action.id } } });
    case "decide":
      return client.POST("/v1/change_requests/{id}/decide", {
        params: { path: { id: action.id } },
        body: { deploy: action.deploy, note: action.note },
      });
  }
}

const detailFields = {
  code: z.string(),
  message: z.string(),
  field: z.string().optional(),
  current_version: z.number().optional(),
};
const failure = z.object({ detail: z.object(detailFields) });

export function changeFailure(error: unknown) {
  const known = error instanceof ApiError ? error : undefined;
  const detail = failure.safeParse(known?.body).data?.detail;
  const unanswered = !known || known.status >= 500;
  return {
    detail,
    // Nobody can tell whether the change was saved.
    uncertain: unanswered && (!detail || detail.code === "store_unavailable"),
    // What is on screen is no longer the latest.
    outdated: detail?.code === "stale_version" || detail?.code === "already_decided",
  };
}

export function useChangeAction(onSuccess: (detail: ChangeDetail) => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ReturnType<typeof changeFailure>>();
  const active = useRef(false);
  const locked = useRef(false);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const blocked = busy || Boolean(error?.outdated || error?.uncertain);
  const send = async (action: Action) => {
    if (locked.current || blocked) return;
    const sameSession = captureProxySession();
    locked.current = true;
    setBusy(true);
    setError(undefined);
    try {
      const { data } = await submit(action);
      if (!data) throw new Error("Missing write confirmation");
      if (active.current && sameSession()) onSuccess(data);
    } catch (reason) {
      if (active.current && sameSession()) setError(changeFailure(reason));
    } finally {
      locked.current = false;
      if (active.current) setBusy(false);
    }
  };
  return { send, busy, error, blocked, clearError: () => setError(undefined) };
}
