import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState } from "react";
import { z } from "zod";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { Team } from "@/components/key_team_helpers/key_list";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import type { Agent } from "@/components/agents/types";
import { getAgentsList, teamListCall } from "@/components/networking";
import { backgroundFetchClient as client } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import type { components, operations } from "@/lib/http/schema";

export type ChangeDetail = components["schemas"]["AgentChangeDetail"];
export type ChangeSummary = components["schemas"]["AgentChangeSummary"];
export type Proposal =
  operations["propose_agent_change_v1_change_requests_post"]["requestBody"]["content"]["application/json"];

export type ManagedAgent = Agent & { version: number };
export function managed(agent: Agent): agent is ManagedAgent {
  return agent.version != null && Number.isInteger(agent.version) && agent.version >= 0;
}

const readOptions = { retry: false, gcTime: 0, refetchOnWindowFocus: false, refetchOnReconnect: false } as const;
const pageOptions = {
  ...readOptions,
  initialPageParam: undefined as string | undefined,
  getNextPageParam: (page: components["schemas"]["AgentChangePage"]) => page.next_cursor,
};

export function useProposalTeams(userId: string) {
  const { accessToken } = useAuthorized();
  const plane = useControlPlane();
  const options = {
    ...readOptions,
    enabled: Boolean(accessToken && userId),
    queryKey: ["agentChangeTeams", plane?.selected, userId],
    queryFn: () => teamListCall(accessToken ?? "", null, userId),
  };
  return useQuery<Team[]>(options);
}

export function useManagedAgents() {
  const { accessToken } = useAuthorized();
  return useQuery({
    ...readOptions,
    queryKey: ["agentChangeTargets"],
    queryFn: async () => (await getAgentsList(accessToken ?? "", false)).agents.filter(managed),
  });
}

export function useChanges(resourceId?: string, status?: ChangeSummary["status"], enabled = true) {
  const options = { ...pageOptions, enabled, queryKey: ["agentChanges", resourceId, status] };
  return useInfiniteQuery({
    ...options,
    queryFn: async ({ pageParam, signal }) => {
      const { data } = await client.GET("/v1/change_requests", {
        params: { query: { status: resourceId ? "deployed" : status, resource_id: resourceId, cursor: pageParam } },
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

export type Action =
  | { type: "propose"; body: Proposal }
  | { type: "withdraw"; id: string }
  | { type: "decide"; id: string; deploy: boolean; note: string }
  | { type: "restore"; agentId: string; source: number; expected: number };

function submit(action: Action) {
  switch (action.type) {
    case "propose":
      return client.POST("/v1/change_requests", { body: action.body });
    case "withdraw":
      return client.POST("/v1/change_requests/{id}/withdraw", { params: { path: { id: action.id } } });
    case "decide":
      return client.POST("/v1/change_requests/{id}/decide", {
        params: { path: { id: action.id } },
        body: { deploy: action.deploy, note: action.note },
      });
    case "restore":
      return client.POST("/v1/agents/{agent_id}/rollback", {
        params: { path: { agent_id: action.agentId } },
        body: { version: action.source, expected_version: action.expected },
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
  const unanswered = !known || known.status < 400 || known.status >= 500;
  return {
    detail,
    uncertain: unanswered && (!detail || detail.code === "store_unavailable"),
    outdated: detail?.code === "stale_version" || detail?.code === "already_decided",
  };
}

export type ActionFailure = ReturnType<typeof changeFailure> & { action: Action };

export function useChangeAction(onSuccess: (detail: ChangeDetail) => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ActionFailure>();
  const active = useRef(false);
  const locked = useRef(false);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);

  const blocked = busy || Boolean(error?.outdated || error?.uncertain);
  const send = async (action: Action): Promise<ActionFailure | undefined> => {
    if (locked.current || blocked) return;
    const sameSession = captureProxySession();
    const fail = (reason?: unknown) => {
      const failure = { ...changeFailure(reason), action };
      setError(failure);
      return failure;
    };
    locked.current = true;
    setBusy(true);
    setError(undefined);
    try {
      const { data } = await submit(action);
      if (!active.current || !sameSession()) return;
      if (!data) return fail();
      onSuccess(data);
    } catch (reason) {
      if (active.current && sameSession()) return fail(reason);
    } finally {
      locked.current = false;
      if (active.current) setBusy(false);
    }
  };
  return { send, busy, error, blocked, clearError: () => setError(undefined) };
}
