"use client";

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import type { ResourceListPage } from "@/app/(dashboard)/hooks/common/useResourceList";
import type { Plugin } from "@/components/claude_code_plugins/types";
import { apiClient, getProxyBaseUrl, getPublicModelHubInfo, getUiConfig } from "@/components/networking";
import type { AgentCard, MCPServerData, ModelGroupInfo } from "@/components/PublicModelHubTableColumns";
import { useWorkerRouteLoading } from "@/contexts/AuthContext";

import type { HubTab } from "./useHubUrlState";
import { usePublicModelHubFacets } from "./usePublicModelHubFacets";
import { PUBLIC_MODEL_HUB_PAGE_SIZE, PUBLIC_MODEL_HUB_PATH, usePublicModelHubList } from "./usePublicModelHubList";

export interface HubInfo {
  docs_title: string;
  custom_docs_description: string | null;
  litellm_version: string;
  useful_links: Record<string, string | { url: string; index?: number }>;
}

const UI_CONFIG_QUERY = {
  queryKey: ["publicAiHub", "uiConfig"],
  queryFn: () => getUiConfig(),
  staleTime: Infinity,
  retry: false,
};

function agentRows(cards: AgentCard[]) {
  if (!Array.isArray(cards)) return [];
  return cards.map((agent) => {
    const catalogId = agent.url.slice(agent.url.lastIndexOf("/") + 1);
    return { ...agent, catalogId, name: agent.name?.trim() ? agent.name : catalogId };
  });
}

function mcpRows(servers: MCPServerData[]) {
  if (!Array.isArray(servers)) return [];
  return servers.map((server) => ({
    ...server,
    catalogId: server.server_id,
    description: typeof server.mcp_info?.description === "string" ? server.mcp_info.description : undefined,
  }));
}

export function useHubData(activeCatalog?: HubTab) {
  const isWorkerLoading = useWorkerRouteLoading();
  const config = useQuery(UI_CONFIG_QUERY);
  const ready = !isWorkerLoading && (config.isSuccess || config.isError);
  const deployment = getProxyBaseUrl();

  const info = useQuery<HubInfo>({
    queryKey: ["publicAiHub", deployment, "info"],
    queryFn: () => getPublicModelHubInfo(),
    enabled: ready,
  });
  const agents = useQuery({
    queryKey: ["publicAiHub", deployment, "agents"],
    queryFn: ({ signal }) => apiClient.get<AgentCard[]>("/public/agent_hub", { signal }).then(agentRows),
    enabled: ready && activeCatalog === "agents",
  });
  const mcp = useQuery({
    queryKey: ["publicAiHub", deployment, "mcp"],
    queryFn: ({ signal }) => apiClient.get<MCPServerData[]>("/public/mcp_hub", { signal }).then(mcpRows),
    enabled: ready && activeCatalog === "mcp",
  });
  const skills = useQuery<Plugin[]>({
    queryKey: ["publicAiHub", deployment, "skills"],
    queryFn: async ({ signal }) =>
      (await apiClient.get<{ plugins?: Plugin[] }>("/public/skill_hub", { signal })).plugins ?? [],
    enabled: ready,
  });

  const list = usePublicModelHubList(ready, deployment);
  const listLoading = !ready || list.isLoading;
  const models = { ...list, isLoading: listLoading && list.rows.length === 0 };
  const facets = usePublicModelHubFacets(ready, deployment);
  const [modelTotal, setModelTotal] = useState<number | undefined>(undefined);
  const settledTotal = !listLoading && !models.hasActiveQuery && !models.error ? models.rowCount : modelTotal;
  if (settledTotal !== modelTotal) setModelTotal(settledTotal);

  return { info, agents, mcp, skills, models, facets, modelTotal: settledTotal };
}

export type HubData = ReturnType<typeof useHubData>;

const openedModelQuery = (deployment: string, open: string | null, enabled: boolean) => ({
  queryKey: ["publicAiHub", deployment, "openedModel", open],
  queryFn: ({ signal }: { signal: AbortSignal }) =>
    apiClient.get<ResourceListPage<ModelGroupInfo>>(PUBLIC_MODEL_HUB_PATH, {
      query: { q: open ?? "", page_size: PUBLIC_MODEL_HUB_PAGE_SIZE },
      signal,
    }),
  enabled,
  retry: false,
});

export function useOpenedModel(open: string | null, rows: ModelGroupInfo[], enabled: boolean) {
  const isWorkerLoading = useWorkerRouteLoading();
  const deployment = getProxyBaseUrl();
  const onPage = rows.find((model) => model.model_group === open);
  const [kept, setKept] = useState<ModelGroupInfo | undefined>(undefined);
  const known = onPage ?? (kept?.model_group === open ? kept : undefined);
  const needsLookup = open !== null && known === undefined;
  const lookup = useQuery(openedModelQuery(deployment, open, enabled && !isWorkerLoading && needsLookup));
  const model = known ?? lookup.data?.data.find((found) => found.model_group === open);
  if (model !== undefined && model !== kept) setKept(model);
  return { model, pending: model === undefined && lookup.isLoading };
}
