import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { useQuery } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";
import useAuthorized from "../useAuthorized";

export type MCPSemanticFilterSettings = components["schemas"]["MCPSemanticFilterSettings"];
export type MCPSemanticFilterSettingsResponse = components["schemas"]["MCPSemanticFilterSettingsResponse"];
export type MCPSemanticFilterSettingsUpdate = Omit<MCPSemanticFilterSettings, "embedding_model" | "top_k"> & {
  embedding_model?: string | null;
  top_k?: number | null;
};

export const mcpSemanticFilterSettingsKeys = createQueryKeys("mcpSemanticFilterSettings");

export const useMCPSemanticFilterSettings = () => {
  const { accessToken } = useAuthorized();
  return useQuery<MCPSemanticFilterSettingsResponse>({
    queryKey: mcpSemanticFilterSettingsKeys.list({}),
    queryFn: async () =>
      await apiClient.get<MCPSemanticFilterSettingsResponse>("/get/mcp_semantic_filter_settings", { accessToken }),
    enabled: !!accessToken,
    staleTime: 60 * 60 * 1000,
    gcTime: 60 * 60 * 1000,
  });
};
