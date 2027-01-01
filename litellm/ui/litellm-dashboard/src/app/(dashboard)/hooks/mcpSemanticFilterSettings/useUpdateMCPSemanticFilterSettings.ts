import { apiClient } from "@/components/networking";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  type MCPSemanticFilterSettings,
  type MCPSemanticFilterSettingsUpdate,
  mcpSemanticFilterSettingsKeys,
} from "./useMCPSemanticFilterSettings";

export const useUpdateMCPSemanticFilterSettings = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<MCPSemanticFilterSettings, Error, MCPSemanticFilterSettingsUpdate>({
    mutationFn: async (settings: MCPSemanticFilterSettingsUpdate) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.patch<MCPSemanticFilterSettings>("/update/mcp_semantic_filter_settings", {
        accessToken,
        body: settings,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({
        queryKey: mcpSemanticFilterSettingsKeys.all,
      });
    },
  });
};
