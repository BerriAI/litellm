import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { generalSettingsKeys } from "./queryKeys";

export type GeneralSettingsItem = components["schemas"]["ConfigList"];
export type ConfigFieldUpdateRequest = components["schemas"]["ConfigFieldUpdate"];
export type ConfigFieldDeleteRequest = components["schemas"]["ConfigFieldDelete"];
export type ConfigFieldUpdateInput = Omit<ConfigFieldUpdateRequest, "config_type">;
export type ConfigFieldDeleteInput = Omit<ConfigFieldDeleteRequest, "config_type">;

export interface ConfigFieldMutationResponse {
  message?: string;
  status?: string;
}

export const useGeneralSettings = (accessToken: string | null) =>
  useQuery<GeneralSettingsItem[]>({
    queryKey: generalSettingsKeys.lists(),
    queryFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.get<GeneralSettingsItem[]>("/config/list", {
        accessToken,
        query: { config_type: "general_settings" },
      });
    },
    enabled: Boolean(accessToken),
  });

export const useUpdateGeneralSetting = (accessToken: string | null) => {
  const queryClient = useQueryClient();

  return useMutation<ConfigFieldMutationResponse, Error, ConfigFieldUpdateInput>({
    mutationFn: async ({ field_name, field_value }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      const body: ConfigFieldUpdateRequest = {
        field_name,
        field_value,
        config_type: "general_settings",
      };
      return apiClient.post<ConfigFieldMutationResponse>("/config/field/update", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: generalSettingsKeys.all });
    },
  });
};

export const useDeleteGeneralSetting = (accessToken: string | null) => {
  const queryClient = useQueryClient();

  return useMutation<ConfigFieldMutationResponse, Error, ConfigFieldDeleteInput>({
    mutationFn: async ({ field_name }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      const body: ConfigFieldDeleteRequest = {
        field_name,
        config_type: "general_settings",
      };
      return apiClient.post<ConfigFieldMutationResponse>("/config/field/delete", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: generalSettingsKeys.all });
    },
  });
};
