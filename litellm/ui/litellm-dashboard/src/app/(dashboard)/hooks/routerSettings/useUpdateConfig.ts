import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { callbacksKeys, routerSettingsKeys } from "./queryKeys";

export type UpdateRouterConfig = components["schemas"]["UpdateRouterConfig"];
export type RouterSettingsPatch = Partial<UpdateRouterConfig>;
export type UpdateConfigRequest = Omit<components["schemas"]["ConfigYAML"], "router_settings"> & {
  router_settings?: RouterSettingsPatch | null;
};

export interface UpdateConfigResponse {
  message?: string;
  status?: string;
}

export const useUpdateConfig = (accessToken: string | null) => {
  const queryClient = useQueryClient();

  return useMutation<UpdateConfigResponse, Error, UpdateConfigRequest>({
    mutationFn: async (body) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<UpdateConfigResponse>("/config/update", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: callbacksKeys.all });
      void queryClient.invalidateQueries({ queryKey: routerSettingsKeys.all });
    },
  });
};
