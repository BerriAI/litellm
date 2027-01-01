import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { callbacksKeys } from "./queryKeys";

export type RouterSettingsConfig = Partial<components["schemas"]["UpdateRouterConfig"]>;

export interface CallbacksConfigResponse {
  status?: string;
  router_settings: RouterSettingsConfig;
}

export const useCallbacks = (accessToken: string | null, enabled = true) =>
  useQuery<CallbacksConfigResponse>({
    queryKey: callbacksKeys.details(),
    queryFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.get<CallbacksConfigResponse>("/get/config/callbacks", { accessToken });
    },
    enabled: Boolean(accessToken) && enabled,
  });
