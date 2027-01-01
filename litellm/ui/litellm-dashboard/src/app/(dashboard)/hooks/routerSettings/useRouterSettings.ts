import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { routerSettingsKeys } from "./queryKeys";

export type RouterSettingsResponse = components["schemas"]["RouterSettingsResponse"];
export type RouterSettingsField = components["schemas"]["RouterSettingsField"];
export type RouterSettingsSource = RouterSettingsResponse["source"];
export type RouterSettingSource = RouterSettingsSource[string];

export const useRouterSettings = (accessToken: string | null, enabled = true) => {
  const options = {
    queryKey: routerSettingsKeys.details(),
    queryFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.get<RouterSettingsResponse>("/router/settings", { accessToken });
    },
    enabled: Boolean(accessToken) && enabled,
    retry: false,
  };
  return useQuery<RouterSettingsResponse>(options);
};
