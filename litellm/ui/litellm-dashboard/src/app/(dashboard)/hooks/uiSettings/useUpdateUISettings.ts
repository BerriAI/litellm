import { apiClient } from "@/components/networking";
import type { operations } from "@/lib/http/schema";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";

export type UpdateUISettingsRequest =
  operations["update_ui_settings_update_ui_settings_patch"]["requestBody"]["content"]["application/json"];
export type UpdateUISettingsResponse =
  operations["update_ui_settings_update_ui_settings_patch"]["responses"][200]["content"]["application/json"];

const uiSettingsKeys = createQueryKeys("uiSettings");

export const useUpdateUISettings = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<UpdateUISettingsResponse, Error, UpdateUISettingsRequest>({
    mutationFn: async (settings: UpdateUISettingsRequest) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.patch<UpdateUISettingsResponse>("/update/ui_settings", {
        accessToken,
        body: settings,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: uiSettingsKeys.all });
    },
  });
};
