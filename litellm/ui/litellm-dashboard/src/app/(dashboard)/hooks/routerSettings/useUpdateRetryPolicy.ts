import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { callbacksKeys, routerSettingsKeys } from "./queryKeys";
import type { UpdateConfigResponse } from "./useUpdateConfig";

export type RetryPolicy = components["schemas"]["RetryPolicy"];
export type RetryPolicyPayload = Pick<
  components["schemas"]["UpdateRouterConfig"],
  "retry_policy" | "model_group_retry_policy"
>;

export const useUpdateRetryPolicy = (accessToken: string | null) => {
  const queryClient = useQueryClient();

  return useMutation<UpdateConfigResponse, Error, RetryPolicyPayload>({
    mutationFn: async (policy) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<UpdateConfigResponse>("/config/update", {
        accessToken,
        body: { router_settings: policy },
      });
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: callbacksKeys.all });
      void queryClient.invalidateQueries({ queryKey: routerSettingsKeys.all });
    },
  });
};
