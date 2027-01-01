import { useMutation, useQueryClient } from "@tanstack/react-query";

import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";

import { cloudZeroSettingsKeys } from "./useCloudZeroSettings";

type CloudZeroInitRequest = components["schemas"]["CloudZeroInitRequest"];
type CloudZeroInitResponse = components["schemas"]["CloudZeroInitResponse"];

export const useCloudZeroCreate = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<CloudZeroInitResponse, Error, CloudZeroInitRequest>({
    mutationFn: async (params) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<CloudZeroInitResponse>("/cloudzero/init", { accessToken, body: params });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: cloudZeroSettingsKeys.all });
    },
  });
};
