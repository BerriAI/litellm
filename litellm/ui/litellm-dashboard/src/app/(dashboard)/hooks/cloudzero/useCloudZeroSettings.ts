import { useMutation, useQuery, useQueryClient, type UseQueryOptions } from "@tanstack/react-query";

import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";

import { createQueryKeys } from "../common/queryKeysFactory";

type CloudZeroSettingsView = components["schemas"]["CloudZeroSettingsView"];
type CloudZeroSettingsUpdate = components["schemas"]["CloudZeroSettingsUpdate"];
type CloudZeroInitResponse = components["schemas"]["CloudZeroInitResponse"];

export const cloudZeroSettingsKeys = createQueryKeys("cloudZeroSettings");

const getCloudZeroSettings = async (accessToken: string): Promise<CloudZeroSettingsView | null> => {
  const data = await apiClient.get<CloudZeroSettingsView | null>("/cloudzero/settings", { accessToken });
  return data?.api_key_masked || data?.connection_id ? data : null;
};

export const useCloudZeroSettings = (accessToken: string) => {
  const options: UseQueryOptions<CloudZeroSettingsView | null> = {
    queryKey: cloudZeroSettingsKeys.list({}),
    queryFn: async () => await getCloudZeroSettings(accessToken),
    enabled: !!accessToken,
    staleTime: 60 * 60 * 1000, // 1 hour - data rarely changes
    gcTime: 60 * 60 * 1000, // 1 hour - keep in cache for 1 hour
  };
  return useQuery(options);
};

export const useCloudZeroUpdateSettings = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<CloudZeroInitResponse, Error, CloudZeroSettingsUpdate>({
    mutationFn: async (params) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.put<CloudZeroInitResponse>("/cloudzero/settings", { accessToken, body: params });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: cloudZeroSettingsKeys.all });
    },
  });
};

export const useCloudZeroDeleteSettings = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<CloudZeroInitResponse, Error, void>({
    mutationFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.delete<CloudZeroInitResponse>("/cloudzero/delete", { accessToken });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: cloudZeroSettingsKeys.all });
    },
  });
};
