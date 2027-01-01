import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { useQuery, UseQueryOptions } from "@tanstack/react-query";
import { createQueryKeys } from "../common/queryKeysFactory";

export type UserBanner = components["schemas"]["UserBanner"];
export type UserBannerUpdate = components["schemas"]["UserBannerUpdate"];
export type UserBannerSeverity = UserBanner["severity"];
export type UpdateUserBannerResponse = components["schemas"]["UpdateUserBannerResponse"];

export const userBannerKeys = createQueryKeys("userBanner");

export const useUserBanner = (accessToken: string | null) => {
  const queryOptions: UseQueryOptions<UserBanner> = {
    queryKey: userBannerKeys.list({}),
    queryFn: async () => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return await apiClient.get<UserBanner>("/get/user_banner", { accessToken });
    },
    enabled: Boolean(accessToken),
    staleTime: 60 * 1000,
    gcTime: 5 * 60 * 1000,
  };
  return useQuery<UserBanner>(queryOptions);
};
