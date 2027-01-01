import { apiClient } from "@/components/networking";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import {
  type UpdateUserBannerResponse,
  type UserBanner,
  type UserBannerUpdate,
  userBannerKeys,
} from "./useUserBanner";

export const useUpdateUserBanner = (accessToken: string | null) => {
  const queryClient = useQueryClient();

  return useMutation<UserBanner, Error, UserBannerUpdate>({
    mutationFn: async (banner: UserBannerUpdate) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      const data = await apiClient.patch<UpdateUserBannerResponse>("/update/user_banner", {
        accessToken,
        body: banner,
      });
      return data.banner;
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: userBannerKeys.all });
    },
  });
};
