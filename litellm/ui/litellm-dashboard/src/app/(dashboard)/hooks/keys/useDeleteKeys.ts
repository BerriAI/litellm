import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { components } from "@/lib/http/schema";
import { invalidateKeyQueries } from "./useKeys";

export type DeleteKeysParams = components["schemas"]["KeyRequest"];

export const useDeleteKeys = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<void, Error, DeleteKeysParams>({
    mutationFn: async (params) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      await apiClient.post<void>("/key/delete", {
        accessToken,
        body: params,
      });
    },
    retry: false,
    onSettled: () => invalidateKeyQueries(queryClient),
  });
};
