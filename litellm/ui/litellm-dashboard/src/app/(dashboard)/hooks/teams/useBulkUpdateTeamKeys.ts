import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { invalidateKeyQueries } from "@/app/(dashboard)/hooks/keys/useKeys";
import type { components } from "@/lib/http/schema";

type SchemaBulkUpdateTeamKeysRequest = components["schemas"]["BulkUpdateTeamKeysRequest"];

export type BulkUpdateTeamKeysParams = Omit<SchemaBulkUpdateTeamKeysRequest, "all_keys_in_team"> & {
  all_keys_in_team?: boolean;
};
export type BulkUpdateTeamKeysResponse = components["schemas"]["BulkUpdateKeyResponse"];

export const useBulkUpdateTeamKeys = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<BulkUpdateTeamKeysResponse, Error, BulkUpdateTeamKeysParams>({
    mutationFn: async (params) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<BulkUpdateTeamKeysResponse>("/team/key/bulk_update", {
        accessToken,
        body: params,
      });
    },
    retry: false,
    onSettled: () => invalidateKeyQueries(queryClient),
  });
};
