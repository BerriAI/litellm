import { useMutation, useQueryClient } from "@tanstack/react-query";
import { invalidateKeyQueries } from "@/app/(dashboard)/hooks/keys/useKeys";
import { fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type BulkGenerateTeamKeysRequest = components["schemas"]["BulkGenerateTeamKeysRequest"];
export type BulkGenerateTeamKeysResponse = components["schemas"]["BulkGenerateTeamKeysResponse"];

export const bulkGenerateTeamKeys = async (
  body: BulkGenerateTeamKeysRequest,
): Promise<BulkGenerateTeamKeysResponse> => {
  const { data } = await fetchClient.POST("/team/key/bulk_generate", { body });
  if (data === undefined) throw new Error("The proxy returned no result for /team/key/bulk_generate");
  return data;
};

export const useBulkGenerateTeamKeys = () => {
  const queryClient = useQueryClient();
  return useMutation<BulkGenerateTeamKeysResponse, Error, BulkGenerateTeamKeysRequest>({
    mutationFn: bulkGenerateTeamKeys,
    onSettled: () => invalidateKeyQueries(queryClient),
  });
};
