import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import { modelKeys } from "./useModels";

export interface PatchModelVariables {
  modelId: string;
  body: Record<string, unknown>;
}

export const usePatchModel = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<unknown, Error, PatchModelVariables>({
    mutationFn: async ({ modelId, body }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.patch(`/model/${encodeURIComponent(modelId)}/update`, {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: modelKeys.all });
    },
  });
};
