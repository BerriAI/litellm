import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components, operations } from "@/lib/http/schema";
import { modelKeys } from "./useModels";

type SchemaPatchModelRequest = components["schemas"]["PatchModelRequest"];

export type PatchModelRequest = Omit<
  SchemaPatchModelRequest,
  "litellm_params" | "litellm_params_to_remove" | "model_info"
> & {
  litellm_params?: Partial<NonNullable<SchemaPatchModelRequest["litellm_params"]>> | null;
  litellm_params_to_remove?: SchemaPatchModelRequest["litellm_params_to_remove"];
  model_info?: Partial<NonNullable<SchemaPatchModelRequest["model_info"]>> | null;
};

export type PatchModelResponse =
  operations["patch_model_model__model_id__update_patch"]["responses"][200]["content"]["application/json"];

export interface PatchModelVariables {
  modelId: string;
  body: PatchModelRequest;
}

export const usePatchModel = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<PatchModelResponse, Error, PatchModelVariables>({
    mutationFn: async ({ modelId, body }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.patch<PatchModelResponse>(`/model/${encodeURIComponent(modelId)}/update`, {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: modelKeys.all });
    },
  });
};
