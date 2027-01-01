import { useMutation, useQueryClient, UseMutationResult } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import { proxyConfigKeys } from "../proxyConfig/useProxyConfig";
import useAuthorized from "../useAuthorized";

export type StoreModelInDBValue = boolean | string;

export interface StoreModelInDBParams {
  store_model_in_db: StoreModelInDBValue;
}

export interface StoreModelInDBResponse {
  message: string;
}

type ConfigFieldUpdate = components["schemas"]["ConfigFieldUpdate"];

export const useStoreModelInDB = (): UseMutationResult<StoreModelInDBResponse, Error, StoreModelInDBParams> => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<StoreModelInDBResponse, Error, StoreModelInDBParams>({
    mutationFn: async (params: StoreModelInDBParams) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      const body: ConfigFieldUpdate = {
        field_name: "store_model_in_db",
        field_value: params.store_model_in_db,
        config_type: "general_settings",
      };
      return apiClient.post<StoreModelInDBResponse>("/config/field/update", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: proxyConfigKeys.all });
    },
  });
};
