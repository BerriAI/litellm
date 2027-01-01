import { useMutation, UseMutationResult, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "../useAuthorized";
import { proxyConfigKeys } from "../proxyConfig/useProxyConfig";

export interface StoreRequestInSpendLogsParams {
  store_prompts_in_spend_logs: boolean;
  maximum_spend_logs_retention_period?: string;
  maximum_spend_logs_cleanup_batch_size?: number;
  maximum_spend_logs_cleanup_max_batches?: number;
  maximum_spend_logs_cleanup_run_budget?: string;
  maximum_spend_logs_cleanup_batch_timeout?: string;
}

export interface StoreRequestInSpendLogsResponse {
  message: string;
}

export const useStoreRequestInSpendLogs = (): UseMutationResult<
  StoreRequestInSpendLogsResponse,
  Error,
  StoreRequestInSpendLogsParams
> => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<StoreRequestInSpendLogsResponse, Error, StoreRequestInSpendLogsParams>({
    mutationFn: async (params: StoreRequestInSpendLogsParams) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      const { store_prompts_in_spend_logs, ...optionalSettings } = params;
      return await apiClient.post<StoreRequestInSpendLogsResponse>("/config/update", {
        accessToken,
        body: {
          general_settings: {
            store_prompts_in_spend_logs,
            ...optionalSettings,
          },
        },
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: proxyConfigKeys.all });
    },
  });
};
