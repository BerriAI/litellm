import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { passThroughItem } from "@/components/PassThroughSettings/PassThroughSettings";
import type { components } from "@/lib/http/schema";
import { createQueryKeys } from "../common/queryKeysFactory";

export const passThroughKeys = createQueryKeys("passThroughEndpoints");

type PassThroughGenericEndpoint = components["schemas"]["PassThroughGenericEndpoint"];

export type CreatePassThroughEndpointRequest = Pick<PassThroughGenericEndpoint, "path" | "target"> &
  Partial<Omit<PassThroughGenericEndpoint, "path" | "target" | "is_from_config" | "timeout" | "cost_per_request">> & {
    timeout?: PassThroughGenericEndpoint["timeout"] | string;
    cost_per_request?: PassThroughGenericEndpoint["cost_per_request"] | string;
  };

export interface CreatePassThroughEndpointResponse {
  endpoints: passThroughItem[];
}

export const useCreatePassThroughEndpoint = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<CreatePassThroughEndpointResponse, Error, CreatePassThroughEndpointRequest>({
    mutationFn: async (body) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<CreatePassThroughEndpointResponse>("/config/pass_through_endpoint", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: passThroughKeys.all });
    },
  });
};
