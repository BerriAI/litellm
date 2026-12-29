import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { passThroughItem } from "@/components/PassThroughSettings/PassThroughSettings";
import { createQueryKeys } from "../common/queryKeysFactory";

export const passThroughKeys = createQueryKeys("passThroughEndpoints");

export interface CreatePassThroughEndpointResponse {
  endpoints: passThroughItem[];
}

export const useCreatePassThroughEndpoint = (accessToken: string) => {
  const queryClient = useQueryClient();

  return useMutation<CreatePassThroughEndpointResponse, Error, Record<string, unknown>>({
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
