import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { passThroughItem } from "@/components/PassThroughSettings/PassThroughSettings";
import { createQueryKeys } from "../common/queryKeysFactory";

export const passThroughKeys = createQueryKeys("passThroughEndpoints");

export interface PassThroughGuardrailSettings {
  request_fields?: string[];
  response_fields?: string[];
}

export interface CreatePassThroughEndpointRequest {
  path: string;
  target: string;
  methods?: string[];
  include_subpath: boolean;
  headers: Record<string, string>;
  default_query_params?: Record<string, string>;
  auth: boolean;
  timeout?: string | number;
  cost_per_request?: string | number;
  display_name?: string;
  show_in_model_hub?: boolean;
  guardrails?: Record<string, PassThroughGuardrailSettings | null>;
}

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
