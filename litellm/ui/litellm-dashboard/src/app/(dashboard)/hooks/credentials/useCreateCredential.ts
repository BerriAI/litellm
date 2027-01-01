import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import type { components } from "@/lib/http/schema";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { credentialsKeys } from "./useCredentials";

export type CreateCredentialRequest = components["schemas"]["CreateCredentialItem"];

export const useCreateCredential = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<components["schemas"]["CredentialItem"], Error, CreateCredentialRequest>({
    mutationFn: async (body: CreateCredentialRequest) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<components["schemas"]["CredentialItem"]>("/credentials", {
        accessToken,
        body,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: credentialsKeys.all });
    },
  });
};
