import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { components } from "@/lib/http/schema";
import { AccessGroupResponse, accessGroupKeys } from "./useAccessGroups";

export type AccessGroupUpdateParams = components["schemas"]["AccessGroupUpdateRequest"];

export interface EditAccessGroupVariables {
  accessGroupId: string;
  params: AccessGroupUpdateParams;
}

export const useEditAccessGroup = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<AccessGroupResponse, Error, EditAccessGroupVariables>({
    mutationFn: async ({ accessGroupId, params }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.put<AccessGroupResponse>(`/v1/access_group/${encodeURIComponent(accessGroupId)}`, {
        accessToken,
        body: params,
      });
    },
    onSuccess: (_data, { accessGroupId }) => {
      queryClient.invalidateQueries({ queryKey: accessGroupKeys.all });
      queryClient.invalidateQueries({
        queryKey: accessGroupKeys.detail(accessGroupId),
      });
    },
  });
};
