import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { components } from "@/lib/http/schema";
import { ProjectResponse, projectKeys } from "./useProjects";

export type ProjectUpdateParams = Omit<components["schemas"]["UpdateProjectRequest"], "project_id">;

export const useUpdateProject = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<ProjectResponse, Error, { projectId: string; params: ProjectUpdateParams }>({
    mutationFn: async ({ projectId, params }) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<ProjectResponse>("/project/update", {
        accessToken,
        body: { project_id: projectId, ...params },
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: projectKeys.all });
    },
  });
};
