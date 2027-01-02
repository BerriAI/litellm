import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiClient } from "@/components/networking";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import type { components } from "@/lib/http/schema";
import { ProjectResponse, projectKeys } from "./useProjects";

type SchemaNewProjectRequest = components["schemas"]["NewProjectRequest"];

export type ProjectCreateParams = Pick<SchemaNewProjectRequest, "team_id"> &
  Partial<Omit<SchemaNewProjectRequest, "team_id">>;

export const useCreateProject = () => {
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();

  return useMutation<ProjectResponse, Error, ProjectCreateParams>({
    mutationFn: async (params) => {
      if (!accessToken) {
        throw new Error("Access token is required");
      }
      return apiClient.post<ProjectResponse>("/project/new", {
        accessToken,
        body: params,
      });
    },
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: projectKeys.all });
    },
  });
};
