import { useMutation } from "@tanstack/react-query";
import { fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";

export type TeamMemberAddRequest = components["schemas"]["TeamMemberAddRequest"];
export type TeamAddMemberResponse = components["schemas"]["TeamAddMemberResponse"];

export const bulkAddTeamMembers = async (body: TeamMemberAddRequest): Promise<TeamAddMemberResponse> => {
  const { data } = await fetchClient.POST("/team/member_add", { body });
  if (data === undefined) throw new Error("The proxy returned no result for /team/member_add");
  return data;
};

export const useBulkAddTeamMembers = () =>
  useMutation<TeamAddMemberResponse, Error, TeamMemberAddRequest>({ mutationFn: bulkAddTeamMembers });
