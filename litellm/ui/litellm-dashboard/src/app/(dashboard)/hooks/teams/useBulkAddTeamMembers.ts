import { useMutation } from "@tanstack/react-query";
import i18n from "@/i18n/i18n";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import {
  buildBulkAddMembersRequest,
  BULK_ADD_MEMBERS_CHUNK_SIZE,
  chunkEmails,
  describeAddedMembers,
  type AddedOutcome,
  type MemberRole,
} from "@/components/team/bulkAddTeamMembers";
import { fetchClient } from "@/lib/http/api";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import type { components } from "@/lib/http/schema";

export type TeamMemberAddRequest = components["schemas"]["TeamMemberAddRequest"];
export type TeamAddMemberResponse = components["schemas"]["TeamAddMemberResponse"];

export type BulkAddMembersInput = Readonly<{
  teamId: string;
  emails: readonly string[];
  role: MemberRole;
  budget: string;
  onProgress: (processed: number) => void;
}>;

export const bulkAddTeamMembers = async (body: TeamMemberAddRequest): Promise<TeamAddMemberResponse> => {
  const { data } = await fetchClient.POST("/team/member_add", { body });
  if (data === undefined) throw new Error("The proxy returned no result for /team/member_add");
  return data;
};

const addChunk = (input: BulkAddMembersInput, chunk: readonly string[]): Promise<AddedOutcome[]> =>
  bulkAddTeamMembers(buildBulkAddMembersRequest(input.teamId, chunk, input.role, input.budget)).then(
    (response) => describeAddedMembers(chunk, response.updated_users),
    (error: unknown) => chunk.map((email) => ({ email, status: "failed", error: parseErrorMessage(error) })),
  );

const addChunksInOrder = async (
  input: BulkAddMembersInput,
  chunks: readonly (readonly string[])[],
  done: readonly AddedOutcome[],
  isSameSession: () => boolean,
): Promise<AddedOutcome[]> => {
  if (chunks.length === 0) return [...done];
  if (!isSameSession()) {
    const error = i18n.t("controlPlane.dataplaneChanged");
    return [...done, ...chunks.flat().map((email) => ({ email, status: "failed" as const, error }))];
  }
  const outcomes = [...done, ...(await addChunk(input, chunks[0]))];
  input.onProgress(outcomes.length);
  return addChunksInOrder(input, chunks.slice(1), outcomes, isSameSession);
};

export const bulkAddTeamMembersInChunks = (input: BulkAddMembersInput): Promise<AddedOutcome[]> =>
  addChunksInOrder(input, chunkEmails(input.emails, BULK_ADD_MEMBERS_CHUNK_SIZE), [], captureProxySession());

export const useBulkAddTeamMembers = () =>
  useMutation<AddedOutcome[], Error, BulkAddMembersInput>({ mutationFn: bulkAddTeamMembersInChunks });
