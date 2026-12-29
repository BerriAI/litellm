import type { BulkAddMembersFormValues } from "./schema";

export const mapBulkAddMembersInput = (
  teamId: string,
  emails: readonly string[],
  values: BulkAddMembersFormValues,
  onProgress: (processed: number) => void,
) => ({
  teamId,
  emails,
  role: values.role,
  budget: values.budget,
  onProgress,
});
