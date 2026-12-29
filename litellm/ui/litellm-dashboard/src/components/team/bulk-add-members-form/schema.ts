import { z } from "zod";
import { isValidMemberBudget } from "../bulkAddTeamMembers";

export const bulkAddMembersSchema = z.object({
  text: z.string(),
  role: z.enum(["user", "admin"]),
  budget: z.string().refine(isValidMemberBudget),
});

export type BulkAddMembersFormValues = z.input<typeof bulkAddMembersSchema>;

export const emptyBulkAddMembersForm: BulkAddMembersFormValues = {
  text: "",
  role: "user",
  budget: "",
};
