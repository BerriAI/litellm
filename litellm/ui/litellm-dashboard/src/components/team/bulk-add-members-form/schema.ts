import type { TFunction } from "i18next";
import { z } from "zod";
import { BULK_ADD_MEMBERS_LIMIT, isValidMemberBudget, parseMemberList } from "../bulkAddTeamMembers";

export const bulkAddMembersSchema = z.object({
  text: z.string(),
  role: z.enum(["user", "admin"]),
  budget: z.string().refine(isValidMemberBudget),
});

export const buildBulkAddMembersSchema = (existingEmails: readonly string[], t: TFunction) =>
  z.object({
    text: z.string().superRefine((value, ctx) => {
      const { emails } = parseMemberList(value, existingEmails);
      if (emails.length === 0) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: t("teams.bulkAddMembers.fields.emails.required"),
        });
        return;
      }
      if (emails.length > BULK_ADD_MEMBERS_LIMIT) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: t("teams.bulkAddMembers.overLimit", { limit: BULK_ADD_MEMBERS_LIMIT }),
        });
      }
    }),
    role: z.enum(["user", "admin"]),
    budget: z.string().refine(isValidMemberBudget, {
      message: t("teams.bulkAddMembers.fields.budget.invalid"),
    }),
  });

export type BulkAddMembersFormValues = z.input<typeof bulkAddMembersSchema>;

export const emptyBulkAddMembersForm: BulkAddMembersFormValues = {
  text: "",
  role: "user",
  budget: "",
};
