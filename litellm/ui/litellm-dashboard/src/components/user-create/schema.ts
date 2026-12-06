import { budgetWindowFields } from "@/components/key_team_helpers/budgetWindowFields";
import { z } from "zod";

const createUserFields = {
  budget_limits: budgetWindowFields.optional(),
  supply_user_id: z.boolean(),
  user_id: z.string().optional(),
  user_email: z.string().optional(),
  user_role: z.string(),
  team_id: z.string().nullish(),
  organization_ids: z.array(z.string()).optional(),
  metadata: z.string().optional(),
  send_invite_email: z.boolean(),
  models: z.array(z.string()).optional(),
};

const createUserObject = z.object(createUserFields);

export type CreateUserFormValues = z.input<typeof createUserObject>;

export const createUserSchema = z.custom<CreateUserFormValues>((values) => createUserObject.safeParse(values).success);
