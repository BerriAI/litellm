import { z } from "zod";

const fields = {
  id: z.string(),
  scopes: z.string(),
  inherits: z.string(),
  confirmReplace: z.boolean(),
};

export const controlPlaneRoleSchema = z.object(fields);

export type ControlPlaneRoleFormValues = z.input<typeof controlPlaneRoleSchema>;

export const defaultRoleFormValues = (
  role?: { scopes: readonly string[]; inherits: readonly string[] },
  id?: string,
): ControlPlaneRoleFormValues => ({
  id: id ?? "",
  scopes: role?.inherits.length ? "" : role?.scopes.join(", ") ?? "",
  inherits: role?.inherits.join(", ") ?? "",
  confirmReplace: false,
});
