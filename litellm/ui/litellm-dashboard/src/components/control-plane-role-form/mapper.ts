import type { ControlPlaneRoleFormValues } from "./schema";

const splitList = (value: string) =>
  value
    .trim()
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);

export const mapControlPlaneRoleInput = (values: ControlPlaneRoleFormValues) => ({
  scopes: splitList(values.scopes),
  inherits: splitList(values.inherits),
});
