import type { components } from "@/lib/http/schema";

type Schemas = components["schemas"];

export type PermissionOption = Schemas["PermissionResponse"];
export type RoleFields = Schemas["CreateRoleRequest"];
export type AssignedRole = Schemas["AssignedRoleResponse"];

// The schema cannot say that only a custom role carries a version, which a save has to send back.
export type CustomRole = Schemas["RoleResponse"] & { built_in: false; version: number };
export type Role = (Schemas["RoleResponse"] & { built_in: true }) | CustomRole;

export interface RoleList {
  roles: Role[];
  permissions: PermissionOption[];
}
