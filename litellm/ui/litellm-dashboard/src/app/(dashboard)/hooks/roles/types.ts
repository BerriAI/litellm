import type { components } from "@/lib/http/schema";

type Schemas = components["schemas"];

export type PermissionOption = Schemas["PermissionResponse"];
export type RoleFields = Schemas["CreateRoleRequest"];
export type AssignedRole = Schemas["AssignedRoleResponse"];

export type Role = Schemas["RoleResponse"];
export type RoleTemplate = Schemas["RoleTemplateResponse"];
export type RoleList = Schemas["RolesResponse"];
