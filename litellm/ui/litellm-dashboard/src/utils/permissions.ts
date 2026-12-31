import type { components } from "@/lib/http/schema";

export type PermissionName = components["schemas"]["Permission"];

export type Permissions = readonly string[];

export const NO_PERMISSIONS: Permissions = [];

export const hasPermission = (permissions: Permissions, name: PermissionName): boolean => permissions.includes(name);
