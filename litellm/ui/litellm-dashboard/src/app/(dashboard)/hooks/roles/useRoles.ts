import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

import { createQueryKeys } from "../common/queryKeysFactory";

export type Role = components["schemas"]["RoleResponse"];
export type PermissionOption = components["schemas"]["PermissionResponse"];
export type AssignedRole = components["schemas"]["AssignedRoleResponse"];
type RoleList = components["schemas"]["RolesResponse"];
type RoleFields = components["schemas"]["CreateRoleRequest"];

export interface SaveRoleVariables {
  readonly fields: RoleFields;
  readonly editing?: { readonly roleId: string; readonly version: number };
}

interface UserRoleVariables {
  readonly userId: string;
  readonly roleId: string;
}

const roleKeys = createQueryKeys("roles");
const userRoleKeys = createQueryKeys("userRoles");

const fetchRoles = async (): Promise<RoleList> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/roles");
  return data ?? { roles: [], permissions: [] };
};

export const useRoles = () => useQuery({ queryKey: roleKeys.lists(), queryFn: fetchRoles });

const saveRole = async ({ fields, editing }: SaveRoleVariables): Promise<void> => {
  if (editing === undefined) {
    await backgroundFetchClient.POST("/management/v1/roles", { body: fields });
    return;
  }
  await backgroundFetchClient.PUT("/management/v1/roles/{role_id}", {
    params: { path: { role_id: editing.roleId } },
    body: { ...fields, version: editing.version },
  });
};

export const useSaveRole = () => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: saveRole,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: roleKeys.all }),
  });
};

const deleteRole = async (roleId: string): Promise<void> => {
  await fetchClient.DELETE("/management/v1/roles/{role_id}", { params: { path: { role_id: roleId } } });
};

export const useDeleteRole = () => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: deleteRole,
    onError: (error) => toast.fromError(error),
    onSuccess: () => queryClient.invalidateQueries({ queryKey: roleKeys.all }),
  });
};

const fetchUserRoles = async (userId: string): Promise<readonly AssignedRole[]> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/users/{user_id}/roles", {
    params: { path: { user_id: userId } },
  });
  return data?.roles ?? [];
};

export const useUserRoles = (userId: string) =>
  useQuery({ queryKey: userRoleKeys.detail(userId), queryFn: () => fetchUserRoles(userId) });

const assignRole = async ({ userId, roleId }: UserRoleVariables): Promise<void> => {
  await fetchClient.PUT("/management/v1/users/{user_id}/roles/{role_id}", {
    params: { path: { user_id: userId, role_id: roleId } },
  });
};

const unassignRole = async ({ userId, roleId }: UserRoleVariables): Promise<void> => {
  await fetchClient.DELETE("/management/v1/users/{user_id}/roles/{role_id}", {
    params: { path: { user_id: userId, role_id: roleId } },
  });
};

export const useAssignRole = () => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: assignRole,
    onError: (error) => toast.fromError(error),
    onSuccess: (_, { userId }) => queryClient.invalidateQueries({ queryKey: userRoleKeys.detail(userId) }),
  });
};

export const useUnassignRole = () => {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: unassignRole,
    onError: (error) => toast.fromError(error),
    onSuccess: (_, { userId }) => queryClient.invalidateQueries({ queryKey: userRoleKeys.detail(userId) }),
  });
};
