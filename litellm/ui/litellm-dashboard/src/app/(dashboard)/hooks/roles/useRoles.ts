import { useRef } from "react";
import { useMutation, useQuery, useQueryClient, type QueryKey } from "@tanstack/react-query";
import { z } from "zod";

import i18n from "@/i18n/i18n";
import { backgroundFetchClient, fetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import type { AssignedRole, Role, RoleFields, RoleList } from "@/app/(dashboard)/hooks/roles/types";
import type { components } from "@/lib/http/schema";
import { toast } from "@/lib/toast";

import { createQueryKeys } from "../common/queryKeysFactory";

interface UserRoleVariables {
  readonly userId: string;
  readonly roleId: string;
}

const roleKeys = createQueryKeys("roles");
const userRoleKeys = createQueryKeys("userRoles");

// A save sends the version back, so a custom role without one is refused here.
const toRole = ({ built_in, version, ...role }: components["schemas"]["RoleResponse"]): Role => {
  if (built_in) return { ...role, version, built_in };
  if (typeof version !== "number") throw new Error(`Role ${role.role_id} has no version`);
  return { ...role, version, built_in };
};

const fetchRoles = async (): Promise<RoleList> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/roles");
  return { permissions: data?.permissions ?? [], roles: (data?.roles ?? []).map(toRole) };
};

export const useRoles = () => useQuery({ queryKey: roleKeys.lists(), queryFn: fetchRoles });

interface SaveRoleVariables {
  readonly fields: RoleFields;
  readonly editing?: { readonly roleId: string; readonly version: number };
}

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

const problemSchema = z.object({ type: z.string() });

export const isProblem = (error: unknown, slug: string): boolean => {
  if (!(error instanceof ApiError)) return false;
  const problem = problemSchema.safeParse(error.body);
  return problem.success && problem.data.type.endsWith(slug);
};

// The server names a role that is gone by its id, which means nothing to the reader.
const inPlainWords = (error: unknown) => {
  throw isProblem(error, "role-not-found") ? new Error(i18n.t("users.roles.gone")) : error;
};

interface RolesChange<TVariables> {
  readonly mutationFn: (variables: TVariables) => Promise<void>;
  readonly reread: (variables: TVariables) => readonly QueryKey[];
  readonly onError?: (error: Error) => void;
}

// A change whose reply was lost may have happened, so what it touches is read again however it ended.
// A failure is shown at once, since that read can take several retries.
const useRolesChange = <TVariables>({ mutationFn, reread, onError }: RolesChange<TVariables>) => {
  const queryClient = useQueryClient();
  // `isPending` reaches the screen a render late, so a second click in that gap is dropped here.
  const sending = useRef(false);
  const mutation = useMutation({
    mutationFn: (variables: TVariables) => mutationFn(variables).catch(inPlainWords),
    onError,
    onSettled: async (_, error, variables) => {
      const reading = Promise.all(reread(variables).map((queryKey) => queryClient.invalidateQueries({ queryKey })));
      if (error === null) await reading;
      sending.current = false;
    },
  });
  const mutate: typeof mutation.mutate = (variables, options) => {
    if (sending.current) return;
    sending.current = true;
    mutation.mutate(variables, options);
  };
  return { ...mutation, mutate };
};

export const useSaveRole = () => useRolesChange({ mutationFn: saveRole, reread: () => [roleKeys.all] });

const deleteRole = async (roleId: string): Promise<void> => {
  await fetchClient.DELETE("/management/v1/roles/{role_id}", { params: { path: { role_id: roleId } } });
};

export const useDeleteRole = () =>
  useRolesChange({
    mutationFn: deleteRole,
    reread: () => [roleKeys.all],
    onError: (error) => {
      if (isProblem(error, "role-in-use"))
        toast.error(i18n.t("users.roles.toasts.notDeleted"), { description: error.message });
      else toast.fromError(error);
    },
  });

// The browser resolves "." and ".." in a path, which would ask a different route.
const assignmentUserId = (id: string) => {
  if (id === "." || id === "..") throw new Error(i18n.t("users.userInfo.roles.unsupportedId"));
  return id;
};

const fetchUserRoles = async (userId: string): Promise<readonly AssignedRole[]> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/users/{user_id}/roles", {
    params: { path: { user_id: assignmentUserId(userId) } },
  });
  return data?.roles ?? [];
};

export const useUserRoles = (userId: string) =>
  useQuery({ queryKey: userRoleKeys.detail(userId), queryFn: () => fetchUserRoles(userId) });

const assignRole = async ({ userId, roleId }: UserRoleVariables): Promise<void> => {
  await fetchClient.PUT("/management/v1/users/{user_id}/roles/{role_id}", {
    params: { path: { user_id: assignmentUserId(userId), role_id: roleId } },
  });
};

const unassignRole = async ({ userId, roleId }: UserRoleVariables): Promise<void> => {
  await fetchClient.DELETE("/management/v1/users/{user_id}/roles/{role_id}", {
    params: { path: { user_id: assignmentUserId(userId), role_id: roleId } },
  });
};

// The list of roles is read again too, since a refusal can mean one was renamed or deleted.
const useUserRoleChange = (mutationFn: (variables: UserRoleVariables) => Promise<void>) =>
  useRolesChange({
    mutationFn,
    reread: ({ userId }: UserRoleVariables) => [userRoleKeys.detail(userId), roleKeys.all],
    onError: (error) => toast.fromError(error),
  });

export const useAssignRole = () => useUserRoleChange(assignRole);
export const useUnassignRole = () => useUserRoleChange(unassignRole);
