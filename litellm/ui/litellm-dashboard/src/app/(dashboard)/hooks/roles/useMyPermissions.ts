import { useQuery } from "@tanstack/react-query";

import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { backgroundFetchClient } from "@/lib/http/api";
import { ApiError } from "@/lib/http/client";
import { NO_PERMISSIONS, type Permissions } from "@/utils/permissions";

import { createQueryKeys } from "../common/queryKeysFactory";
import useAuthorized from "../useAuthorized";

const myPermissionsKeys = createQueryKeys("myPermissions");

interface MyPermissions {
  readonly permissions: Permissions;
  readonly isError: boolean;
  readonly isUnsupported: boolean;
}

// `null` is a proxy older than this dashboard: it has no such route, so nobody on it holds a role.
const fetchMyPermissions = async (): Promise<Permissions | null> => {
  try {
    const { data } = await backgroundFetchClient.GET("/management/v1/users/me/permissions");
    return data?.permissions ?? NO_PERMISSIONS;
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return null;
    throw error;
  }
};

export const useMyPermissions = (): MyPermissions => {
  const { accessToken, userId } = useAuthorized();
  const controlPlane = useControlPlane();
  const { data, isError } = useQuery({
    queryKey: myPermissionsKeys.detail(userId ?? ""),
    queryFn: fetchMyPermissions,
    enabled: Boolean(accessToken) && !controlPlane,
  });
  return { permissions: data ?? NO_PERMISSIONS, isError, isUnsupported: data === null };
};
