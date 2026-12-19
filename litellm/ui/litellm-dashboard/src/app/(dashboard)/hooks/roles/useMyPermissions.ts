import { useQuery } from "@tanstack/react-query";

import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { backgroundFetchClient } from "@/lib/http/api";
import { NO_PERMISSIONS, type Permissions } from "@/utils/permissions";

import { createQueryKeys } from "../common/queryKeysFactory";
import useAuthorized from "../useAuthorized";

export const myPermissionsKeys = createQueryKeys("myPermissions");

interface MyPermissions {
  readonly permissions: Permissions;
  readonly isError: boolean;
}

const fetchMyPermissions = async (): Promise<Permissions> => {
  const { data } = await backgroundFetchClient.GET("/management/v1/users/me/permissions");
  return data?.permissions ?? NO_PERMISSIONS;
};

export const useMyPermissions = (): MyPermissions => {
  const { accessToken, userId } = useAuthorized();
  const controlPlane = useControlPlane();
  const { data, isError } = useQuery({
    queryKey: myPermissionsKeys.detail(userId ?? ""),
    queryFn: fetchMyPermissions,
    enabled: Boolean(accessToken) && !controlPlane,
  });
  return { permissions: data ?? NO_PERMISSIONS, isError };
};
