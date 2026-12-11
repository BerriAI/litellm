import { useQuery, type UseQueryOptions } from "@tanstack/react-query";
import { useCallback } from "react";

import { listChangeRequestsCall, type ChangeRequest, type ChangeRequestStatus } from "@/components/networking";
import { createQueryKeys } from "../common/queryKeysFactory";

const changeRequestKeys = createQueryKeys("changeRequests");

export const useChangeRequests = (accessToken: string | null, enabled: boolean, status?: ChangeRequestStatus) => {
  const filters = { accessToken: accessToken ?? "", status: status ?? "" };
  const options: UseQueryOptions<ChangeRequest[] | null> = {
    queryKey: changeRequestKeys.list({ filters }),
    queryFn: async () => await listChangeRequestsCall(accessToken!, status),
    enabled: Boolean(accessToken) && enabled,
    retry: false,
  };
  const { data, isError, refetch } = useQuery(options);
  const reload = useCallback(() => {
    if (enabled && accessToken) void refetch();
  }, [accessToken, enabled, refetch]);
  return { proposals: enabled && accessToken && !isError ? data ?? null : null, reload };
};
