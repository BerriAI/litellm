import { useQuery, type UseQueryOptions } from "@tanstack/react-query";
import { useCallback } from "react";

import { listChangeRequestsCall, type ChangeRequest, type ChangeRequestStatus } from "@/components/networking";
import { createQueryKeys } from "../common/queryKeysFactory";

const changeRequestKeys = createQueryKeys("changeRequests");

export const useChangeRequests = (
  accessToken: string | null,
  enabled: boolean,
  status?: ChangeRequestStatus,
  mine = false,
) => {
  const filters = { accessToken: accessToken ?? "", status: status ?? "", mine };
  const options: UseQueryOptions<ChangeRequest[] | null> = {
    queryKey: changeRequestKeys.list({ filters }),
    queryFn: async () => await listChangeRequestsCall(accessToken!, status, mine),
    enabled: Boolean(accessToken) && enabled,
    retry: false,
  };
  const { data, isError, refetch } = useQuery(options);
  const reload = useCallback(() => {
    if (enabled && accessToken) void refetch();
  }, [accessToken, enabled, refetch]);
  const active = enabled && Boolean(accessToken);
  return { proposals: active && !isError ? data ?? null : null, failed: active && isError, reload };
};
