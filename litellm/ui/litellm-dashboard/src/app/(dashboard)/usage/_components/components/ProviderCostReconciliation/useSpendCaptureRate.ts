import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { $api } from "@/lib/http/api";
import { proxyAdminTierRoles } from "@/utils/roles";
import type { CaptureRateProvider, CaptureRateQuery } from "./captureRate";

export const useSpendCaptureRate = (
  provider: CaptureRateProvider,
  query: Omit<CaptureRateQuery, "provider"> | null,
) => {
  const { accessToken, userRole } = useAuthorized();
  return $api.useQuery(
    "get",
    "/spend/capture_rate",
    { params: { query: { start_date: "", end_date: "", ...query, provider } } },
    { enabled: Boolean(accessToken) && proxyAdminTierRoles.includes(userRole || "") && query !== null, retry: false },
  );
};
