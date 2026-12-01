import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { $api } from "@/lib/http/api";
import { proxyAdminTierRoles } from "@/utils/roles";
import type { CaptureRateQuery } from "./captureRate";

export const useSpendCaptureRate = (query: CaptureRateQuery | null) => {
  const { accessToken, userRole } = useAuthorized();
  return $api.useQuery(
    "get",
    "/spend/capture_rate",
    { params: { query: { provider: "openai" as const, start_date: "", end_date: "", ...query } } },
    { enabled: Boolean(accessToken) && proxyAdminTierRoles.includes(userRole || "") && query !== null, retry: false },
  );
};
