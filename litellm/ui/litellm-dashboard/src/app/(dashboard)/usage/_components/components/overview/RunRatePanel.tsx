import { useQuery } from "@tanstack/react-query";
import { Activity } from "lucide-react";
import { useTranslation } from "react-i18next";

import { gatewayDailyActivityCall } from "@/components/networking";
import { getRequestBaseUrl } from "@/lib/http/runtime";
import type { GatewayActivity } from "../gatewayActivity";
import { Panel, Stat } from "./Primitives";
import { projectRunRate, RUN_RATE_DAYS, runRateWindow } from "./runRate";

export default function RunRatePanel({ accessToken }: { accessToken: string }) {
  const { t } = useTranslation();
  const { start, end } = runRateWindow(new Date());
  const activity = useQuery({
    queryKey: ["usageRunRate", getRequestBaseUrl(), accessToken, start, end],
    queryFn: (): Promise<GatewayActivity> => gatewayDailyActivityCall(accessToken, start, end, true),
    retry: false,
  });
  const projection = activity.isSuccess
    ? projectRunRate(activity.data.by_date, { start, end }, activity.data.has_prior_activity)
    : null;

  return (
    <Panel icon={Activity} title={t("usage.runRate.title")}>
      <p className="mb-3 text-xs text-muted-foreground">{t("usage.runRate.description")}</p>
      {activity.isError && <p className="text-xs text-muted-foreground">{t("usage.runRate.unavailable")}</p>}
      {activity.isSuccess && !projection && <p className="text-xs text-muted-foreground">{t("usage.runRate.empty")}</p>}
      {(activity.isPending || projection) && (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <Stat
              label={t("usage.runRate.total")}
              value={projection && t("format.number", { val: projection.total })}
              pending={activity.isPending}
            />
            <Stat
              label={t("usage.runRate.daily")}
              value={projection && t("format.number", { val: projection.dailyAverage, maximumFractionDigits: 2 })}
              pending={activity.isPending}
            />
            <Stat
              label={t("usage.runRate.annual")}
              value={projection && t("format.number", { val: projection.annualRequests })}
              pending={activity.isPending}
            />
          </div>
          {projection && projection.days < RUN_RATE_DAYS && (
            <>
              <div aria-hidden="true" className="mt-3 h-1 overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full rounded-full bg-[#2b3fd6]"
                  style={{ width: `${(projection.days / RUN_RATE_DAYS) * 100}%` }}
                />
              </div>
              <p className="mt-2 text-xs text-muted-foreground">
                {t("usage.runRate.partial", { count: projection.days, window: RUN_RATE_DAYS })}
              </p>
            </>
          )}
        </>
      )}
    </Panel>
  );
}
