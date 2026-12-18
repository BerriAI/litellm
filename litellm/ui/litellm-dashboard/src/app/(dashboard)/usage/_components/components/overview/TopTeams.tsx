"use client";

import { useTranslation } from "react-i18next";
import type { ReactNode } from "react";
import { ArrowUpRight, UsersRound } from "lucide-react";
import type { DailyActivityRequest } from "@/components/UsagePage/dailyActivityApi";
import { Button } from "@/components/ui/button";
import { useAggregatedDailyActivity } from "../../hooks/useAggregatedDailyActivity";
import { ENTITY_API } from "../EntityUsage/entityFetchFns";
import { ChartSkeleton, Panel } from "./Primitives";
import { topTeamsData } from "./topTeamsData";

export default function TopTeams({
  request,
  onOpen,
}: {
  request: DailyActivityRequest;
  onOpen: (teamId?: string) => void;
}) {
  const { t } = useTranslation();
  const { data, loading, failed, reload } = useAggregatedDailyActivity({
    fetch: (signal) => ENTITY_API.team.aggregated({ ...request, includeEntityBreakdown: true, signal }),
    enabled: true,
    deps: [request.accessToken, request.startTime, request.endTime],
  });
  const teams = topTeamsData(data);
  return (
    <Panel
      icon={UsersRound}
      title={t("usage.topTeams.title")}
      action={
        <Button variant="ghost" size="sm" onClick={() => onOpen()} aria-label={t("usage.topTeams.viewAll")}>
          {t("usage.overview.viewAll")}
          <ArrowUpRight className="size-3.5" />
        </Button>
      }
    >
      <TopTeamsBody loading={loading} failed={failed} empty={teams.length === 0} onRetry={reload}>
        <ol className="divide-y">
          {teams.map((team) => (
            <li key={team.id}>
              <button
                type="button"
                onClick={() => onOpen(team.id)}
                className="grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-3 rounded-md py-3 text-left hover:bg-muted/50 focus-visible:outline-2 focus-visible:outline-ring"
              >
                <span className="min-w-0 truncate text-sm" title={team.label}>
                  {team.label}
                </span>
                <span className="text-right text-sm tabular-nums">
                  {t("format.usd", { val: team.spend })}
                  <span className="block text-xs text-muted-foreground">
                    {t("usage.overview.requestCount", {
                      count: team.requests,
                      total: t("format.number", { val: team.requests }),
                    })}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ol>
      </TopTeamsBody>
    </Panel>
  );
}

function TopTeamsBody({
  loading,
  failed,
  empty,
  onRetry,
  children,
}: {
  loading: boolean;
  failed: boolean;
  empty: boolean;
  onRetry: () => void;
  children: ReactNode;
}) {
  const { t } = useTranslation();
  if (loading)
    return (
      <div role="status" aria-label={t("usage.topTeams.loading")}>
        <ChartSkeleton className="h-32" />
      </div>
    );
  if (failed)
    return (
      <p role="alert" className="py-6 text-center text-sm text-muted-foreground">
        {t("usage.topTeams.failed")}{" "}
        <button type="button" onClick={onRetry} className="underline">
          {t("usage.topUsers.retry")}
        </button>
      </p>
    );
  if (empty) return <p className="py-6 text-center text-sm text-muted-foreground">{t("usage.topTeams.empty")}</p>;
  return children;
}
