"use client";

import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import {
  useActivityDateRange,
  type ActivityDateRange,
} from "@/app/(dashboard)/cost-optimization/_components/useDailyActivityRange";
import { benchmarksWindow } from "@/app/(dashboard)/cost-optimization/_components/useAutoRouterBenchmarks";
import { useAggregatedDailyActivity } from "@/app/(dashboard)/usage/_components/hooks/useAggregatedDailyActivity";
import { getTopModels } from "@/app/(dashboard)/usage/_components/components/EntityUsage/entityUsageAggregations";
import { ActivityMetrics, ModelSection, processActivityData } from "@/components/activity_metrics";
import { dailyActivityAggregatedCall } from "@/components/networking";
import AdvancedDatePicker from "@/components/shared/advanced_date_picker";
import { ChartLoader } from "@/components/shared/chart_loader";
import { ErrorState } from "@/components/shared/ErrorState";
import { hasProxyWideSpendView, spendScopeUserId } from "@/utils/roles";
import { EMPTY_DAILY_ACTIVITY_METADATA, toDailyData, type DailyActivityRequest } from "./dailyActivityApi";
import { keyDetailFromResponse, overallUsageMetrics, reportingKeyId } from "./keyActivityData";
import { matchesWildcard } from "@/lib/wildcard_routes";
import { isAutoRouterDeployment, type AutoRouterParams } from "@/components/add_model/auto_router_strategies";

interface ResourceActivityProps {
  scope: "key" | "team" | "user" | "model" | "model_group";
  id: string;
  activity?: ActivityDateRange;
}

interface ModelActivitySource {
  model_name: string;
  litellm_model_name: string;
  litellm_params?: AutoRouterParams | null;
}

export const modelActivityTarget = (model: ModelActivitySource): Pick<ResourceActivityProps, "scope" | "id"> =>
  isAutoRouterDeployment(model.litellm_params)
    ? { scope: "model_group", id: model.model_name }
    : { scope: "model", id: model.litellm_model_name };

export default function ResourceActivity({ scope, id, activity }: ResourceActivityProps) {
  const { t } = useTranslation();
  const { accessToken, userId, userRole } = useAuthorized();
  const localActivity = useActivityDateRange();
  const { dateValue, onDateChange } = activity ?? localActivity;
  const modelScoped = scope === "model" || scope === "model_group";
  const wildcard = scope === "model" && id.includes("*");
  const entity = scope === "team" ? "team" : "user";
  const entityId = scope === "team" || scope === "user" ? id : spendScopeUserId(userRole, userId);
  const apiKey = scope === "key" ? reportingKeyId(id) : undefined;
  const canView = scope !== "user" || hasProxyWideSpendView(userRole) || id === userId;
  const hasAccess = accessToken && id && canView;
  const scopedToViewer = scope !== "user" && !hasProxyWideSpendView(userRole);
  const request: DailyActivityRequest | null =
    hasAccess && dateValue.from && dateValue.to
      ? {
          accessToken,
          startTime: dateValue.from,
          endTime:
            scope === "team" ? new Date(`${benchmarksWindow(dateValue, new Date()).end_date}T12:00:00`) : dateValue.to,
          entityIds: entityId ? [entityId] : null,
          apiKey,
          apiKeyLimit: 1,
          includeEntityBreakdown: modelScoped ? false : undefined,
          model: scope === "model" && !wildcard ? id : undefined,
          modelGroup: scope === "model_group" ? id : undefined,
          includeCurrentUtcDay: true,
        }
      : null;
  const { data, loading, failed, errorMessage, reload } = useAggregatedDailyActivity({
    fetch: (signal) => dailyActivityAggregatedCall(entity, { ...(request as DailyActivityRequest), signal }),
    enabled: request !== null,
    deps: [accessToken, scope, id, entityId, dateValue.from, dateValue.to],
  });
  const results = useMemo(() => toDailyData(data), [data]);
  const metrics = useMemo(
    () =>
      (apiKey ? keyDetailFromResponse(data, apiKey, []) : undefined) ?? {
        ...overallUsageMetrics(results, data.metadata ?? EMPTY_DAILY_ACTIVITY_METADATA),
        top_models:
          scope === "team" || scope === "user"
            ? getTopModels(results, "models", Infinity).map(({ key, ...model }) => ({ model: key, ...model }))
            : [],
      },
    [data, results, apiKey, scope],
  );
  const modelMetrics = useMemo(
    () =>
      wildcard
        ? Object.fromEntries(
            Object.entries(processActivityData({ results }, "models", [])).filter(([model]) =>
              matchesWildcard(id, model),
            ),
          )
        : {},
    [results, wildcard, id],
  );

  if (!request) return null;

  const content = (() => {
    if (loading) return <ChartLoader />;
    if (failed) return <ErrorState message={errorMessage} onRetry={reload} />;
    if (data.results.length === 0 || (wildcard && Object.keys(modelMetrics).length === 0)) {
      return <p className="py-8 text-center text-muted-foreground">{t("usage.keyActivity.noDailyDetails")}</p>;
    }
    return wildcard ? (
      <ActivityMetrics modelMetrics={modelMetrics} />
    ) : (
      <ModelSection modelName={id} metrics={metrics} />
    );
  })();

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-end gap-4">
        <span className="text-sm text-muted-foreground">{t("shared.scopedSavingsTab.bucketedByUtc")}</span>
        <AdvancedDatePicker value={dateValue} onValueChange={onDateChange} />
      </div>
      {scopedToViewer && (
        <p className="text-sm text-muted-foreground">
          {t(scope === "team" ? "shared.resourceActivity.teamScope" : "shared.resourceActivity.ownUsage")}
        </p>
      )}
      {modelScoped && (
        <p className="text-sm text-muted-foreground">{t("shared.resourceActivity.modelScope", { model: id })}</p>
      )}
      {content}
    </div>
  );
}
