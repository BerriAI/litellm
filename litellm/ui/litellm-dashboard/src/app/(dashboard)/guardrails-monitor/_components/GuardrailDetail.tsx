import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { ArrowLeft, Settings, Shield, TriangleAlert } from "lucide-react";
import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { getGuardrailsUsageLogs } from "@/components/networking";
import { useGuardrailsUsageDetail } from "@/app/(dashboard)/hooks/guardrails/useGuardrailsUsage";
import { StatusBadge, type StatusTone } from "@/components/shared/table_cells/status_badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { EvaluationSettingsModal } from "./EvaluationSettingsModal";
import { GuardrailUsageBreakdown } from "./GuardrailUsageBreakdown";
import { LogViewer } from "@/components/GuardrailsMonitor/LogViewer";
import { MetricCard } from "@/components/GuardrailsMonitor/MetricCard";
import type { LogEntry } from "@/components/GuardrailsMonitor/mockData";

interface GuardrailDetailProps {
  guardrailId: string;
  onBack: () => void;
  accessToken?: string | null;
  startDate: string;
  endDate: string;
}

const STATUS_TONE: Record<string, StatusTone> = {
  healthy: "success",
  warning: "warning",
  critical: "error",
};

function usePageForRange(startDate: string, endDate: string) {
  const [page, setPage] = useState(1);
  const [range, setRange] = useState({ startDate, endDate });
  if (range.startDate !== startDate || range.endDate !== endDate) {
    setRange({ startDate, endDate });
    setPage(1);
  }
  return [page, setPage] as const;
}

function useLastKnownTotal(logsResponse: { total: number } | undefined, isPlaceholder: boolean, rangeKey: string) {
  const [lastKnown, setLastKnown] = useState({ rangeKey, total: 0 });
  const loadedTotal = isPlaceholder ? undefined : logsResponse?.total;
  if (loadedTotal !== undefined && (loadedTotal !== lastKnown.total || rangeKey !== lastKnown.rangeKey)) {
    setLastKnown({ rangeKey, total: loadedTotal });
  }
  if (logsResponse !== undefined) return logsResponse.total;
  return lastKnown.rangeKey === rangeKey ? lastKnown.total : 0;
}

export function GuardrailDetail({ guardrailId, onBack, accessToken = null, startDate, endDate }: GuardrailDetailProps) {
  const { t } = useTranslation();
  const [activeTab, setActiveTab] = useState("overview");
  const [evaluationModalOpen, setEvaluationModalOpen] = useState(false);
  const [logsPage, setLogsPage] = usePageForRange(startDate, endDate);
  const [logsPageSize, setLogsPageSize] = useState(50);

  const {
    data: detailData,
    isLoading: detailLoading,
    error: detailError,
  } = useGuardrailsUsageDetail(guardrailId, { accessToken, startDate, endDate });
  const {
    data: logsData,
    isLoading: logsLoading,
    isPlaceholderData: showingPreviousLogs,
  } = useQuery({
    queryKey: ["guardrails-usage-logs", guardrailId, logsPage, logsPageSize, startDate, endDate],
    queryFn: () =>
      getGuardrailsUsageLogs(accessToken!, {
        guardrailId,
        page: logsPage,
        pageSize: logsPageSize,
        startDate,
        endDate,
      }),
    enabled: !!accessToken && !!guardrailId,
    placeholderData: keepPreviousData,
  });
  const logsTotal = useLastKnownTotal(logsData, showingPreviousLogs, JSON.stringify([guardrailId, startDate, endDate]));

  const logs: LogEntry[] = useMemo(() => {
    const list = logsData?.logs ?? [];
    return list.map((l: Record<string, unknown>) => ({
      id: l.id as string,
      timestamp: l.timestamp as string,
      action: l.action as LogEntry["action"],
      score: l.score as number | undefined,
      model: l.model as string | undefined,
      input_snippet: l.input_snippet as string | undefined,
      output_snippet: l.output_snippet as string | undefined,
      reason: l.reason as string | undefined,
    }));
  }, [logsData?.logs]);

  const data = detailData
    ? {
        name: detailData.guardrail_name,
        description: detailData.description ?? "",
        status: detailData.status,
        provider: detailData.provider,
        type: detailData.type,
        requestsEvaluated: detailData.requestsEvaluated,
        failRate: detailData.failRate,
        avgScore: detailData.avgScore,
        avgLatency: detailData.avgLatency,
      }
    : {
        name: guardrailId,
        description: "",
        status: "healthy",
        provider: "—",
        type: "—",
        requestsEvaluated: 0,
        failRate: 0,
        avgScore: undefined as number | undefined,
        avgLatency: undefined as number | undefined,
      };

  if (detailLoading && !detailData) {
    return (
      <div
        role="status"
        aria-busy="true"
        aria-label={t("guardrailsMonitor.detail.loading")}
        className="flex items-center justify-center py-12"
      >
        <UiLoadingSpinner className="size-8 text-primary" />
      </div>
    );
  }
  if (detailError && !detailData) {
    return (
      <div>
        <Button variant="link" onClick={onBack} className="mb-4 pl-0">
          <ArrowLeft className="size-4" />
          {t("guardrailsMonitor.detail.back")}
        </Button>
        <p className="text-destructive">{t("guardrailsMonitor.detail.loadFailed")}</p>
      </div>
    );
  }

  const handleLogsPageSizeChange = (pageSize: number) => {
    setLogsPageSize(pageSize);
    setLogsPage(1);
  };

  const logViewer = (filterAction?: "all") => (
    <LogViewer
      guardrailName={data.name}
      filterAction={filterAction}
      logs={logs}
      logsLoading={logsLoading}
      totalLogs={logsTotal}
      accessToken={accessToken}
      startDate={startDate}
      endDate={endDate}
      pagination={{
        page: logsPage - 1,
        pageSize: logsPageSize,
        isLoading: showingPreviousLogs,
        onPageChange: (pageIndex) => setLogsPage(pageIndex + 1),
        onPageSizeChange: handleLogsPageSizeChange,
      }}
    />
  );

  return (
    <div>
      <div className="mb-6">
        <Button variant="link" onClick={onBack} className="mb-4 pl-0">
          <ArrowLeft className="size-4" />
          {t("guardrailsMonitor.detail.back")}
        </Button>

        <div className="flex items-start justify-between">
          <div>
            <div className="mb-1 flex items-center gap-3">
              <Shield className="size-5 text-muted-foreground" />
              <h1 className="text-xl font-semibold text-foreground">{data.name}</h1>
              <StatusBadge
                tone={STATUS_TONE[data.status] ?? "success"}
                label={data.status.charAt(0).toUpperCase() + data.status.slice(1)}
              />
            </div>
            <p className="ml-8 text-sm text-muted-foreground">{data.description}</p>
          </div>
          <div className="flex items-center gap-2">
            <Badge variant="outline">{data.provider}</Badge>
            <Button
              variant="outline"
              size="icon"
              onClick={() => setEvaluationModalOpen(true)}
              title={t("guardrailsMonitor.detail.evaluationSettings")}
            >
              <Settings className="size-4" />
            </Button>
          </div>
        </div>
      </div>

      <Tabs value={activeTab} onValueChange={(value) => setActiveTab(value as string)}>
        <TabsList variant="line">
          <TabsTrigger value="overview" className="flex-none">
            {t("guardrailsMonitor.detail.tabs.overview")}
          </TabsTrigger>
          <TabsTrigger value="logs" className="flex-none">
            {t("guardrailsMonitor.detail.tabs.logs")}
          </TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="mt-4 space-y-6">
          <div className="grid grid-cols-2 gap-4 md:grid-cols-3">
            <MetricCard
              label={t("guardrailsMonitor.detail.metrics.requestsEvaluated")}
              value={data.requestsEvaluated.toLocaleString()}
            />
            <MetricCard
              label={t("guardrailsMonitor.detail.metrics.failRate")}
              value={`${data.failRate}%`}
              valueColor={data.failRate > 15 ? "text-destructive" : data.failRate > 5 ? "text-warning" : "text-success"}
              subtitle={t("guardrailsMonitor.detail.metrics.blockedCount", {
                value: Math.round((data.requestsEvaluated * data.failRate) / 100).toLocaleString(),
              })}
              icon={data.failRate > 15 ? <TriangleAlert className="size-4 text-destructive" /> : undefined}
            />
            <MetricCard
              label={t("guardrailsMonitor.detail.metrics.avgLatency")}
              value={
                data.avgLatency != null
                  ? t("guardrailsMonitor.detail.metrics.latencyValue", { value: Math.round(data.avgLatency) })
                  : "—"
              }
              valueColor={
                data.avgLatency != null
                  ? data.avgLatency > 150
                    ? "text-destructive"
                    : data.avgLatency > 50
                      ? "text-warning"
                      : "text-success"
                  : "text-muted-foreground"
              }
              subtitle={
                data.avgLatency != null
                  ? t("guardrailsMonitor.detail.metrics.perRequest")
                  : t("guardrailsMonitor.detail.metrics.noData")
              }
            />
          </div>

          {detailData && <GuardrailUsageBreakdown detail={detailData} />}

          {logViewer("all")}
        </TabsContent>

        <TabsContent value="logs" className="mt-4">
          {logViewer()}
        </TabsContent>
      </Tabs>

      <EvaluationSettingsModal
        open={evaluationModalOpen}
        onClose={() => setEvaluationModalOpen(false)}
        guardrailName={data.name}
        accessToken={accessToken}
      />
    </div>
  );
}
