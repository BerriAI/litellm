import { CircleCheck, ChevronDown, MinusCircle, TriangleAlert, X } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import type { ParseKeys } from "i18next";
import moment from "moment";
import React, { useEffect, useState } from "react";
import { useTranslation } from "react-i18next";
import { DataTablePagination, type DataTablePaginationProps } from "@/components/shared/DataTable";
import { Button } from "@/components/ui/button";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { uiSpendLogsCall } from "@/components/networking";
import { toast } from "@/lib/toast";
import { shouldRetryUnlessUnavailable } from "@/contexts/ReactQueryProvider";
import { LogDetailsDrawer } from "@/components/logs/detail";
import type { LogEntry as ViewLogsLogEntry } from "@/components/logs/types";
import type { LogEntry } from "./mockData";

const actionConfig: Record<
  "blocked" | "passed" | "flagged" | "not_run",
  { icon: React.ElementType; color: string; bg: string; border: string; labelKey: ParseKeys }
> = {
  not_run: {
    icon: MinusCircle,
    color: "text-muted-foreground",
    bg: "bg-muted",
    border: "border-border",
    labelKey: "guardrailsMonitor.logViewer.actions.notRun",
  },
  blocked: {
    icon: X,
    color: "text-destructive",
    bg: "bg-destructive/10",
    border: "border-destructive/20",
    labelKey: "guardrailsMonitor.logViewer.actions.blocked",
  },
  passed: {
    icon: CircleCheck,
    color: "text-success",
    bg: "bg-success/10",
    border: "border-success/20",
    labelKey: "guardrailsMonitor.logViewer.actions.passed",
  },
  flagged: {
    icon: TriangleAlert,
    color: "text-warning",
    bg: "bg-warning/10",
    border: "border-warning/20",
    labelKey: "guardrailsMonitor.logViewer.actions.flagged",
  },
};

const FILTER_LABEL_KEYS: Record<"all" | "blocked" | "flagged" | "passed", ParseKeys> = {
  all: "guardrailsMonitor.logViewer.filters.all",
  blocked: "guardrailsMonitor.logViewer.filters.blocked",
  flagged: "guardrailsMonitor.logViewer.filters.flagged",
  passed: "guardrailsMonitor.logViewer.filters.passed",
};

interface LogViewerProps {
  guardrailName?: string;
  filterAction?: "all" | "blocked" | "passed" | "flagged";
  logs?: LogEntry[];
  logsLoading?: boolean;
  totalLogs?: number;
  accessToken?: string | null;
  startDate?: string;
  endDate?: string;
  pagination?: Pick<DataTablePaginationProps, "page" | "pageSize" | "isLoading" | "onPageChange" | "onPageSizeChange">;
}

export function LogViewer({
  guardrailName,
  filterAction = "all",
  logs = [],
  logsLoading = false,
  totalLogs,
  accessToken = null,
  startDate = "",
  endDate = "",
  pagination,
}: LogViewerProps) {
  const { t } = useTranslation();
  const [sampleSize, setSampleSize] = useState(10);
  const [activeFilter, setActiveFilter] = useState<string>(filterAction);
  const [selectedRequestId, setSelectedRequestId] = useState<string | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const filteredLogs = logs.filter((log) => activeFilter === "all" || log.action === activeFilter);
  const displayLogs = pagination ? filteredLogs : filteredLogs.slice(0, sampleSize);
  const total = totalLogs ?? logs.length;
  const sampleSizes = [10, 50, 100];
  const filters: Array<"all" | "blocked" | "flagged" | "passed"> = ["all", "blocked", "flagged", "passed"];

  const startTime = startDate
    ? moment(startDate).utc().format("YYYY-MM-DD HH:mm:ss")
    : moment().subtract(24, "hours").utc().format("YYYY-MM-DD HH:mm:ss");
  const endTime = endDate
    ? moment(endDate).utc().endOf("day").format("YYYY-MM-DD HH:mm:ss")
    : moment().utc().format("YYYY-MM-DD HH:mm:ss");

  const fullLogQueryOptions = {
    queryKey: ["spend-log-by-request", selectedRequestId, startTime, endTime],
    queryFn: async () => {
      if (!accessToken || !selectedRequestId) return null;
      const res = await uiSpendLogsCall({
        accessToken,
        start_date: startTime,
        end_date: endTime,
        page: 1,
        page_size: 10,
        params: { request_id: selectedRequestId },
      });
      return res as { data: ViewLogsLogEntry[]; total: number };
    },
    enabled: Boolean(accessToken && selectedRequestId && drawerOpen),
    retry: shouldRetryUnlessUnavailable,
  };

  const { data: fullLogResponse, error: fullLogError } = useQuery(fullLogQueryOptions);

  useEffect(() => {
    if (fullLogError) toast.fromError(fullLogError);
  }, [fullLogError]);

  const selectedLog: ViewLogsLogEntry | null =
    fullLogResponse?.data?.find((log) => log.request_id === selectedRequestId) ?? fullLogResponse?.data?.[0] ?? null;

  const handleLogClick = (log: LogEntry) => {
    setSelectedRequestId(log.id);
    setDrawerOpen(true);
  };

  const handleCloseDrawer = () => {
    setDrawerOpen(false);
    setSelectedRequestId(null);
  };

  return (
    <div className="bg-card border border-border rounded-lg">
      <div className="p-4 border-b border-border">
        <div className="flex items-center justify-between flex-wrap gap-3">
          <div>
            <h3 className="text-base font-semibold text-foreground">
              {guardrailName
                ? t("guardrailsMonitor.logViewer.titleWithName", { name: guardrailName })
                : t("guardrailsMonitor.logViewer.title")}
            </h3>
            <p className="text-xs text-muted-foreground mt-0.5">
              {logsLoading
                ? t("guardrailsMonitor.logViewer.loading")
                : logs.length > 0
                  ? t("guardrailsMonitor.logViewer.summary", { shown: displayLogs.length, total })
                  : t("guardrailsMonitor.logViewer.empty")}
            </p>
          </div>
          {logs.length > 0 && (
            <div className="flex items-center gap-4">
              <div className="flex items-center gap-1">
                {filters.map((f) => (
                  <Button
                    key={f}
                    variant={activeFilter === f ? "default" : "outline"}
                    size="sm"
                    onClick={() => setActiveFilter(f)}
                  >
                    {t(FILTER_LABEL_KEYS[f])}
                  </Button>
                ))}
              </div>
              {!pagination && (
                <>
                  <div className="h-4 w-px bg-border" />
                  <div className="flex items-center gap-1">
                    <span className="text-xs text-muted-foreground mr-1">
                      {t("guardrailsMonitor.logViewer.sample")}
                    </span>
                    {sampleSizes.map((size) => (
                      <Button
                        key={size}
                        variant={sampleSize === size ? "default" : "outline"}
                        size="sm"
                        onClick={() => setSampleSize(size)}
                      >
                        {size}
                      </Button>
                    ))}
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {logsLoading && (
        <div className="flex items-center justify-center py-12">
          <UiLoadingSpinner className="size-5" />
        </div>
      )}
      {!logsLoading && displayLogs.length === 0 && (
        <div className="py-12 text-center text-sm text-muted-foreground">
          {t("guardrailsMonitor.logViewer.noMatches")}
        </div>
      )}
      {!logsLoading && displayLogs.length > 0 && (
        <div className="divide-y divide-border">
          {displayLogs.map((log) => {
            const config = actionConfig[log.action];
            const ActionIcon = config.icon;
            return (
              <button
                key={log.id}
                type="button"
                onClick={() => handleLogClick(log)}
                className="w-full text-left px-4 py-3 hover:bg-accent transition-colors flex items-start gap-3"
              >
                <ActionIcon className={`w-4 h-4 mt-0.5 shrink-0 ${config.color}`} />
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 mb-1 flex-wrap">
                    <span
                      className={`inline-flex items-center px-2 py-0.5 text-xs font-medium rounded-sm border ${config.bg} ${config.color} ${config.border}`}
                    >
                      {t(config.labelKey)}
                    </span>
                    <span className="text-xs text-muted-foreground">{log.timestamp}</span>
                    <span className="text-xs text-muted-foreground">·</span>
                    {log.model && (
                      <span className="min-w-0 text-xs break-words text-muted-foreground">{log.model}</span>
                    )}
                  </div>
                  <p className="text-sm text-foreground truncate">{log.input_snippet ?? log.input ?? "—"}</p>
                </div>
                <ChevronDown className="w-4 h-4 text-muted-foreground shrink-0 mt-1" />
              </button>
            );
          })}
        </div>
      )}
      {pagination && total > 0 && (
        <DataTablePagination {...pagination} rowCount={total} pageSizeOptions={sampleSizes} className="border-t" />
      )}

      <LogDetailsDrawer
        open={drawerOpen}
        onClose={handleCloseDrawer}
        logEntry={selectedLog}
        accessToken={accessToken}
        allLogs={selectedLog ? [selectedLog] : []}
        startTime={startTime}
      />
    </div>
  );
}
