import { RefreshCw } from "lucide-react";
import { useTranslation } from "react-i18next";

import { useMCPToolCalls, type MCPToolCall } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolCalls";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { displayTimestamp } from "@/i18n/displayDate";

const DEFAULT_DAYS = 7;

const ToolCallRow = ({ call }: { call: MCPToolCall }) => {
  const { t, i18n } = useTranslation();
  const failed = call.status === "failure";
  return (
    <TableRow>
      <TableCell className="text-xs">{displayTimestamp(new Date(call.started_at), i18n.language)}</TableCell>
      <TableCell className="font-mono text-xs">{call.user_id ?? "-"}</TableCell>
      <TableCell className="text-xs">{call.server_name ?? call.server_id ?? "-"}</TableCell>
      <TableCell className="font-mono text-xs">{call.tool ?? call.call_type}</TableCell>
      <TableCell>
        <Badge variant={failed ? "destructive" : "secondary"}>
          {t(failed ? "mcpServers.activityTab.status.failure" : "mcpServers.activityTab.status.success")}
        </Badge>
      </TableCell>
      <TableCell className="max-w-96 text-xs whitespace-normal break-words">
        {call.error_message ?? (call.error_hidden ? t("mcpServers.activityTab.errorHidden") : "-")}
      </TableCell>
    </TableRow>
  );
};

export const MCPActivityTab = () => {
  const { t } = useTranslation();
  const query = useMCPToolCalls({ days: DEFAULT_DAYS });
  const calls = query.data?.pages.flatMap((page) => page.calls) ?? [];

  return (
    <div className="mt-4 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">{t("mcpServers.activityTab.title")}</h2>
          <p className="text-sm text-muted-foreground">{t("mcpServers.activityTab.description")}</p>
        </div>
        <Button variant="outline" size="sm" disabled={query.isFetching} onClick={() => void query.refetch()}>
          <RefreshCw className={query.isFetching ? "animate-spin" : undefined} />
          {t("mcpServers.activityTab.refresh")}
        </Button>
      </div>

      {query.isPending && (
        <div role="status" className="flex items-center justify-center gap-3 rounded-lg border border-dashed p-12">
          <UiLoadingSpinner className="size-6 text-muted-foreground" />
          <p className="text-sm text-muted-foreground">{t("mcpServers.activityTab.loading")}</p>
        </div>
      )}
      {query.error && <ErrorState message={query.error.message} onRetry={() => void query.refetch()} />}
      {query.isSuccess && calls.length === 0 && (
        <p className="rounded-lg border border-dashed p-12 text-center text-sm text-muted-foreground">
          {t("mcpServers.activityTab.empty")}
        </p>
      )}
      {calls.length > 0 && (
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>{t("mcpServers.activityTab.columns.time")}</TableHead>
              <TableHead>{t("mcpServers.activityTab.columns.user")}</TableHead>
              <TableHead>{t("mcpServers.activityTab.columns.server")}</TableHead>
              <TableHead>{t("mcpServers.activityTab.columns.tool")}</TableHead>
              <TableHead>{t("mcpServers.activityTab.columns.status")}</TableHead>
              <TableHead>{t("mcpServers.activityTab.columns.error")}</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {calls.map((call) => (
              <ToolCallRow key={call.request_id} call={call} />
            ))}
          </TableBody>
        </Table>
      )}
      {query.hasNextPage && (
        <Button variant="outline" disabled={query.isFetchingNextPage} onClick={() => void query.fetchNextPage()}>
          {t("mcpServers.activityTab.loadMore")}
        </Button>
      )}
    </div>
  );
};
