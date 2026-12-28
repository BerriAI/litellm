import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { RefreshCw } from "lucide-react";
import { parseAsInteger, parseAsString, parseAsStringLiteral, useQueryStates } from "nuqs";
import { useTranslation } from "react-i18next";

import { useMCPToolCalls } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolCalls";
import BetaBadge from "@/components/BetaBadge";
import { ErrorState } from "@/components/shared/ErrorState";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { displayTimestamp } from "@/i18n/displayDate";
import type { components } from "@/lib/http/schema";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";

type ToolCall = components["schemas"]["ToolCall"];

const STATUSES = ["all", "success", "failure"] as const;
const DAY_RANGES = [1, 7, 30] as const;
const DEFAULT_DAYS = 7;

const filterParsers = {
  activity_days: parseAsInteger.withDefault(DEFAULT_DAYS),
  activity_status: parseAsStringLiteral(STATUSES).withDefault("all"),
  activity_user: parseAsString.withDefault(""),
  activity_server: parseAsString.withDefault(""),
  activity_tool: parseAsString.withDefault(""),
};

const ToolCallRow = ({ call }: { call: ToolCall }) => {
  const { t, i18n } = useTranslation();
  const failed = call.status === "failure";
  return (
    <TableRow>
      <TableCell className="text-xs">{displayTimestamp(new Date(call.started_at), i18n.language)}</TableCell>
      <TableCell className="font-mono text-xs">{call.user_id ?? "-"}</TableCell>
      <TableCell className="text-xs">{call.server_name ?? call.server_id ?? "-"}</TableCell>
      <TableCell className="font-mono text-xs">{call.tool ?? "-"}</TableCell>
      <TableCell>
        <Badge variant={failed ? "destructive" : "secondary"}>
          {t(failed ? "mcpServers.activityTab.status.failure" : "mcpServers.activityTab.status.success")}
        </Badge>
      </TableCell>
      <TableCell className="max-w-96 text-xs whitespace-normal break-words">{call.error_message ?? "-"}</TableCell>
    </TableRow>
  );
};

export const MCPActivityTab = () => {
  const { t } = useTranslation();
  const [filters, setFilters] = useQueryStates(filterParsers);
  const [user] = useDebouncedValue(filters.activity_user.trim(), { wait: DEBOUNCE_WAIT_MS });
  const [server] = useDebouncedValue(filters.activity_server.trim(), { wait: DEBOUNCE_WAIT_MS });
  const [tool] = useDebouncedValue(filters.activity_tool.trim(), { wait: DEBOUNCE_WAIT_MS });
  const days = DAY_RANGES.find((range) => range === filters.activity_days) ?? DEFAULT_DAYS;
  const applied = { user, server, tool, days, status: filters.activity_status };
  const query = useMCPToolCalls(applied);
  const calls = query.data?.pages.flatMap((page) => page.calls) ?? [];
  const rangeItems = DAY_RANGES.map((range) => ({
    value: String(range),
    label: t("mcpServers.activityTab.range.days", { count: range }),
  }));
  const statusItems = STATUSES.map((status) => ({
    value: status,
    label: t(`mcpServers.activityTab.status.${status}`),
  }));

  return (
    <div className="mt-4 space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold">
            <BetaBadge>{t("mcpServers.activityTab.title")}</BetaBadge>
          </h2>
          <p className="text-sm text-muted-foreground">{t("mcpServers.activityTab.description")}</p>
        </div>
        <Button variant="outline" size="sm" disabled={query.isFetching} onClick={() => void query.refetch()}>
          <RefreshCw className={query.isFetching ? "animate-spin" : undefined} />
          {t("mcpServers.activityTab.refresh")}
        </Button>
      </div>

      <div className="flex flex-wrap gap-3">
        <Select
          items={rangeItems}
          value={String(days)}
          onValueChange={(value: string | null) => void setFilters({ activity_days: Number(value ?? DEFAULT_DAYS) })}
        >
          <SelectTrigger className="w-40" aria-label={t("mcpServers.activityTab.range.label")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {rangeItems.map(({ value, label }) => (
              <SelectItem key={value} value={value}>
                {label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Select
          items={statusItems}
          value={filters.activity_status}
          onValueChange={(value: (typeof STATUSES)[number] | null) => void setFilters({ activity_status: value })}
        >
          <SelectTrigger className="w-40" aria-label={t("mcpServers.activityTab.columns.status")}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {statusItems.map(({ value, label }) => (
              <SelectItem key={value} value={value}>
                {label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Input
          className="w-48"
          aria-label={t("mcpServers.activityTab.filters.user")}
          placeholder={t("mcpServers.activityTab.filters.user")}
          value={filters.activity_user}
          onChange={(event) => void setFilters({ activity_user: event.target.value })}
        />
        <Input
          className="w-48"
          aria-label={t("mcpServers.activityTab.filters.server")}
          placeholder={t("mcpServers.activityTab.filters.server")}
          value={filters.activity_server}
          onChange={(event) => void setFilters({ activity_server: event.target.value })}
        />
        <Input
          className="w-48"
          aria-label={t("mcpServers.activityTab.filters.tool")}
          placeholder={t("mcpServers.activityTab.filters.tool")}
          value={filters.activity_tool}
          onChange={(event) => void setFilters({ activity_tool: event.target.value })}
        />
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
