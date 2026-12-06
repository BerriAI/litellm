"use client";

import type { ColumnDef } from "@tanstack/react-table";
import type { TFunction } from "i18next";
import { Copy } from "lucide-react";
import { useTranslation } from "react-i18next";

import { DataTableSortHeader } from "@/components/shared/DataTable";
import { useRequestLogTimeZone } from "./RequestLogTimeZone";
import { CellTooltip, DateCell, IdCell, MoneyCell, StatusBadge } from "@/components/shared/table_cells";
import { Badge } from "@/components/ui/badge";
import i18n from "@/i18n/i18n";
import { copyToClipboard, getSpendString } from "@/utils/dataUtils";

import { getProviderLogoAndName } from "../../provider_info_helpers";
import { getBatchIdFromRequestId, getBatchRequestCounts, isBatchCallType } from "../batchLogUtils";
import type { LogEntry } from "../types";
import {
  formatPromptCacheSummary,
  formatSessionPromptCacheSummary,
  requestPromptCacheTokens,
} from "../promptCacheSummary";
import { customerLogIdentity } from "../customerIdentity";
import { AGENT_CALL_TYPES, MCP_CALL_TYPES } from "../constants";
import { readMetaString } from "../detail/utils";
import { AgentBadge, AgentIcon, BatchBadge, LlmBadge, McpBadge, SparkleIcon, WrenchIcon } from "./TypeBadges";

function RequestTimeCell({ value }: { value: string }) {
  const timeZone = useRequestLogTimeZone();
  return <DateCell value={value} timeZone={timeZone} />;
}

export interface RequestLogsTableColumnsDeps {
  onKeyHashClick: (keyHash: string) => void;
  onSessionClick: (log: LogEntry) => void;
  resolveUserEmail?: (userId: string) => string | undefined;
}

const readMcpLogoUrl = (metadata: Record<string, unknown> | undefined): string | undefined => {
  const mcpMetadata = metadata?.["mcp_tool_call_metadata"];
  if (typeof mcpMetadata !== "object" || mcpMetadata === null) return undefined;
  const url = (mcpMetadata as Record<string, unknown>)["mcp_server_logo_url"];
  return typeof url === "string" && url !== "" ? url : undefined;
};

function RequestIdWithCallIdTooltip({ requestId, callId }: { requestId: string; callId: string }) {
  const { t } = useTranslation();
  return (
    <span className="flex flex-col gap-0.5">
      <span>{requestId}</span>
      <span className="inline-flex items-center gap-1">
        <span>x-litellm-call-id: {callId}</span>
        <button
          type="button"
          aria-label={t("logs.request.columns.copyCallId")}
          className="shrink-0 cursor-pointer opacity-70 hover:opacity-100"
          onClick={(event) => {
            event.stopPropagation();
            void copyToClipboard(callId);
          }}
        >
          <Copy className="size-3" />
        </button>
      </span>
    </span>
  );
}

const getLogoUrl = (row: LogEntry, provider: string): string =>
  readMcpLogoUrl(row.metadata) ?? (provider ? getProviderLogoAndName(provider).logo : "");

function TruncatedText({ value, tooltip }: { value: string | undefined; tooltip?: string }) {
  const display = value ?? "-";
  return (
    <CellTooltip
      content={tooltip ?? display}
      trigger={<span className="max-w-[15ch] truncate block">{display}</span>}
    />
  );
}

function UserCell({ userId, email }: { userId: string | undefined; email: string | undefined }) {
  if (!userId || !email || email === userId) return <TruncatedText value={userId} />;
  return <TruncatedText value={email} tooltip={`${email} (${userId})`} />;
}

export const getRequestLogsTableColumns = (
  { onKeyHashClick, onSessionClick, resolveUserEmail = () => undefined }: RequestLogsTableColumnsDeps,
  t: TFunction = i18n.t.bind(i18n),
): ColumnDef<LogEntry>[] => [
  {
    id: "startTime",
    accessorKey: "startTime",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.time")} variant="dropdown-tristate" />
    ),
    size: 200,
    enableSorting: true,
    cell: ({ row }) => <RequestTimeCell value={row.original.startTime} />,
  },
  {
    id: "type",
    header: t("logs.request.columns.type"),
    size: 90,
    enableSorting: false,
    meta: { skeleton: "badge" },
    cell: ({ row }) => {
      const log = row.original;
      const sessionCount = log.session_total_count || 1;
      const isMcp = MCP_CALL_TYPES.includes(log.call_type);
      const isAgent = AGENT_CALL_TYPES.includes(log.call_type);
      const sessionLlmCount = log.session_llm_count ?? (isMcp || isAgent ? 0 : sessionCount);
      const sessionAgentCount = log.session_agent_count ?? (isAgent ? sessionCount : 0);
      const sessionMcpCount = log.mcp_tool_call_count ?? (isMcp ? sessionCount : 0);

      if (isBatchCallType(log.call_type)) {
        return <BatchBadge />;
      }
      if (sessionCount <= 1) {
        if (isMcp) return <McpBadge />;
        if (isAgent) return <AgentBadge />;
        return <LlmBadge />;
      }

      const sessionTypeBadge = (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 bg-info/10 text-info border border-info/20 rounded-full text-[11px] font-medium whitespace-nowrap">
          <SparkleIcon />
          <span>{sessionCount}</span>
          {sessionAgentCount > 0 && (
            <>
              <span className="text-info">·</span>
              <AgentIcon size={10} />
            </>
          )}
          {sessionMcpCount > 0 && (
            <>
              <span className="text-info">·</span>
              <WrenchIcon />
            </>
          )}
        </span>
      );

      const tooltipParts = [
        sessionLlmCount > 0 && t("logs.request.columns.sessionLlmCount", { count: sessionLlmCount }),
        sessionAgentCount > 0 && t("logs.request.columns.sessionAgentCount", { count: sessionAgentCount }),
        sessionMcpCount > 0 && t("logs.request.columns.sessionMcpCount", { count: sessionMcpCount }),
        log.session_cache_hit_count != null &&
          t("logs.request.columns.sessionCacheHitCount", { count: log.session_cache_hit_count }),
      ].filter(Boolean);
      return <CellTooltip content={tooltipParts.join(" • ")} trigger={sessionTypeBadge} />;
    },
  },
  {
    id: "status",
    header: t("logs.request.columns.status"),
    size: 100,
    enableSorting: false,
    meta: { skeleton: "badge" },
    cell: ({ row }) => {
      const status = row.original.status || readMetaString(row.original.metadata, "status") || "Success";
      const isSuccess = status.toLowerCase() !== "failure";
      const batchCounts = isSuccess ? getBatchRequestCounts(row.original.metadata) : undefined;
      if (batchCounts && batchCounts.failed > 0) {
        const total = batchCounts.successful + batchCounts.failed;
        return (
          <StatusBadge
            tone="warning"
            label={t("logs.request.columns.batchSucceeded", { successful: batchCounts.successful, total })}
            tooltip={t("logs.request.columns.batchFailed", { failed: batchCounts.failed, total })}
          />
        );
      }
      return (
        <StatusBadge
          tone={isSuccess ? "success" : "error"}
          label={isSuccess ? t("logs.request.columns.success") : t("logs.request.columns.failure")}
        />
      );
    },
  },
  {
    id: "session_id",
    accessorKey: "session_id",
    header: t("logs.request.columns.sessionId"),
    size: 120,
    enableSorting: false,
    cell: ({ row }) => <IdCell value={row.original.session_id} onClick={() => onSessionClick(row.original)} />,
  },
  {
    id: "request_id",
    accessorKey: "request_id",
    header: t("logs.request.columns.requestId"),
    enableSorting: false,
    cell: ({ row }) => {
      const log = row.original;
      const batchId = isBatchCallType(log.call_type) ? getBatchIdFromRequestId(log.request_id) : undefined;
      if (batchId) {
        return (
          <div className="flex flex-col">
            <IdCell
              value={batchId}
              variant="plain"
              copyable
              tooltip={t("logs.request.columns.batchTooltip", { batchId, requestId: log.request_id })}
            />
            <span className="text-[10px] text-muted-foreground">{t("logs.request.columns.batchCost")}</span>
          </div>
        );
      }
      const callId = log.litellm_call_id && log.litellm_call_id !== log.request_id ? log.litellm_call_id : null;
      return (
        <IdCell
          value={log.request_id}
          variant="plain"
          tooltip={callId ? <RequestIdWithCallIdTooltip requestId={log.request_id} callId={callId} /> : undefined}
        />
      );
    },
  },
  {
    id: "spend",
    accessorKey: "spend",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.cost")} variant="dropdown-tristate" />
    ),
    size: 110,
    enableSorting: true,
    meta: { numeric: true, skeleton: "twoLine" },
    cell: ({ row }) => {
      const log = row.original;
      const mcpCount = log.mcp_tool_call_count || 0;
      const mcpSpend = log.mcp_tool_call_spend || 0;
      const isMultiCallSession = (log.session_total_count || 1) > 1;
      const sessionTotalSpend = isMultiCallSession ? log.session_total_spend : undefined;
      const spend = sessionTotalSpend ?? log.spend;
      const money = (
        <span>
          <MoneyCell value={spend} decimals={6} />
        </span>
      );

      return (
        <div className="flex flex-col items-end">
          {spend ? <CellTooltip content={`$${String(spend)}`} trigger={money} /> : money}
          {sessionTotalSpend != null && (
            <span className="text-[10px] text-muted-foreground">{t("logs.request.columns.sessionTotal")}</span>
          )}
          {mcpCount > 0 && mcpSpend > 0 && (
            <span className="text-[10px] text-warning">
              {t("logs.request.columns.mcpSpend", { spend: getSpendString(mcpSpend), count: mcpCount })}
            </span>
          )}
        </div>
      );
    },
  },
  {
    id: "request_duration_ms",
    accessorKey: "request_duration_ms",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.duration")} variant="dropdown-tristate" />
    ),
    enableSorting: true,
    meta: { numeric: true },
    cell: ({ row }) => {
      const log = row.original;
      const isMultiCallSession = (log.session_total_count || 1) > 1;
      const sessionTotalMs = isMultiCallSession ? log.session_total_duration_ms : undefined;
      const ms = sessionTotalMs ?? log.request_duration_ms;
      if (ms == null) return <span>-</span>;
      return (
        <div className="flex flex-col items-end">
          <CellTooltip
            content={t("logs.request.columns.milliseconds", { value: ms })}
            trigger={<span className="max-w-[15ch] truncate inline-block">{(ms / 1000).toFixed(2)}</span>}
          />
          {sessionTotalMs != null && (
            <span className="text-[10px] text-muted-foreground">{t("logs.request.columns.sessionTotal")}</span>
          )}
        </div>
      );
    },
  },
  {
    id: "ttft_ms",
    accessorKey: "completionStartTime",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.ttft")} variant="dropdown-tristate" />
    ),
    enableSorting: true,
    meta: { numeric: true },
    cell: ({ row }) => {
      const log = row.original;
      const completionStartTime = log.completionStartTime;
      if (!completionStartTime) return <span>-</span>;
      if (completionStartTime === log.endTime) return <span>-</span>;
      const ttftMs = new Date(completionStartTime).getTime() - new Date(log.startTime).getTime();
      if (ttftMs <= 0) return <span>-</span>;
      return (
        <CellTooltip
          content={t("logs.request.columns.milliseconds", { value: ttftMs })}
          trigger={<span className="max-w-[15ch] truncate inline-block">{(ttftMs / 1000).toFixed(2)}</span>}
        />
      );
    },
  },
  {
    id: "team_alias",
    header: t("logs.request.columns.teamName"),
    size: 150,
    enableSorting: false,
    cell: ({ row }) => <TruncatedText value={readMetaString(row.original.metadata, "user_api_key_team_alias")} />,
  },
  {
    id: "customer",
    header: t("logs.detail.customer.title"),
    size: 190,
    enableSorting: false,
    cell: ({ row }) => {
      const { summary, recognized } = customerLogIdentity(row.original.metadata, row.original.end_user);
      if (!summary.length) return <span className="text-muted-foreground">-</span>;
      return (
        <div className="flex flex-col gap-0.5">
          {summary.map((customer) => (
            <TruncatedText key={customer.scope} value={customer.name} tooltip={customer.name} />
          ))}
          <Badge variant={recognized ? "secondary" : "outline"} className="mt-0.5 text-[10px]">
            {t(`logs.detail.customer.${recognized ? "recognized" : "asserted"}`)}
          </Badge>
        </div>
      );
    },
  },
  {
    id: "key_hash",
    header: t("logs.request.columns.keyHash"),
    size: 110,
    enableSorting: false,
    cell: ({ row }) => (
      <IdCell value={readMetaString(row.original.metadata, "user_api_key")} variant="plain" onClick={onKeyHashClick} />
    ),
  },
  {
    id: "key_alias",
    header: t("logs.request.columns.keyAlias"),
    size: 150,
    enableSorting: false,
    cell: ({ row }) => <TruncatedText value={readMetaString(row.original.metadata, "user_api_key_alias")} />,
  },
  {
    id: "model",
    accessorKey: "model",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.model")} variant="dropdown-tristate" />
    ),
    size: 200,
    enableSorting: true,
    cell: ({ row }) => {
      const log = row.original;
      const sessionModels = log.session_models ?? [];
      const latestModel = log.model || sessionModels[0] || "";
      const otherModels = sessionModels.filter((model) => model !== latestModel);
      const models = [latestModel, ...otherModels].filter((model) => model !== "");
      if (models.length === 0) return <span className="text-muted-foreground">-</span>;
      return (
        <div className="flex min-w-0 items-center">
          <CellTooltip
            content={
              <div className="flex max-w-[280px] flex-col gap-0.5">
                {models.map((model) => (
                  <span key={model}>{model}</span>
                ))}
                {log.session_models_truncated === true && (
                  <span className="text-muted-foreground">{t("logs.request.columns.moreModelsNotShown")}</span>
                )}
              </div>
            }
            trigger={
              <span className="inline-flex min-w-0 items-center gap-1.5">
                {log.custom_llm_provider && (
                  <img
                    src={getLogoUrl(log, log.custom_llm_provider)}
                    alt=""
                    className="w-4 h-4 shrink-0"
                    onError={(event) => {
                      event.currentTarget.style.display = "none";
                    }}
                  />
                )}
                <span className="max-w-[22ch] truncate">{latestModel}</span>
                {otherModels.length > 0 && (
                  <Badge variant="outline" className="text-muted-foreground">
                    +{otherModels.length}
                  </Badge>
                )}
              </span>
            }
          />
        </div>
      );
    },
  },
  {
    id: "total_tokens",
    accessorKey: "total_tokens",
    header: ({ column }) => (
      <DataTableSortHeader column={column} title={t("logs.request.columns.tokens")} variant="dropdown-tristate" />
    ),
    size: 200,
    enableSorting: true,
    meta: { numeric: true },
    cell: ({ row }) => {
      const log = row.original;
      const showSessionTotal = (log.session_total_count || 1) > 1 && log.session_total_tokens != null;
      const total = showSessionTotal ? log.session_total_tokens : log.total_tokens;
      const prompt = showSessionTotal ? log.session_total_prompt_tokens : log.prompt_tokens;
      const completion = showSessionTotal ? log.session_total_completion_tokens : log.completion_tokens;
      const promptCache = showSessionTotal
        ? formatSessionPromptCacheSummary(t, log)
        : formatPromptCacheSummary(t, requestPromptCacheTokens(log));
      return (
        <div className="flex flex-col items-end">
          <span className="text-sm">
            {String(total || "0")}
            <span className="text-muted-foreground text-xs ml-1">
              ({String(prompt || "0")}+{String(completion || "0")})
            </span>
          </span>
          {promptCache && <span className="text-xs text-muted-foreground">{promptCache}</span>}
          {showSessionTotal && (
            <span className="text-[10px] text-muted-foreground">{t("logs.request.columns.sessionTotal")}</span>
          )}
        </div>
      );
    },
  },
  {
    id: "user",
    accessorKey: "user",
    header: t("logs.request.columns.internalUser"),
    size: 150,
    enableSorting: false,
    cell: ({ row }) => (
      <UserCell
        userId={row.original.user}
        email={
          (row.original.user ? resolveUserEmail(row.original.user) : undefined) ??
          readMetaString(row.original.metadata, "user_api_key_user_email")
        }
      />
    ),
  },
  {
    id: "end_user",
    accessorKey: "end_user",
    header: t("logs.request.columns.endUser"),
    size: 140,
    enableSorting: false,
    cell: ({ row }) => <TruncatedText value={row.original.end_user} />,
  },
  {
    id: "request_tags",
    accessorKey: "request_tags",
    header: t("logs.request.columns.tags"),
    size: 150,
    enableSorting: false,
    meta: { skeleton: "chips" },
    cell: ({ row }) => {
      const tags = row.original.request_tags;
      if (!tags || Object.keys(tags).length === 0) return "-";

      const tagEntries = Object.entries(tags);
      const [firstTagKey, firstTagValue] = tagEntries[0];
      const remainingCount = tagEntries.length - 1;

      return (
        <div className="flex flex-wrap gap-1">
          <CellTooltip
            content={
              <div className="flex flex-col gap-1">
                {tagEntries.map(([key, value]) => (
                  <span key={key}>
                    {key}: {String(value)}
                  </span>
                ))}
              </div>
            }
            trigger={
              <span className="px-2 py-1 bg-muted rounded-full text-xs">
                {firstTagKey}: {String(firstTagValue)}
                {remainingCount > 0 && ` +${remainingCount}`}
              </span>
            }
          />
        </div>
      );
    },
  },
];
