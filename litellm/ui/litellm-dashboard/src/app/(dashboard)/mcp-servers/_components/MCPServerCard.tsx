import { displayTimestamp } from "@/i18n/displayDate";
import { type FC, type KeyboardEvent, type MouseEvent } from "react";
import { useTranslation } from "react-i18next";
import { Check, CircleAlert, Ellipsis, Trash2, Zap } from "lucide-react";
import { TableRow, TableCell } from "@/components/ui/table";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/cva.config";
import { AUTH_TYPE, MCP_REACHABLE_DESCRIPTION, type MCPServer } from "@/components/mcp_tools/types";
import { MCPServerDescription, MCPServerIcon, serverTitle } from "@/components/mcp_tools/MCPServerIdentity";
import { getMaskedAndFullUrl, getMCPNetworkAccess } from "./utils";
import { STDIO_DISABLED_MESSAGE_KEY } from "./StdioAvailability";

interface MCPServerCardProps {
  server: MCPServer;
  // Per-user env-var fields this user still needs to fill in for this server.
  // Computed by the parent from the bulk /user-env-vars/status response, so
  // the card never issues a per-row request (no N+1).
  missingUserFields?: string[];
  hasUserFields?: boolean;
  isLoadingHealth?: boolean;
  isRechecking?: boolean;
  onClick: () => void;
  onRecheckHealth?: () => void;
  onByokConnect?: () => void;
  onOpenFillFields?: () => void;
  onDelete?: () => void;
  stdioEnabled?: boolean;
}

const HEALTH_TONE: Record<string, { dot: string }> = {
  healthy: { dot: "bg-success" },
  reachable: { dot: "bg-info" },
  unhealthy: { dot: "bg-destructive" },
  unknown: { dot: "bg-border" },
};

// Stop card-level click handler from firing when an interactive child is used.
const stop = (e: MouseEvent | KeyboardEvent) => e.stopPropagation();

const MCPServerCard: FC<MCPServerCardProps> = ({
  server,
  missingUserFields,
  hasUserFields,
  isLoadingHealth,
  isRechecking,
  onClick,
  onRecheckHealth,
  onByokConnect,
  onOpenFillFields,
  onDelete,
  stdioEnabled = true,
}) => {
  const { t } = useTranslation();
  const alias = server.alias || server.server_name || "";
  const name = serverTitle(server);
  const transport = server.transport || "http";
  const displayTransport = server.spec_path && transport !== "stdio" ? "openapi" : transport;
  const authType = server.auth_type || "none";
  // An oauth2 server with no persisted oauth2_flow was never classified as M2M vs
  // interactive; flag it so an admin can set it from the edit page (see the OAuth
  // Flow Type selector) instead of leaving LiteLLM to fall back to a default.
  // Delegate (PKCE passthrough) servers authenticate upstream and route to
  // passthrough regardless of oauth2_flow, so the classification does not apply to
  // them and they are not flagged.
  const oauthFlowUnset =
    server.auth_type === AUTH_TYPE.OAUTH2 && !server.oauth2_flow && !server.delegate_auth_to_upstream;
  const status = server.status || "unknown";
  const healthTone = HEALTH_TONE[status] ?? HEALTH_TONE.unknown;
  const networkAccess = getMCPNetworkAccess(server, t);
  const accessGroups = (server.mcp_access_groups ?? []).filter((g): g is string => typeof g === "string");

  const missing = missingUserFields ?? [];
  const needsAttention = missing.length > 0;

  const url = server.url || "";
  const { maskedUrl } = url ? getMaskedAndFullUrl(url) : { maskedUrl: "" };

  // Transport-adapted identifier shown under the title. Every transport has
  // something useful here, which keeps the tag row vertically aligned across
  // cards in the grid (stdio cards no longer "snap up" because they lack a URL).
  let subtitle = "";
  if (transport === "stdio") {
    const parts = [server.command, ...(server.args ?? [])].filter(
      (p): p is string => typeof p === "string" && p.length > 0,
    );
    subtitle = parts.join(" ");
  } else if (server.spec_path) {
    subtitle = server.spec_path;
  } else if (url) {
    subtitle = maskedUrl;
  }

  const hasMenu = !!onRecheckHealth || !!onDelete;
  return (
    <TooltipProvider>
      <TableRow className={cn("cursor-pointer", needsAttention && "bg-destructive/5")} onClick={onClick}>
        <TableCell className="min-w-56 max-w-md whitespace-normal">
          <div className="flex items-start gap-3">
            <MCPServerIcon server={server} className="size-7 shrink-0 object-contain text-muted-foreground" />
            <div className="min-w-0 flex-1">
              <Button
                variant="link"
                className="h-auto max-w-full justify-start whitespace-normal text-left break-words p-0 font-semibold text-foreground"
                title={name}
                onClick={(e) => {
                  stop(e);
                  onClick();
                }}
              >
                {name}
              </Button>
              {subtitle && (
                <p className="mt-1 whitespace-normal font-mono text-xs text-muted-foreground [overflow-wrap:anywhere]">
                  {subtitle}
                </p>
              )}
              <p className="text-xs text-muted-foreground">
                <MCPServerDescription server={server} />
              </p>
              <div className="mt-0.5 flex items-center gap-2 text-xs text-muted-foreground">
                {alias && alias.toLowerCase() !== name.toLowerCase() && <span className="truncate">{alias}</span>}
                {alias && alias.toLowerCase() !== name.toLowerCase() && <span>·</span>}
                <Tooltip>
                  <TooltipTrigger
                    render={<span className="font-mono text-primary">{server.server_id.slice(0, 7)}</span>}
                  />
                  <TooltipContent>{server.server_id}</TooltipContent>
                </Tooltip>
              </div>
            </div>
          </div>
        </TableCell>
        <TableCell className="max-w-48 whitespace-normal">
          {server.teams?.length ? server.teams.map((team) => team.team_alias || team.team_id).join(", ") : "—"}
          <div className="flex flex-wrap gap-1">
            {accessGroups.slice(0, 2).map((g) => (
              <Tooltip key={g}>
                <TooltipTrigger
                  render={
                    <Badge variant="outline" className="max-w-[120px] truncate">
                      {g}
                    </Badge>
                  }
                />
                <TooltipContent>{g}</TooltipContent>
              </Tooltip>
            ))}
            {accessGroups.length > 2 && (
              <Tooltip>
                <TooltipTrigger render={<Badge variant="outline">+{accessGroups.length - 2}</Badge>} />
                <TooltipContent>{accessGroups.slice(2).join(", ")}</TooltipContent>
              </Tooltip>
            )}
          </div>
        </TableCell>
        <TableCell className="max-w-56 whitespace-normal">
          <div className="flex flex-wrap items-center gap-1">
            {authType}
            {oauthFlowUnset && (
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Badge variant="outline">
                      <CircleAlert />
                      {t("mcpServers.serverCard.oauthFlowUnset.badge")}
                    </Badge>
                  }
                />
                <TooltipContent>{t("mcpServers.serverCard.oauthFlowUnset.tooltip")}</TooltipContent>
              </Tooltip>
            )}
          </div>
          {(server.is_byok || hasUserFields || needsAttention) && (
            <div className="mt-auto flex flex-col gap-2">
              {server.is_byok && <ByokRow connected={!!server.has_user_credential} onConnect={onByokConnect} />}
              {hasUserFields && !needsAttention && <UserFieldsRow onUpdate={onOpenFillFields} />}
              {needsAttention && (
                <div className="flex items-center justify-between gap-2 text-xs">
                  <Tooltip>
                    <TooltipTrigger
                      render={
                        <span className="inline-flex items-center gap-1 font-semibold text-destructive">
                          <CircleAlert className="size-3.5" />
                          {t("mcpServers.serverCard.missingFields.summary", { count: missing.length })}
                        </span>
                      }
                    />
                    <TooltipContent>
                      <div className="mb-1 font-semibold">{t("mcpServers.serverCard.missingFields.tooltipTitle")}</div>
                      <ul className="ml-3">
                        {missing.map((m) => (
                          <li key={m}>• {m}</li>
                        ))}
                      </ul>
                    </TooltipContent>
                  </Tooltip>
                  {onOpenFillFields && (
                    <Button
                      variant="destructive"
                      size="sm"
                      onClick={(e) => {
                        stop(e);
                        onOpenFillFields();
                      }}
                    >
                      {t("mcpServers.serverCard.missingFields.set")}
                    </Button>
                  )}
                </div>
              )}
            </div>
          )}
        </TableCell>
        <TableCell>
          {server.allowed_tools?.length || server.mcp_info?.tool_allowlist_enforced
            ? server.allowed_tools?.length ?? 0
            : t("mcpServers.toolConfiguration.allTools")}
        </TableCell>
        <TableCell>
          <HealthChip
            status={status}
            isLoadingHealth={isLoadingHealth}
            isRechecking={isRechecking}
            onRecheck={onRecheckHealth}
            lastCheck={server.last_health_check}
            error={server.health_check_error}
            dotClass={healthTone.dot}
          />

          <div className="mt-1 flex flex-wrap items-center gap-1 text-xs text-muted-foreground">
            <span>{displayTransport.toUpperCase()}</span>
            <span aria-hidden>·</span>
            <span title={networkAccess.description}>{networkAccess.label}</span>
            {transport === "stdio" && !stdioEnabled && (
              <Tooltip>
                <TooltipTrigger
                  render={
                    <Badge variant="outline">
                      <CircleAlert />
                      {t("mcpServers.serverCard.stdioDisabled")}
                    </Badge>
                  }
                />
                <TooltipContent>{t(STDIO_DISABLED_MESSAGE_KEY)}</TooltipContent>
              </Tooltip>
            )}
          </div>
        </TableCell>
        <TableCell className="w-10 text-right">
          {hasMenu && (
            <DropdownMenu>
              <DropdownMenuTrigger
                render={
                  <button
                    type="button"
                    onClick={stop}
                    onKeyDown={stop}
                    aria-label={t("mcpServers.serverCard.actionsMenu.label")}
                    className="-mr-1 -mt-1 inline-flex h-8 w-8 items-center justify-center rounded-md text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground"
                  >
                    <Ellipsis className="size-5" />
                  </button>
                }
              />
              <DropdownMenuContent align="end">
                {onRecheckHealth && (
                  <DropdownMenuItem
                    disabled={isRechecking}
                    onClick={(e) => {
                      stop(e);
                      onRecheckHealth();
                    }}
                  >
                    <Zap />
                    {t("mcpServers.serverCard.actionsMenu.testConnection")}
                  </DropdownMenuItem>
                )}
                {onRecheckHealth && onDelete && <DropdownMenuSeparator />}
                {onDelete && (
                  <DropdownMenuItem
                    variant="destructive"
                    onClick={(e) => {
                      stop(e);
                      onDelete();
                    }}
                  >
                    <Trash2 />
                    {t("mcpServers.serverCard.actionsMenu.delete")}
                  </DropdownMenuItem>
                )}
              </DropdownMenuContent>
            </DropdownMenu>
          )}
        </TableCell>
      </TableRow>
    </TooltipProvider>
  );
};

interface HealthChipProps {
  status: string;
  isLoadingHealth?: boolean;
  isRechecking?: boolean;
  onRecheck?: () => void;
  lastCheck?: string | null;
  error?: string | null;
  dotClass: string;
}

const HealthChip: FC<HealthChipProps> = ({
  status,
  isLoadingHealth,
  isRechecking,
  onRecheck,
  lastCheck,
  error,
  dotClass,
}) => {
  const { t, i18n: locale } = useTranslation();
  if (isLoadingHealth || isRechecking) {
    return (
      <Badge variant="outline" className="text-muted-foreground">
        <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-muted-foreground" />
        {t("mcpServers.serverCard.healthChip.checking")}
      </Badge>
    );
  }
  const hasHealthData = Boolean(lastCheck || error || status === "reachable");
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Badge
            variant="outline"
            className={onRecheck ? "cursor-pointer hover:opacity-80" : "cursor-default"}
            onClick={
              onRecheck
                ? (e) => {
                    e.stopPropagation();
                    onRecheck();
                  }
                : undefined
            }
          >
            <span className={cn("h-1.5 w-1.5 rounded-full", dotClass)} />
            {status.charAt(0).toUpperCase() + status.slice(1)}
          </Badge>
        }
      />
      <TooltipContent side="top" className="max-w-xs">
        <div className="mb-1 font-semibold">{t("mcpServers.serverCard.healthChip.health", { status })}</div>
        {status === "reachable" && <div className="mb-1 text-xs">{t(MCP_REACHABLE_DESCRIPTION)}</div>}
        {lastCheck && (
          <div className="mb-1 text-xs">
            {t("mcpServers.serverCard.healthChip.lastCheck", {
              time: displayTimestamp(new Date(lastCheck), locale.language),
            })}
          </div>
        )}
        {error && (
          <div className="text-xs">
            <div className="mb-1 font-medium">{t("mcpServers.serverCard.healthChip.error")}</div>
            <div className="wrap-break-word">{error}</div>
          </div>
        )}
        {!hasHealthData && <div className="text-xs">{t("mcpServers.serverCard.healthChip.noData")}</div>}
        {onRecheck && <div className="mt-1 text-xs">{t("mcpServers.serverCard.healthChip.clickToRecheck")}</div>}
      </TooltipContent>
    </Tooltip>
  );
};

const UserFieldsRow: FC<{ onUpdate?: () => void }> = ({ onUpdate }) => {
  const { t } = useTranslation();
  return (
    <div className="flex items-center justify-between gap-2 text-xs">
      <span className="text-muted-foreground">{t("mcpServers.serverCard.userFieldsRow.label")}</span>
      <div className="flex items-center gap-2">
        <Badge variant="outline">
          <Check /> {t("mcpServers.serverCard.userFieldsRow.set")}
        </Badge>
        {onUpdate && (
          <Button
            variant="link"
            size="sm"
            onClick={(e) => {
              stop(e);
              onUpdate();
            }}
          >
            {t("mcpServers.serverCard.userFieldsRow.update")}
          </Button>
        )}
      </div>
    </div>
  );
};

interface ByokRowProps {
  connected: boolean;
  onConnect?: () => void;
}

const ByokRow: FC<ByokRowProps> = ({ connected, onConnect }) => {
  const { t } = useTranslation();
  if (connected) {
    return (
      <div className="flex items-center justify-between gap-2 text-xs">
        <span className="text-muted-foreground">{t("mcpServers.serverCard.byokRow.label")}</span>
        <div className="flex items-center gap-2">
          <Badge variant="outline">
            <Check /> {t("mcpServers.serverCard.byokRow.connected")}
          </Badge>
          {onConnect && (
            <Button
              variant="link"
              size="sm"
              onClick={(e) => {
                stop(e);
                onConnect();
              }}
            >
              {t("mcpServers.serverCard.byokRow.update")}
            </Button>
          )}
        </div>
      </div>
    );
  }
  return (
    <div className="flex items-center justify-between gap-2 text-xs">
      <span className="text-muted-foreground">{t("mcpServers.serverCard.byokRow.label")}</span>
      {onConnect ? (
        <Button
          size="sm"
          onClick={(e) => {
            stop(e);
            onConnect();
          }}
        >
          {t("mcpServers.serverCard.byokRow.connect")}
        </Button>
      ) : (
        <span className="text-muted-foreground">—</span>
      )}
    </div>
  );
};

export default MCPServerCard;
