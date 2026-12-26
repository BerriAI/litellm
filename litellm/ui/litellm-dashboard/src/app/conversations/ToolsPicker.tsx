"use client";

import { ChevronDown, LayoutGrid, Loader2 } from "lucide-react";
import { useCallback, useState } from "react";
import { useTranslation } from "react-i18next";

import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { pendingUserMcpOAuthServerId, useUserMcpOAuthFlow } from "@/hooks/useUserMcpOAuthFlow";
import type { HttpMethod } from "@/lib/http/client";
import { uiHref } from "@/utils/uiHref";
import { MCPServerIcon, type MCPServerChoice } from "./ToolCalls";

function OAuthServerConnectButton({
  server,
  accessToken,
  onConnected,
}: {
  server: MCPServerChoice;
  accessToken: string | null;
  onConnected: () => void;
}) {
  const { t } = useTranslation();
  const flowOptions = {
    accessToken: accessToken ?? "",
    serverId: server.id,
    serverAlias: server.name,
    onSuccess: onConnected,
  };
  const { startOAuthFlow, status } = useUserMcpOAuthFlow(flowOptions);
  const loading = status === "authorizing" || status === "exchanging";
  return (
    <Button
      type="button"
      variant="secondary"
      size="xs"
      disabled={loading || !accessToken}
      aria-label={t("conversationChat.connectServer", { name: server.name })}
      onClick={() => void startOAuthFlow()}
    >
      {loading && <Loader2 className="animate-spin" />}
      {loading ? t("chat.mcpAppsPanel.connecting") : t("chat.mcpAppsPanel.connect")}
    </Button>
  );
}

export function useConversationMcpOAuth({
  accessToken,
  request,
  prefix,
  onServersUpdated,
  onServerDisconnected,
  onError,
}: {
  accessToken: string | null;
  request: <T>(path: string, method?: HttpMethod, body?: object) => Promise<T>;
  prefix: string;
  onServersUpdated: (servers: MCPServerChoice[]) => void;
  onServerDisconnected: (serverId: string) => void;
  onError: (message: string) => void;
}) {
  const [disconnectingIds, setDisconnectingIds] = useState<ReadonlySet<string>>(() => new Set());
  const [returningOAuthServerId] = useState(() => pendingUserMcpOAuthServerId() ?? "");

  const handleOAuthConnected = useCallback(() => {
    if (typeof window !== "undefined") {
      const url = new URL(window.location.href);
      if (url.searchParams.has("mcpOauthReturn")) {
        url.searchParams.delete("mcpOauthReturn");
        window.history.replaceState({}, "", url.toString());
      }
    }
    if (!accessToken) return;
    void request<MCPServerChoice[]>(`${prefix}/mcp-servers`)
      .then(onServersUpdated)
      .catch(() => {});
  }, [accessToken, onServersUpdated, prefix, request]);

  const resumeOptions = {
    accessToken: accessToken ?? "",
    serverId: returningOAuthServerId,
    onSuccess: handleOAuthConnected,
  };
  useUserMcpOAuthFlow(resumeOptions);

  const disconnectServer = useCallback(
    (serverId: string) => {
      if (!accessToken) return;
      setDisconnectingIds((current) => new Set([...current, serverId]));
      onError("");
      void request(`/v1/mcp/server/${encodeURIComponent(serverId)}/oauth-user-credential`, "DELETE")
        .then(() => {
          onServerDisconnected(serverId);
        })
        .catch((cause: unknown) => {
          onError(cause instanceof Error ? cause.message : "The Gateway request failed.");
        })
        .finally(() => {
          setDisconnectingIds((current) => {
            const next = new Set(current);
            next.delete(serverId);
            return next;
          });
        });
    },
    [accessToken, onError, onServerDisconnected, request],
  );

  return { disconnectingIds, handleOAuthConnected, disconnectServer };
}

export function ToolsPicker({
  servers,
  selected,
  onChange,
  disabled,
  accessToken,
  disconnectingIds,
  onConnected,
  onDisconnect,
}: {
  servers: MCPServerChoice[];
  selected: string[];
  onChange: (ids: string[]) => void;
  disabled: boolean;
  accessToken: string | null;
  disconnectingIds: ReadonlySet<string>;
  onConnected: () => void;
  onDisconnect: (serverId: string) => void;
}) {
  const { t } = useTranslation();
  if (!servers.length) return null;
  const selectedServers = servers.filter(({ id }) => selected.includes(id));
  return (
    <DropdownMenu>
      <DropdownMenuTrigger className="chat-picker-trigger" aria-label={t("conversationChat.tools")} disabled={disabled}>
        {selectedServers.length ? (
          <span className="flex max-w-24 flex-wrap gap-1">
            {selectedServers.map((server) => (
              <MCPServerIcon key={server.id} server={server} />
            ))}
          </span>
        ) : (
          <MCPServerIcon />
        )}
        {t("conversationChat.tools")}
        {selected.length > 0 && ` (${selected.length})`}
        <ChevronDown size={14} />
      </DropdownMenuTrigger>
      <DropdownMenuContent className="chat-picker-popup" side="top">
        {servers.map((server) => {
          if (server.requires_user_oauth && !server.oauth_connected) {
            return (
              <div key={server.id} className="flex items-center justify-between gap-2 rounded-md px-2 py-1.5 text-sm">
                <span className="flex min-w-0 items-center gap-2">
                  <MCPServerIcon server={server} />
                  <span className="truncate">{server.name}</span>
                </span>
                <OAuthServerConnectButton server={server} accessToken={accessToken} onConnected={onConnected} />
              </div>
            );
          }
          const checkbox = (
            <DropdownMenuCheckboxItem
              key={server.id}
              className={server.requires_user_oauth ? "flex-1" : undefined}
              checked={selected.includes(server.id)}
              disabled={!selected.includes(server.id) && selected.length >= 16}
              onCheckedChange={(checked) =>
                onChange(checked ? [...selected, server.id] : selected.filter((item) => item !== server.id))
              }
            >
              <MCPServerIcon server={server} />
              <span className="truncate">{server.name}</span>
            </DropdownMenuCheckboxItem>
          );
          if (!server.requires_user_oauth) return checkbox;
          return (
            <div key={server.id} className="flex items-center gap-1">
              {checkbox}
              <Button
                type="button"
                variant="ghost"
                size="xs"
                disabled={disconnectingIds.has(server.id)}
                aria-label={t("conversationChat.disconnectServer", { name: server.name })}
                onClick={() => onDisconnect(server.id)}
              >
                {t("chat.mcpAppsPanel.disconnect")}
              </Button>
            </div>
          );
        })}
        <DropdownMenuSeparator />
        <DropdownMenuItem render={<a href={uiHref("chat/integrations")} />}>
          <LayoutGrid size={14} />
          {t("conversationChat.manageIntegrations")}
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
