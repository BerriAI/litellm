"use client";

import { useCallback, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Search } from "lucide-react";
import { useTranslation } from "react-i18next";
import Link from "next/link";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import {
  AlertDialog,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog";
import {
  deleteMCPOAuthUserCredential,
  fetchMCPServers,
  getMCPOAuthUserCredentialStatus,
  listMCPUserEnvVarStatus,
} from "@/components/networking";
import { useUserMcpOAuthFlow } from "@/hooks/useUserMcpOAuthFlow";
import { mcpServersKeys } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { toast } from "@/lib/toast";
import { uiHref } from "@/utils/uiHref";
import { MCPServerDescription, MCPServerIcon, serverTitle } from "./MCPServerIdentity";
import { getMcpOAuthMode, isUnsupportedOnGatewayConnect, type MCPServer } from "./types";
import { ByokCredentialModal } from "./ByokCredentialModal";

type Viewer = { accessToken: string; userId: string };
type ConnectionProps = Viewer & { server: MCPServer };

export function usePersonalMCPServers({ accessToken, userId }: Viewer, enabled = true) {
  return useQuery<MCPServer[]>({
    queryKey: mcpServersKeys.list({ filters: { connectedAppView: true, userId } }),
    queryFn: async () => {
      const result = await fetchMCPServers(accessToken, undefined, true);
      const list: MCPServer[] = Array.isArray(result) ? result : result.data;
      return list.filter(
        (s) => s.connected_app_reachable !== false && (!s.approval_status || s.approval_status === "active"),
      );
    },
    enabled: enabled && !!accessToken && !!userId,
  });
}

export function PersonalMCPSignIn({ server, accessToken, userId }: ConnectionProps) {
  const { t } = useTranslation();
  const name = serverTitle(server);
  const client = useQueryClient();
  const [confirm, setConfirm] = useState(false);
  const id = server.server_id;
  const credential = useQuery({
    queryKey: ["mcpOauthUserCredStatus", id, userId],
    queryFn: () => getMCPOAuthUserCredentialStatus(accessToken, id),
    staleTime: 30000,
  });
  const refresh = useCallback(() => {
    void client.invalidateQueries({ queryKey: ["mcpOauthUserCredStatus", id, userId] });
    void client.invalidateQueries({ queryKey: ["mcpTools", id] });
  }, [client, id, userId]);
  const oauthOptions = {
    accessToken,
    serverId: id,
    serverAlias: server.alias || server.server_name,
    onSuccess: refresh,
  };
  const flow = useUserMcpOAuthFlow(oauthOptions);
  const disconnect = useMutation({
    mutationFn: () => deleteMCPOAuthUserCredential(accessToken, id),
    onSuccess: () => {
      setConfirm(false);
      refresh();
    },
    onError: () => toast.error(t("mcpServers.agentSetup.disconnectFailed")),
  });
  if (credential.isPending) return <Skeleton className="h-7 w-20" />;
  if (credential.isError)
    return (
      <Button size="sm" variant="outline" onClick={() => credential.refetch()}>
        {t("mcpServers.agentSetup.retryStatus")}
      </Button>
    );
  const saved = credential.data?.has_credential;
  const expired = credential.data?.is_expired;
  const working = flow.status === "authorizing" || flow.status === "exchanging";
  const signInLabel = saved ? t("chat.page.reconnect") : t("mcpServers.agentSetup.signInTo", { name });
  return (
    <div className="flex flex-wrap items-center gap-2">
      {saved && (
        <span className="inline-flex items-center gap-1 text-sm">
          <Check className="size-4 text-success" />
          {t(expired ? "mcpServers.agentSetup.accountSaved" : "mcpServers.agentSetup.accountReady")}
        </span>
      )}
      {(!saved || expired) && (
        <Button size="sm" variant="outline" onClick={flow.startOAuthFlow} disabled={working}>
          {working ? t("chat.mcpAppsPanel.connecting") : signInLabel}
        </Button>
      )}
      {saved && (
        <AlertDialog open={confirm} onOpenChange={setConfirm}>
          <AlertDialogTrigger render={<Button variant="ghost" size="sm" />}>
            {t("chat.mcpAppsPanel.disconnect")}
          </AlertDialogTrigger>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>{t("mcpServers.agentSetup.disconnectTitle", { name })}</AlertDialogTitle>
              <AlertDialogDescription>
                {t("mcpServers.agentSetup.disconnectDescription", { name })}
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{t("mcpServers.servers.deleteDialog.cancel")}</AlertDialogCancel>
              <Button variant="destructive" onClick={() => disconnect.mutate()} disabled={disconnect.isPending}>
                {t("chat.mcpAppsPanel.disconnect")}
              </Button>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
    </div>
  );
}

const serverHref = (server: MCPServer) => uiHref("mcp-servers/") + "?server=" + encodeURIComponent(server.server_id);

export function MyMCPConnections({ accessToken, userId }: Viewer) {
  const { t } = useTranslation();
  const [search, setSearch] = useState("");
  const [byok, setByok] = useState<MCPServer | null>(null);
  const servers = usePersonalMCPServers({ accessToken, userId });
  const env = useQuery({
    queryKey: ["mcpUserEnvVarStatus", userId],
    queryFn: () => listMCPUserEnvVarStatus(accessToken),
    enabled: !!accessToken,
  });
  const visible = (servers.data ?? []).filter((s) =>
    [serverTitle(s), s.server_name, s.alias, s.description].some((v) =>
      v?.toLowerCase().includes(search.trim().toLowerCase()),
    ),
  );
  const connection = (server: MCPServer) => {
    if (isUnsupportedOnGatewayConnect(server.auth_type) || getMcpOAuthMode(server) === "passthrough")
      return <span>{t("chat.mcpAppsPanel.notSupported")}</span>;
    const missing = env.data?.find((s) => s.server_id === server.server_id)?.required.some((v) => !v.is_set);
    if (missing)
      return (
        <Link
          className={buttonVariants({ size: "sm", variant: "outline" })}
          href={uiHref("mcp-servers/") + "?fill_env_vars=" + encodeURIComponent(server.server_id)}
        >
          {t("mcpServers.agentSetup.setCredentials")}
        </Link>
      );
    if (server.is_byok)
      return (
        <Button size="sm" variant="outline" onClick={() => setByok(server)}>
          {t(
            server.has_user_credential
              ? "mcpServers.serverCard.byokRow.update"
              : "mcpServers.serverCard.byokRow.connect",
          )}
        </Button>
      );
    if (getMcpOAuthMode(server) === "authorization_code")
      return <PersonalMCPSignIn server={server} accessToken={accessToken} userId={userId} />;
    return <span>{t("mcpServers.agentSetup.gatewayAccess")}</span>;
  };
  const serverList = () => {
    if (servers.isPending) return <Skeleton className="h-20 w-full" />;
    if (servers.isError) return <p role="alert">{t("chat.mcpAppsPanel.empty.loadFailed")}</p>;
    if (visible.length === 0)
      return (
        <p className="py-6 text-sm text-muted-foreground">
          {t(search ? "chat.mcpAppsPanel.empty.noMatch" : "mcpServers.agentSetup.emptyPersonal")}
        </p>
      );
    return (
      <ul className="divide-y overflow-hidden rounded-md border bg-card">
        {visible.map((server) => (
          <li key={server.server_id} className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
            <Link
              href={serverHref(server)}
              className="flex min-w-0 flex-1 items-center gap-3 rounded-sm hover:underline"
            >
              <MCPServerIcon server={server} className="size-6 shrink-0 object-contain" />
              <div className="min-w-0">
                <span className="text-sm font-medium">{serverTitle(server)}</span>
                <p className="truncate text-xs text-muted-foreground">
                  <MCPServerDescription server={server} />
                </p>
              </div>
            </Link>
            <div className="text-xs text-muted-foreground">{connection(server)}</div>
          </li>
        ))}
      </ul>
    );
  };
  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="mb-1 text-2xl font-semibold tracking-tight">{t("mcpServers.agentSetup.myTitle")}</h1>
          <p className="text-sm text-muted-foreground">{t("mcpServers.agentSetup.mySubtitle")}</p>
        </div>
        <Link href={uiHref("mcp-servers/") + "?tab=connect"} className={buttonVariants()}>
          {t("mcpServers.agentSetup.connectClient")}
        </Link>
      </div>
      <div className="relative max-w-sm">
        <Search aria-hidden className="absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
        <Input
          aria-label={t("chat.mcpAppsPanel.searchPlaceholder")}
          placeholder={t("chat.mcpAppsPanel.searchPlaceholder")}
          className="pl-9"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      {serverList()}
      {byok && (
        <ByokCredentialModal
          server={byok}
          open
          onClose={() => setByok(null)}
          onSuccess={() => {
            void servers.refetch();
          }}
        />
      )}
    </section>
  );
}
