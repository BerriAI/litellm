"use client";

import { useCallback, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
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
} from "@/components/networking";
import { useUserMcpOAuthFlow } from "@/hooks/useUserMcpOAuthFlow";
import { mcpServersKeys } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { toast } from "@/lib/toast";
import { serverTitle } from "./MCPServerIdentity";
import type { MCPServer } from "./types";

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
