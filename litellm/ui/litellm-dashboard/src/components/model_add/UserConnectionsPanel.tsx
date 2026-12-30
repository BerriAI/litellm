"use client";

import { useQueryClient } from "@tanstack/react-query";
import { useCallback, useState } from "react";
import { useTranslation } from "react-i18next";

import { userConnectionsKeys, useUserConnections } from "@/app/(dashboard)/hooks/credentials/useUserConnections";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import {
  claudeCodeConnectCall,
  type ClaudeCodeGrant,
  userConnectionDeleteCall,
  UserProviderConnection,
} from "@/components/networking";
import { Providers } from "@/components/provider_info_helpers";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import GithubCopilotConnectModal from "./GithubCopilotConnectModal";

const providerLabel = (provider: string): string =>
  Providers[provider.toUpperCase() as keyof typeof Providers] ??
  Object.entries(Providers).find(([key]) => key.toLowerCase() === provider.toLowerCase())?.[1] ??
  provider;

const isGatewayGrant = (connection: UserProviderConnection): boolean =>
  connection.auth_type === "claude_subscription_per_user";

export default function UserConnectionsPanel() {
  const { t } = useTranslation();
  const { accessToken } = useAuthorized();
  const queryClient = useQueryClient();
  const { data, isLoading, isError, refetch } = useUserConnections();
  const [connectingCredential, setConnectingCredential] = useState<string | null>(null);
  const [grant, setGrant] = useState<(ClaudeCodeGrant & { owner: string; credential: string }) | null>(null);
  const [issuing, setIssuing] = useState(false);
  const connectClaude = async (name: string) => {
    if (!accessToken || issuing) return;
    setIssuing(true);
    try {
      const result = await claudeCodeConnectCall(accessToken, name);
      setGrant({ ...result, owner: accessToken, credential: name });
      await refreshConnections();
    } catch (error) {
      toast.error(`${t("modelAdd.userConnectionsPanel.issueFailed")} ${extractProxyErrorMessage(error)}`);
    } finally {
      setIssuing(false);
    }
  };
  const connections: readonly UserProviderConnection[] = data?.connections ?? [];
  const showEmpty = !isLoading && !isError && connections.length === 0;

  const refreshConnections = useCallback(
    () => queryClient.invalidateQueries({ queryKey: userConnectionsKeys.all }),
    [queryClient],
  );

  const disconnect = async (credentialName: string) => {
    if (!accessToken) {
      return;
    }
    try {
      await userConnectionDeleteCall(accessToken, credentialName);
      toast.success(t("modelAdd.userConnectionsPanel.disconnected"));
      setGrant((shown) => (shown?.credential === credentialName ? null : shown));
      setConnectingCredential(null);
      await refreshConnections();
    } catch (error) {
      toast.error(t("modelAdd.userConnectionsPanel.disconnectFailed"));
    }
  };

  const connectedLabel = (connection: UserProviderConnection): string => {
    if (isGatewayGrant(connection)) {
      return t("modelAdd.userConnectionsPanel.granted");
    }
    if (connection.provider === "anthropic") {
      return t("modelAdd.userConnectionsPanel.claudeConnected");
    }
    return t("modelAdd.userConnectionsPanel.connectedAs", { login: connection.github_login });
  };

  const renderAction = (connection: UserProviderConnection) => {
    if (connection.connected) {
      return (
        <Button variant="outline" size="sm" onClick={() => disconnect(connection.credential_name)}>
          {t("modelAdd.userConnectionsPanel.disconnect")}
        </Button>
      );
    }
    if (isGatewayGrant(connection)) {
      return (
        <Button size="sm" disabled={issuing} onClick={() => connectClaude(connection.credential_name)}>
          {t("modelAdd.userConnectionsPanel.connect")}
        </Button>
      );
    }
    if (connection.provider === "anthropic") {
      return <span>{t("modelAdd.userConnectionsPanel.claudeConnect")}</span>;
    }
    return (
      <Button size="sm" onClick={() => setConnectingCredential(connection.credential_name)}>
        {t("modelAdd.userConnectionsPanel.connect")}
      </Button>
    );
  };

  return (
    <section className="mx-auto flex w-full flex-col gap-3 p-2">
      <div>
        <h3 className="text-base font-semibold">{t("modelAdd.userConnectionsPanel.title")}</h3>
        <p className="text-sm text-muted-foreground">{t("modelAdd.userConnectionsPanel.description")}</p>
      </div>
      {grant && grant.owner === accessToken && (
        <div className="space-y-2 rounded-md border p-3">
          <ol className="list-decimal space-y-3 pl-5 text-sm">
            <li>{t("modelAdd.userConnectionsPanel.stepSignIn")}</li>
            <li>
              {t("modelAdd.userConnectionsPanel.stepBaseUrl")}
              <code className="block break-all">ANTHROPIC_BASE_URL=&lt;gateway&gt;{grant.base_path}</code>
            </li>
            <li className="space-y-2">
              {t("modelAdd.userConnectionsPanel.stepHeaders")}
              <code className="block">x-litellm-api-key: &lt;your LiteLLM key&gt;</code>
              <p className="text-muted-foreground">{t("modelAdd.userConnectionsPanel.keyHelp")}</p>
              <label className="block">
                x-litellm-claude-connection-token
                <input
                  type="password"
                  autoComplete="off"
                  readOnly
                  className="block w-full"
                  value={grant.connection_token}
                  onFocus={(event) => event.target.select()}
                />
              </label>
              <p className="text-muted-foreground">{t("modelAdd.userConnectionsPanel.tokenHelp")}</p>
            </li>
          </ol>
          <Button variant="outline" onClick={() => setGrant(null)}>
            {t("modelAdd.userConnectionsPanel.done")}
          </Button>
        </div>
      )}
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>{t("modelAdd.userConnectionsPanel.credential")}</TableHead>
            <TableHead>{t("modelAdd.userConnectionsPanel.provider")}</TableHead>
            <TableHead>{t("modelAdd.userConnectionsPanel.status")}</TableHead>
            <TableHead className="text-right">{t("modelAdd.userConnectionsPanel.actions")}</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {isLoading && (
            <TableRow>
              <TableCell colSpan={4} className="text-sm text-muted-foreground">
                {t("modelAdd.userConnectionsPanel.loading")}
              </TableCell>
            </TableRow>
          )}
          {isError && (
            <TableRow>
              <TableCell colSpan={4} className="text-sm">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-muted-foreground">{t("modelAdd.userConnectionsPanel.loadFailed")}</span>
                  <Button variant="outline" size="sm" onClick={() => refetch()}>
                    {t("modelAdd.userConnectionsPanel.retry")}
                  </Button>
                </div>
              </TableCell>
            </TableRow>
          )}
          {showEmpty && (
            <TableRow>
              <TableCell colSpan={4} className="text-sm text-muted-foreground">
                {t("modelAdd.userConnectionsPanel.empty")}
              </TableCell>
            </TableRow>
          )}
          {connections.map((connection) => (
            <TableRow key={connection.credential_name}>
              <TableCell>{connection.credential_name}</TableCell>
              <TableCell>{providerLabel(connection.provider)}</TableCell>
              <TableCell>
                {connection.connected ? (
                  <Badge>{connectedLabel(connection)}</Badge>
                ) : (
                  <Badge variant="outline">{t("modelAdd.userConnectionsPanel.notConnected")}</Badge>
                )}
              </TableCell>
              <TableCell className="text-right">{renderAction(connection)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      {connectingCredential !== null && (
        <GithubCopilotConnectModal
          credentialName={connectingCredential}
          onClose={() => setConnectingCredential(null)}
          onConnected={refreshConnections}
          onDisconnect={() => disconnect(connectingCredential)}
        />
      )}
    </section>
  );
}
