import { useQuery } from "@tanstack/react-query";
import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import type { DiscoverMCPServersResponse, MCPServer } from "@/components/mcp_tools/types";
import { fetchDiscoverableMCPServers } from "@/components/networking";
import { buttonVariants } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { useReturnedGitHubApp } from "./githubApp";
import { VendorClientDialog } from "./VendorClientDialog";

interface VendorClientSetupOptions {
  accessToken: string | null;
  /** Undefined until the list has loaded. */
  servers: MCPServer[] | undefined;
  canEdit: boolean;
  onSaved: () => Promise<unknown>;
}

const GitHubInstallDialog: React.FC<{ installUrl: string | null; onClose: () => void }> = ({ installUrl, onClose }) => {
  const { t } = useTranslation();
  if (!installUrl) return null;
  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t("mcpServers.vendorClient.github.install")}</DialogTitle>
        </DialogHeader>
        <p className="text-sm text-muted-foreground">{t("mcpServers.vendorClient.github.installDescription")}</p>
        <a className={buttonVariants()} href={installUrl} target="_blank" rel="noreferrer">
          {t("mcpServers.vendorClient.github.install")}
        </a>
      </DialogContent>
    </Dialog>
  );
};

/** The servers that take `vendor`'s client. Config file servers cannot be edited. */
const serversOf = (
  servers: MCPServer[] | undefined,
  // GitHub's catalog entry is named after the vendor, so a returned app is saved even before the catalog loads
  vendorOf: (server: MCPServer) => string | null | undefined,
  vendor: string | undefined,
) => (servers ?? []).filter((server) => !server.is_config && vendorOf(server) === vendor);

/** Adding one vendor's OAuth client to every server that lacks it. `dialog` is the dialog to render. */
export const useVendorClientSetup = ({ accessToken, servers, canEdit, onSaved }: VendorClientSetupOptions) => {
  const [chosen, setChosen] = useState<{ vendor: string; vendorName: string } | null>(null);
  const vendor = chosen?.vendor;
  const [installUrl, setInstallUrl] = useState<string | null>(null);
  const { app, forgetApp } = useReturnedGitHubApp(canEdit);
  const needsCatalog = chosen !== null || Boolean(servers?.some((server) => server.needs_oauth_client));
  const { data: catalog } = useQuery<DiscoverMCPServersResponse>({
    queryKey: ["discoverableMCPServers"],
    queryFn: () => fetchDiscoverableMCPServers(accessToken as string),
    enabled: canEdit && accessToken !== null && needsCatalog,
  });

  const presetOf = (server: MCPServer) => catalog?.servers.find((preset) => preset.name === server.needs_oauth_client);
  const clientOf = (server: MCPServer) => presetOf(server)?.oauth_client;
  const opened = app ? "github" : vendor;
  const missing = serversOf(servers, (server) => clientOf(server)?.vendor ?? server.needs_oauth_client, opened);
  const vendorName = app ? "GitHub" : chosen?.vendorName;

  const open = (client: { vendor: string; vendor_name: string }) =>
    setChosen({ vendor: client.vendor, vendorName: client.vendor_name });

  const addClientFor = (server: MCPServer) => {
    const client = clientOf(server);
    if (!canEdit || !client) return undefined;
    // The name is kept with the choice: the list it came from empties once the client is saved
    return () => open(client);
  };

  const close = () => {
    setChosen(null);
    forgetApp();
  };
  const finish = (clientId: string) => {
    if (app?.client_id === clientId) setInstallUrl(app.installUrl);
    close();
  };

  const isReady = Boolean(app || catalog);
  const dialog =
    canEdit && accessToken && servers ? (
      <>
        {/* Before the catalog loads, only a returned app knows which servers are its vendor's */}
        {opened && isReady && (
          <VendorClientDialog
            key={`${opened} ${app?.client_id ?? ""}`}
            accessToken={accessToken}
            vendor={opened}
            vendorName={vendorName ?? opened}
            callbackUrl={catalog?.oauth_callback_url}
            presetOf={presetOf}
            servers={missing}
            createdClient={app && { client_id: app.client_id, client_secret: app.client_secret }}
            onSaved={onSaved}
            onFinished={finish}
            onClose={close}
          />
        )}
        <GitHubInstallDialog installUrl={installUrl} onClose={() => setInstallUrl(null)} />
      </>
    ) : null;

  return { addClientFor, open, dialog };
};
