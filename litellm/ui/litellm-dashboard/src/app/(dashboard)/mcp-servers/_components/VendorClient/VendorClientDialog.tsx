import { useQuery } from "@tanstack/react-query";
import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import CopyButton from "@/components/shared/CopyButton";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { serverTitle } from "@/components/mcp_tools/MCPServerIdentity";
import type { DiscoverMCPServersResponse, MCPServer } from "@/components/mcp_tools/types";
import { fetchDiscoverableMCPServers } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { mcpVendorNames } from "@/i18n/untranslated/productNames";
import { toast } from "@/lib/toast";
import { microsoftEndpoints } from "./microsoft";
import { saveVendorClient } from "./saveVendorClient";
import { VendorSetupStep } from "./VendorSetupStep";

interface VendorClientDialogProps {
  accessToken: string;
  vendor: string;
  servers: MCPServer[];
  onSaved: () => Promise<unknown>;
  onClose: () => void;
}

const urlKey = (url: string | null | undefined) => {
  if (!url || !URL.canParse(url)) return null;
  const { origin, pathname, search } = new URL(url);
  return `${origin}${pathname.replace(/\/+$/, "")}${search}`;
};

const TENANT_ID_PATTERN = "\\s*[\\w.\\-]+\\s*";

const titles = (servers: MCPServer[]) => servers.map((server) => serverTitle(server)).join(", ");

export const VendorClientDialog: React.FC<VendorClientDialogProps> = ({
  accessToken,
  vendor,
  servers,
  onSaved,
  onClose,
}) => {
  const { t } = useTranslation();
  const [clientId, setClientId] = useState("");
  const [clientSecret, setClientSecret] = useState("");
  const [tenantId, setTenantId] = useState("");
  const [isSaving, setIsSaving] = useState(false);
  const [failed, setFailed] = useState<MCPServer[]>([]);
  const [isPartlySaved, setIsPartlySaved] = useState(false);
  const { data: catalog, refetch: loadCatalog } = useQuery<DiscoverMCPServersResponse>({
    queryKey: ["discoverableMCPServers"],
    queryFn: () => fetchDiscoverableMCPServers(accessToken),
  });

  const needsTenant = vendor === "microsoft";
  const required = needsTenant ? [tenantId, clientId, clientSecret] : [clientId, clientSecret];
  const isComplete = required.every((value) => value.trim() !== "");
  const vendorName = mcpVendorNames[vendor] ?? vendor;
  const urls = new Set(servers.map((server) => urlKey(server.url)));
  const presetsIn = (loaded: DiscoverMCPServersResponse | undefined) =>
    (loaded?.servers ?? []).filter((preset) => preset.oauth_client?.vendor === vendor && urls.has(urlKey(preset.url)));
  const presets = presetsIn(catalog);
  const callbackUrl = catalog?.oauth_callback_url;

  const attempted = failed.length > 0 ? failed : servers;

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    setIsSaving(true);
    const loaded = catalog ?? (needsTenant ? (await loadCatalog()).data : undefined);
    if (needsTenant && !loaded) {
      setFailed(attempted);
      setIsSaving(false);
      return;
    }
    const scopesFor = (server: MCPServer) =>
      presetsIn(loaded).find((preset) => urlKey(preset.url) === urlKey(server.url))?.oauth_client?.scopes;
    const client = { client_id: clientId, client_secret: clientSecret };
    const signIn = needsTenant ? { endpoints: microsoftEndpoints(tenantId), scopesFor } : null;
    const unsaved = await saveVendorClient(accessToken, attempted, client, signIn);
    setFailed(unsaved);
    // A save that failed may still have reached the gateway, so the retry has to send the same client
    if (unsaved.length > 0) setIsPartlySaved(true);
    await onSaved();
    setIsSaving(false);
    if (unsaved.length > 0) return;
    toast.success(t("mcpServers.vendorClient.saved", { vendor: vendorName }));
    onClose();
  };

  return (
    <Dialog open onOpenChange={(open) => !open && !isSaving && onClose()}>
      <DialogContent className="max-h-[95vh] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t("mcpServers.vendorClient.title", { vendor: vendorName })}</DialogTitle>
        </DialogHeader>
        <form className="min-w-0 space-y-4" onSubmit={handleSave}>
          <p className="text-sm text-muted-foreground">
            {t("mcpServers.vendorClient.appliesTo", { servers: titles(servers) })}
          </p>
          {callbackUrl && (
            <>
              <VendorSetupStep vendor={vendor} callbackUrl={callbackUrl} presets={presets} />
              <div className="space-y-1">
                <span className="text-sm font-medium">{t("mcpServers.vendorClient.callbackUrl")}</span>
                <div className="flex items-center gap-2">
                  <code className="text-xs break-all select-all">{callbackUrl}</code>
                  <CopyButton value={callbackUrl} label={t("mcpServers.vendorClient.copyCallback")} />
                </div>
              </div>
            </>
          )}
          <fieldset className="space-y-4" disabled={isSaving || isPartlySaved}>
            {needsTenant && (
              <div className="space-y-2">
                <Label htmlFor="vendor-tenant-id">{t("mcpServers.vendorClient.microsoft.tenantId")}</Label>
                <Input
                  id="vendor-tenant-id"
                  autoComplete="off"
                  pattern={TENANT_ID_PATTERN}
                  title={t("mcpServers.vendorClient.microsoft.tenantFormat")}
                  value={tenantId}
                  onChange={(event) => setTenantId(event.target.value)}
                />
              </div>
            )}
            <div className="space-y-2">
              <Label htmlFor="vendor-client-id">{t("mcpServers.vendorClient.clientId")}</Label>
              <Input
                id="vendor-client-id"
                autoComplete="off"
                value={clientId}
                onChange={(event) => setClientId(event.target.value)}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="vendor-client-secret">{t("mcpServers.vendorClient.clientSecret")}</Label>
              <PasswordInput
                id="vendor-client-secret"
                autoComplete="off"
                value={clientSecret}
                onChange={(event) => setClientSecret(event.target.value)}
              />
            </div>
          </fieldset>
          {failed.length > 0 && (
            <Alert variant="error">
              <AlertDescription>
                {t("mcpServers.vendorClient.saveFailed", { servers: titles(failed) })}
              </AlertDescription>
            </Alert>
          )}
          <div className="flex justify-end gap-2">
            <Button type="button" variant="outline" disabled={isSaving} onClick={onClose}>
              {t("mcpServers.vendorClient.cancel")}
            </Button>
            <Button type="submit" disabled={isSaving || !isComplete || attempted.length === 0}>
              {isSaving ? t("mcpServers.vendorClient.saving") : t("mcpServers.vendorClient.save")}
            </Button>
          </div>
        </form>
      </DialogContent>
    </Dialog>
  );
};
