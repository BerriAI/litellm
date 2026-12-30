import React, { useEffect, useRef, useState } from "react";
import { useController, useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { PasswordInput } from "@/components/shared/PasswordInput";
import {
  type DiscoverableMCPServer,
  isRefusal,
  type MCPServer,
  mcpServerDisplayName,
} from "@/components/mcp_tools/types";
import { fetchMCPServers, updateMCPServer } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useZodForm } from "@/lib/forms/useZodForm";
import { toast } from "@/lib/toast";
import { toVendorClientUpdate } from "./mapper";
import { vendorClientSchema, type VendorClientValues } from "./schema";
import { VendorSetupStep } from "./VendorSetupStep";

interface VendorClientDialogProps {
  accessToken: string;
  vendor: string;
  vendorName: string;
  callbackUrl: string | undefined;
  presetOf: (server: MCPServer) => DiscoverableMCPServer | undefined;
  servers: MCPServer[];
  /** A client the vendor just made for us. It is saved at once. */
  createdClient: VendorClient | null;
  onSaved: () => Promise<unknown>;
  onFinished: (clientId: string) => void;
  onClose: () => void;
}

interface VendorClient {
  client_id: string;
  client_secret: string;
}

const TENANT_ID_PATTERN = "\\s*[\\w.\\-]+\\s*";

const serversNamed = async (accessToken: string, ids: Set<string>): Promise<MCPServer[]> => {
  const current: MCPServer[] = await fetchMCPServers(accessToken);
  return current.filter((server) => ids.has(server.server_id));
};

/** A lost reply does not say what happened, so the list does. One moved to another entry meanwhile is left out. */
const withoutAClient = async (accessToken: string, servers: MCPServer[]) => {
  const ids = new Set(servers.map((server) => server.server_id));
  const listed = await serversNamed(accessToken, ids).catch(() => []);
  const now = new Map(listed.map((server) => [server.server_id, server]));
  return servers.filter((server) => {
    const current = now.get(server.server_id);
    return !current || current.needs_oauth_client === server.needs_oauth_client;
  });
};

/**
 * Reads the list again first, so a client someone else saved meanwhile is `kept`, and a server moved to another
 * catalog entry is not sent this vendor's secret. `unsaved` still has no client, and `mayBeSaved` says whether the
 * gateway may already hold this one on some server.
 */
const saveVendorClient = async (
  accessToken: string,
  servers: MCPServer[],
  requestFor: (server: MCPServer) => object,
) => {
  const ids = new Set(servers.map((server) => server.server_id));
  let current: MCPServer[];
  try {
    current = await serversNamed(accessToken, ids);
  } catch {
    return { unsaved: servers, kept: [], mayBeSaved: false, sent: 0, reason: undefined };
  }
  const opened = new Map(servers.map((server) => [server.server_id, server]));
  const missing = current.filter(
    (server) => server.needs_oauth_client === opened.get(server.server_id)?.needs_oauth_client,
  );
  const outcomes = await Promise.allSettled(missing.map((server) => updateMCPServer(accessToken, requestFor(server))));
  const rejected = missing.filter((_, index) => outcomes[index].status === "rejected");
  const errors = outcomes.flatMap((outcome) => (outcome.status === "rejected" ? [outcome.reason] : []));
  const isUncertain = errors.some((error) => !isRefusal(error));
  return {
    unsaved: isUncertain ? await withoutAClient(accessToken, rejected) : rejected,
    kept: current.filter((server) => !server.needs_oauth_client && server.url === opened.get(server.server_id)?.url),
    mayBeSaved: isUncertain || errors.length < outcomes.length,
    sent: missing.length,
    reason: errors.find(isRefusal)?.message,
  };
};

const titles = (servers: MCPServer[]) => servers.map((server) => mcpServerDisplayName(server)).join(", ");

interface SaveProblemsProps {
  failed: MCPServer[];
  reason: string | undefined;
  /** Set once closing needs a confirmation; calling it throws the unsaved client away. */
  onDiscard?: () => void;
}

const SaveProblems: React.FC<SaveProblemsProps> = ({ failed, reason, onDiscard }) => {
  const { t } = useTranslation();
  return (
    <>
      {failed.length > 0 && (
        <Alert variant="error">
          <AlertDescription>
            {t("mcpServers.vendorClient.saveFailed", { servers: titles(failed) })}
            {reason && <span className="block">{reason}</span>}
          </AlertDescription>
        </Alert>
      )}
      {onDiscard && (
        <Alert variant="warning">
          <AlertDescription>
            {t("mcpServers.vendorClient.onlyCopy")}
            <Button type="button" variant="link" size="sm" onClick={onDiscard}>
              {t("mcpServers.vendorClient.discard")}
            </Button>
          </AlertDescription>
        </Alert>
      )}
    </>
  );
};

interface UsedByProps {
  servers: MCPServer[];
  isSaving: boolean;
  vendorName: string;
  /** Set when the client on screen is a new app, which the vendor shows only once. */
  isNewApp: boolean;
}

/** The servers the client goes to, or that none is left to take it. */
const UsedBy: React.FC<UsedByProps> = ({ servers, isSaving, vendorName, isNewApp }) => {
  const { t } = useTranslation();
  const isListed = servers.length > 0 || isSaving;
  return (
    <p className="text-sm text-muted-foreground">
      {isListed
        ? t("mcpServers.vendorClient.appliesTo", { servers: titles(servers) })
        : t("mcpServers.vendorClient.nothingMissing", { vendor: vendorName })}
      {!isListed && isNewApp && ` ${t("mcpServers.vendorClient.useNewApp")}`}
    </p>
  );
};

export const VendorClientDialog: React.FC<VendorClientDialogProps> = ({
  accessToken,
  vendor,
  vendorName,
  callbackUrl,
  presetOf,
  servers,
  createdClient,
  onSaved,
  onFinished,
  onClose,
}) => {
  const { t } = useTranslation();
  const needsTenant = vendor === "microsoft";
  const schema = vendorClientSchema(needsTenant);
  const { control, getValues, handleSubmit } = useZodForm(schema, {
    defaultValues: {
      tenantId: "",
      clientId: createdClient?.client_id ?? "",
      clientSecret: createdClient?.client_secret ?? "",
    },
  });
  const { field: tenantId } = useController({ control, name: "tenantId" });
  const { field: clientId } = useController({ control, name: "clientId" });
  const { field: clientSecret } = useController({ control, name: "clientSecret" });
  const isComplete = schema.safeParse(useWatch({ control })).success;
  const [isSaving, setIsSaving] = useState(false);
  const [failed, setFailed] = useState<MCPServer[]>([]);
  const [reason, setReason] = useState<string>();
  const [isLocked, setIsLocked] = useState(false);
  const [isConfirmingClose, setIsConfirmingClose] = useState(false);

  const presets = servers.flatMap((server) => presetOf(server) ?? []);
  const attempted = failed.length > 0 ? failed : servers;

  const isInFlight = useRef(false);
  const save = async (values: VendorClientValues) => {
    if (isInFlight.current) return;
    isInFlight.current = true;
    setIsSaving(true);
    const { unsaved, kept, mayBeSaved, sent, reason } = await saveVendorClient(accessToken, attempted, (server) =>
      toVendorClientUpdate(values, needsTenant, server, presetOf(server)),
    );
    setFailed(unsaved);
    setReason(reason);
    // A client the gateway may already hold has to be the one a retry sends
    if (unsaved.length > 0 && mayBeSaved) setIsLocked(true);
    await onSaved();
    setIsSaving(false);
    isInFlight.current = false;
    if (unsaved.length > 0) return;
    // While the fields are locked, a client found on a server is the one whose reply was lost
    if (!isLocked && kept.length > 0) {
      toast.info(t("mcpServers.vendorClient.keptExisting", { servers: titles(kept) }));
    }
    if (!isLocked && sent === 0) {
      // With nothing kept either, the servers are gone, and the dialog stays to say so. A new app stays anyway
      if (!createdClient && kept.length > 0) onClose();
      return;
    }
    toast.success(t("mcpServers.vendorClient.saved", { vendor: vendorName }));
    onFinished(values.clientId.trim());
  };

  const hasStarted = useRef(false);
  useEffect(() => {
    if (!createdClient || hasStarted.current) return;
    hasStarted.current = true;
    void save(getValues());
  });

  const named = servers.length > 0 ? servers : failed;
  // GitHub gives a new app's secret once. A saved app closes the dialog, so one still shown here is saved nowhere
  const holdsOnlyCopy = createdClient !== null;
  const requestClose = () => (holdsOnlyCopy ? setIsConfirmingClose(true) : onClose());

  return (
    <Dialog open onOpenChange={(open) => !open && !isSaving && requestClose()}>
      <DialogContent className="max-h-[95vh] overflow-y-auto sm:max-w-xl">
        <DialogHeader>
          <DialogTitle>{t("mcpServers.vendorClient.title", { vendor: vendorName })}</DialogTitle>
        </DialogHeader>
        <form className="min-w-0 space-y-4" onSubmit={(event) => void handleSubmit(save)(event)}>
          <UsedBy servers={named} isSaving={isSaving} vendorName={vendorName} isNewApp={createdClient !== null} />
          {callbackUrl && !createdClient && (
            <VendorSetupStep vendor={vendor} vendorName={vendorName} callbackUrl={callbackUrl} presets={presets} />
          )}
          <fieldset className="space-y-4" disabled={isSaving || isLocked}>
            {needsTenant && (
              <div className="space-y-2">
                <Label htmlFor="vendor-tenant-id">{t("mcpServers.vendorClient.microsoft.tenantId")}</Label>
                <Input
                  id="vendor-tenant-id"
                  autoFocus
                  autoComplete="off"
                  pattern={TENANT_ID_PATTERN}
                  title={t("mcpServers.vendorClient.microsoft.tenantFormat")}
                  value={tenantId.value}
                  onChange={tenantId.onChange}
                />
              </div>
            )}
            <div className="space-y-2">
              <Label htmlFor="vendor-client-id">{t("mcpServers.vendorClient.clientId")}</Label>
              <Input
                id="vendor-client-id"
                autoFocus={!needsTenant}
                autoComplete="off"
                value={clientId.value}
                onChange={clientId.onChange}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="vendor-client-secret">{t("mcpServers.vendorClient.clientSecret")}</Label>
              <PasswordInput
                id="vendor-client-secret"
                autoComplete="off"
                value={clientSecret.value}
                onChange={clientSecret.onChange}
              />
            </div>
          </fieldset>
          <SaveProblems failed={failed} reason={reason} onDiscard={isConfirmingClose ? onClose : undefined} />
          <div className="flex justify-end gap-2">
            <Button type="button" variant="outline" disabled={isSaving} onClick={requestClose}>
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
