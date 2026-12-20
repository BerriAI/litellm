import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { serverTitle } from "@/components/mcp_tools/MCPServerIdentity";
import type { MCPServer } from "@/components/mcp_tools/types";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { mcpVendorNames } from "@/i18n/untranslated/productNames";
import { toast } from "@/lib/toast";
import { saveVendorClient } from "./saveVendorClient";

interface VendorClientDialogProps {
  accessToken: string;
  vendor: string;
  servers: MCPServer[];
  onSaved: () => Promise<unknown>;
  onClose: () => void;
}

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
  const [isSaving, setIsSaving] = useState(false);
  const [failed, setFailed] = useState<MCPServer[]>([]);
  const [isPartlySaved, setIsPartlySaved] = useState(false);

  const vendorName = mcpVendorNames[vendor] ?? vendor;
  const isComplete = [clientId, clientSecret].every((value) => value.trim() !== "");

  const attempted = failed.length > 0 ? failed : servers;

  const handleSave = async (event: React.FormEvent) => {
    event.preventDefault();
    setIsSaving(true);
    const client = { client_id: clientId, client_secret: clientSecret };
    const unsaved = await saveVendorClient(accessToken, attempted, client);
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
          <fieldset className="space-y-4" disabled={isSaving || isPartlySaved}>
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
