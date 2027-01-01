import React, { useState } from "react";
import { useController } from "react-hook-form";
import { Trans, useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Textarea } from "@/components/ui/textarea";
import { Alert, AlertTitle } from "@/components/shared/Alert";
import { importMCPServers } from "@/components/networking";
import { useZodForm } from "@/lib/forms/useZodForm";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { mcpSubmitErrorReason } from "./duplicateServerCheck";
import { ImportResult } from "./ImportMCPServers/ImportResult";
import { type MCPConnectorImportResponse, parseConnectorConfig } from "./ImportMCPServers/mapper";
import { connectorImportSchema } from "./ImportMCPServers/schema";

interface ImportMCPServersProps {
  accessToken: string;
  open: boolean;
  onClose: () => void;
  onImported: () => void;
  showsRefusal?: boolean;
}

const PLACEHOLDER = `{
  "mcpServers": {
    "my_server": {
      "url": "https://example.com/mcp",
      "authorization_token": "..."
    }
  }
}`;

const ImportMCPServers: React.FC<ImportMCPServersProps> = ({
  accessToken,
  open,
  onClose,
  onImported,
  showsRefusal = false,
}) => {
  const { t } = useTranslation();
  const { control, getValues, reset } = useZodForm(connectorImportSchema, { defaultValues: { configText: "" } });
  const { field: configText } = useController({ control, name: "configText" });
  const [parseError, setParseError] = useState<string | null>(null);
  const [isImporting, setIsImporting] = useState(false);
  const [result, setResult] = useState<MCPConnectorImportResponse | null>(null);

  const handleClose = () => {
    reset();
    setParseError(null);
    setResult(null);
    onClose();
  };

  const handleImport = async () => {
    const draft = connectorImportSchema.safeParse(getValues());
    if (!draft.success) return;
    const parsed = parseConnectorConfig(draft.data.configText, t);
    if (!parsed.ok) {
      setParseError(parsed.error);
      return;
    }
    setParseError(null);
    setIsImporting(true);
    try {
      const response = (await importMCPServers(accessToken, parsed.payload)) as MCPConnectorImportResponse;
      setResult(response);
      if (response.imported.length > 0) {
        toast.success(t("mcpServers.importMcpServers.toasts.imported", { count: response.imported.length }));
        onImported();
      }
    } catch (error) {
      console.error("Failed to import MCP servers:", error);
      const refused = showsRefusal && error instanceof ApiError && error.status === 403;
      setParseError(refused ? mcpSubmitErrorReason(error) : t("mcpServers.importMcpServers.errors.requestFailed"));
    } finally {
      setIsImporting(false);
    }
  };

  return (
    <Dialog open={open} onOpenChange={(isOpen) => !isOpen && handleClose()}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>{t("mcpServers.importMcpServers.title")}</DialogTitle>
        </DialogHeader>
        <div className="space-y-4">
          <p className="text-sm text-muted-foreground">
            <Trans i18nKey="mcpServers.importMcpServers.description" components={{ code: <code /> }} />
          </p>
          <Textarea
            aria-label={t("mcpServers.importMcpServers.connectorJsonLabel")}
            value={configText.value}
            onChange={(e) => configText.onChange(e.target.value)}
            placeholder={PLACEHOLDER}
            rows={10}
            className="font-mono text-xs"
          />
          {parseError && (
            <Alert variant="destructive">
              <AlertTitle>{parseError}</AlertTitle>
            </Alert>
          )}
          {result && <ImportResult result={result} />}
          <div className="flex justify-end gap-2">
            <Button variant="outline" onClick={handleClose} disabled={isImporting}>
              {t("mcpServers.importMcpServers.close")}
            </Button>
            <Button onClick={handleImport} disabled={isImporting}>
              {isImporting ? t("mcpServers.importMcpServers.importing") : t("mcpServers.importMcpServers.import")}
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default ImportMCPServers;
