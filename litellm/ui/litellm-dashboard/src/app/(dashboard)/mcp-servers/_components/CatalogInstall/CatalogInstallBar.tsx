import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { installMCPServers } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { toast } from "@/lib/toast";
import { ImportResult } from "../ImportMCPServers/ImportResult";
import type { MCPConnectorImportResponse } from "../ImportMCPServers/mapper";
import { toggled } from "./request";

interface CatalogInstallBarProps {
  accessToken: string;
  selected: ReadonlySet<string>;
  onSelectedChange: React.Dispatch<React.SetStateAction<ReadonlySet<string>>>;
  isAdding: boolean;
  onAddingChange: (isAdding: boolean) => void;
  onInstalled: () => void;
  onClose: () => void;
}

export const CatalogInstallBar: React.FC<CatalogInstallBarProps> = ({
  accessToken,
  selected,
  onSelectedChange,
  isAdding,
  onAddingChange,
  onInstalled,
  onClose,
}) => {
  const { t } = useTranslation();
  const [result, setResult] = useState<MCPConnectorImportResponse | null>(null);
  const [requestFailed, setRequestFailed] = useState(false);

  if (selected.size === 0 && result === null) return null;

  const handleAdd = async () => {
    onAddingChange(true);
    setRequestFailed(false);
    try {
      const response = await installMCPServers(accessToken, { servers: [...selected] });
      if (response.imported.length > 0) {
        toast.success(t("mcpServers.catalogInstall.added", { count: response.imported.length }));
        onInstalled();
      }
      if (response.skipped.length === 0 && response.errors.length === 0) {
        onClose();
        return;
      }
      setResult(response);
      const settled = [...response.imported, ...response.skipped].map((entry) => entry.name);
      onSelectedChange((current) => toggled(current, settled, false));
    } catch {
      setRequestFailed(true);
      onInstalled();
    } finally {
      onAddingChange(false);
    }
  };

  return (
    <div className="space-y-3 border-t border-border pt-4">
      {result && (
        <div className="max-h-40 overflow-y-auto">
          <ImportResult result={result} />
        </div>
      )}
      {requestFailed && (
        <Alert variant="error">
          <AlertDescription>{t("mcpServers.catalogInstall.requestFailed")}</AlertDescription>
        </Alert>
      )}
      <div className="flex items-center">
        <Button className="ml-auto" disabled={isAdding || selected.size === 0} onClick={handleAdd}>
          {isAdding
            ? t("mcpServers.catalogInstall.adding")
            : t("mcpServers.catalogInstall.add", { count: selected.size })}
        </Button>
      </div>
    </div>
  );
};
