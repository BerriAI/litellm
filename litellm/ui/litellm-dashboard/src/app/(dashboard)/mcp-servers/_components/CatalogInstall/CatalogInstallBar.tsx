import React, { useState } from "react";
import { useTranslation } from "react-i18next";
import { Alert, AlertDescription } from "@/components/shared/Alert";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { installMCPServers } from "@/components/networking";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group";
import { toast } from "@/lib/toast";
import { ImportResult } from "../ImportMCPServers/ImportResult";
import type { MCPConnectorImportResponse } from "../ImportMCPServers/mapper";
import { type CatalogAccess, catalogInstallRequest, toggled } from "./request";

interface CatalogInstallBarProps {
  accessToken: string;
  selected: ReadonlySet<string>;
  onSelectedChange: React.Dispatch<React.SetStateAction<ReadonlySet<string>>>;
  isAdding: boolean;
  onAddingChange: (isAdding: boolean) => void;
  availableAccessGroups: string[];
  showProxyUrlWarning: boolean;
  onInstalled: () => void;
  onClose: () => void;
}

const ACCESS_CHOICES = [
  { value: "admins", labelKey: "mcpServers.catalogInstall.access.admins" },
  { value: "everyone", labelKey: "mcpServers.catalogInstall.access.everyone" },
  { value: "groups", labelKey: "mcpServers.catalogInstall.access.groups" },
] as const satisfies readonly { value: CatalogAccess; labelKey: string }[];

export const CatalogInstallBar: React.FC<CatalogInstallBarProps> = ({
  accessToken,
  selected,
  onSelectedChange,
  isAdding,
  onAddingChange,
  availableAccessGroups,
  showProxyUrlWarning,
  onInstalled,
  onClose,
}) => {
  const { t } = useTranslation();
  const [access, setAccess] = useState<CatalogAccess>("admins");
  const [groups, setGroups] = useState<string[]>([]);
  const [result, setResult] = useState<MCPConnectorImportResponse | null>(null);
  const [requestFailed, setRequestFailed] = useState(false);

  if (selected.size === 0 && result === null) return null;

  const handleAdd = async () => {
    onAddingChange(true);
    setRequestFailed(false);
    try {
      const response = await installMCPServers(accessToken, catalogInstallRequest(selected, access, groups));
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
      {showProxyUrlWarning && (
        <Alert variant="warning">
          <AlertDescription>{t("mcpServers.catalogInstall.proxyUrlWarning")}</AlertDescription>
        </Alert>
      )}
      <div className="flex flex-wrap items-center gap-4">
        <RadioGroup
          aria-label={t("mcpServers.catalogInstall.access.label")}
          className="flex w-auto flex-wrap gap-4"
          value={access}
          disabled={isAdding}
          onValueChange={(value) => setAccess(value as CatalogAccess)}
        >
          {ACCESS_CHOICES.map(({ value, labelKey }) => (
            <Label key={value} className="font-normal">
              <RadioGroupItem value={value} />
              {t(labelKey)}
            </Label>
          ))}
        </RadioGroup>
        {access === "groups" && (
          <MultiSelect
            className="min-w-56 flex-1"
            options={availableAccessGroups.map((group) => ({ label: group, value: group }))}
            value={groups}
            disabled={isAdding}
            onValueChange={setGroups}
            placeholder={t("mcpServers.catalogInstall.access.groupsPlaceholder")}
            allowCustomValues
            commitInputOnEnter
            contentSide="top"
          />
        )}
        <Button
          className="ml-auto"
          disabled={isAdding || selected.size === 0 || (access === "groups" && groups.length === 0)}
          onClick={handleAdd}
        >
          {isAdding
            ? t("mcpServers.catalogInstall.adding")
            : t("mcpServers.catalogInstall.add", { count: selected.size })}
        </Button>
      </div>
    </div>
  );
};
