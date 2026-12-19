import React from "react";
import { useTranslation } from "react-i18next";
import type { MCPConnectorImportResponse } from "./mapper";

export const ImportResult: React.FC<{ result: MCPConnectorImportResponse }> = ({ result }) => {
  const { t } = useTranslation();
  return (
    <div className="space-y-2 text-sm">
      {result.imported.length > 0 && (
        <div>
          <span className="font-semibold">{t("mcpServers.importMcpServers.result.imported")}</span>{" "}
          {result.imported.map((entry) => entry.alias || entry.name).join(", ")}
        </div>
      )}
      {result.skipped.length > 0 && (
        <div>
          <span className="font-semibold">{t("mcpServers.importMcpServers.result.skipped")}</span>
          <ul className="ml-4 list-disc">
            {result.skipped.map((entry) => (
              <li key={entry.name}>
                {entry.name}: {entry.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
      {result.errors.length > 0 && (
        <div>
          <span className="font-semibold">{t("mcpServers.importMcpServers.result.failed")}</span>
          <ul className="ml-4 list-disc">
            {result.errors.map((entry) => (
              <li key={entry.name}>
                {entry.name}: {entry.error}
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
};
