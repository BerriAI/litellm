import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";
import { SimpleTooltip } from "@/components/ui/tooltip";

import { McpFormField as MountedFormField } from "./McpFormField";
import { requiredRule } from "@/components/common_components/formRules";
import { Textarea } from "@/components/ui/textarea";
import { parseStdioConfig } from "./createServerPayload";
import { parsesAsJson, textControl } from "./mcpFieldRules";

interface StdioConfigurationProps {
  isVisible: boolean;
  catalogTemplate?: string;
  manualSetup?: boolean;
  /**
   * When true, stdio_config is required + validated as JSON.
   * Edit screen can set this to false when using dedicated command/args/env fields.
   */
  required?: boolean;
}

const PLACEHOLDER = `{
  "mcpServers": {
    "circleci-mcp-server": {
      "command": "npx",
      "args": ["-y", "@circleci/mcp-server-circleci"],
      "env": {
        "CIRCLECI_TOKEN": "your-circleci-token",
        "CIRCLECI_BASE_URL": "https://circleci.com"
      }
    }
  }
}`;

const StdioConfiguration: React.FC<StdioConfigurationProps> = ({
  isVisible,
  required = true,
  catalogTemplate,
  manualSetup,
}) => {
  const { t } = useTranslation();
  if (!isVisible) return null;

  return (
    <MountedFormField
      label={
        <span className="text-sm font-medium text-foreground flex items-center">
          {t("mcpServers.stdioConfiguration.label")}
          <SimpleTooltip content={t("mcpServers.stdioConfiguration.tooltip")}>
            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
          </SimpleTooltip>
        </span>
      }
      name="stdio_config"
      required={required}
      rules={{
        validate: {
          ...(required ? { required: requiredRule(t("mcpServers.stdioConfiguration.errors.required")) } : {}),
          json: parsesAsJson(t("mcpServers.stdioConfiguration.errors.invalidJson")),
          command: (value) => {
            if (!manualSetup || typeof value !== "string" || !value) return true;
            const parsed = parseStdioConfig(value);
            return (
              (parsed.kind === "ok" &&
                typeof parsed.fields.command === "string" &&
                parsed.fields.command.trim().length > 0) ||
              t("mcpServers.createMcpServer.commandRequired")
            );
          },
          placeholders: (value) => {
            const unfilled = catalogTemplate
              ?.match(/<[^<>]+>/g)
              ?.find((placeholder) => typeof value === "string" && value.includes(placeholder));
            return unfilled ? t("mcpServers.createMcpServer.replacePlaceholder", { placeholder: unfilled }) : true;
          },
        },
      }}
    >
      {(control) => (
        <Textarea
          {...textControl(control)}
          placeholder={PLACEHOLDER}
          rows={12}
          className="rounded-lg border-border focus:border-info focus:ring-ring font-mono text-sm"
        />
      )}
    </MountedFormField>
  );
};

export default StdioConfiguration;
