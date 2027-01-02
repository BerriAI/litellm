import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { SimpleTooltip } from "@/components/ui/tooltip";

import { McpFormField as MountedFormField } from "./McpFormField";
import { authorizationServerUrls, tagsControl } from "./mcpFieldRules";

const AuthorizationServersField: React.FC = () => {
  const { t } = useTranslation();
  return (
    <MountedFormField
      label={
        <span className="text-sm font-medium text-foreground flex items-center">
          {t("mcpServers.authorizationServersField.label")}
          <SimpleTooltip content={t("mcpServers.authorizationServersField.tooltip")}>
            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
          </SimpleTooltip>
        </span>
      }
      name="authorization_servers"
      rules={{ validate: { urls: authorizationServerUrls(t("mcpServers.authorizationServersField.invalid")) } }}
    >
      {(control) => (
        <MultiSelect
          {...tagsControl(control, t)}
          placeholder={t("mcpServers.authorizationServersField.placeholder")}
          className="rounded-lg"
        />
      )}
    </MountedFormField>
  );
};

export default AuthorizationServersField;
