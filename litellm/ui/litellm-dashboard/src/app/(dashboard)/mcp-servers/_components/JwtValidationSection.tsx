import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";

import { MountedFormField } from "@/components/common_components/MountedFormField";
import { AUTH_TYPE } from "@/components/mcp_tools/types";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Input } from "@/components/ui/input";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { tagsControl, textControl } from "./mcpFieldRules";

const DEFAULT_SCOPES_JWT_FIELD = "scp";

export default function JwtValidationSection({ authType }: { authType?: string | null }) {
  const { t } = useTranslation();
  if (authType !== AUTH_TYPE.TRUE_PASSTHROUGH) return null;

  return (
    <div className="space-y-4">
      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.jwtValidation.acceptedAudiences.label")}
            <SimpleTooltip content={t("mcpServers.jwtValidation.acceptedAudiences.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="accepted_audiences"
      >
        {(control) => (
          <MultiSelect
            {...tagsControl(control, t)}
            placeholder={t("mcpServers.jwtValidation.acceptedAudiences.placeholder")}
            className="rounded-lg"
          />
        )}
      </MountedFormField>

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.jwtValidation.requiredScopes.label")}
            <SimpleTooltip content={t("mcpServers.jwtValidation.requiredScopes.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="required_scopes"
      >
        {(control) => (
          <MultiSelect
            {...tagsControl(control, t)}
            placeholder={t("mcpServers.jwtValidation.requiredScopes.placeholder")}
            className="rounded-lg"
          />
        )}
      </MountedFormField>

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.jwtValidation.scopesJwtField.label")}
            <SimpleTooltip content={t("mcpServers.jwtValidation.scopesJwtField.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="scopes_jwt_field"
        defaultValue={DEFAULT_SCOPES_JWT_FIELD}
      >
        {(control) => (
          <Input
            {...textControl(control)}
            placeholder={DEFAULT_SCOPES_JWT_FIELD}
            className="rounded-lg border-input focus:border-primary focus:ring-primary"
          />
        )}
      </MountedFormField>
    </div>
  );
}
