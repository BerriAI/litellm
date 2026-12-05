import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";

import { MountedFormField } from "@/components/common_components/MountedFormField";
import { AUTH_TYPE, isClientForwardedTokenMode } from "@/components/mcp_tools/types";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { switchControl, tagsControl, textControl } from "./mcpFieldRules";

const DEFAULT_SCOPES_JWT_FIELD = "scp";

export default function ForwardAuthorizedTokenSection({
  authType,
  initialChecked = false,
}: {
  authType?: string | null;
  initialChecked?: boolean;
}) {
  const { t } = useTranslation();
  if (!isClientForwardedTokenMode(authType)) return null;

  return (
    <div className="space-y-4">
      {authType === AUTH_TYPE.OAUTH_DELEGATE && (
        <MountedFormField
          label={
            <span className="text-sm font-medium text-foreground flex items-center">
              {t("mcpServers.forwardAuthorizedToken.toggle.label")}
              <SimpleTooltip content={t("mcpServers.forwardAuthorizedToken.toggle.tooltip")}>
                <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
              </SimpleTooltip>
            </span>
          }
          name="forward_authorized_token"
          defaultValue={initialChecked}
        >
          {(control) => <Switch {...switchControl(control)} />}
        </MountedFormField>
      )}

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.forwardAuthorizedToken.acceptedAudiences.label")}
            <SimpleTooltip content={t("mcpServers.forwardAuthorizedToken.acceptedAudiences.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="accepted_audiences"
      >
        {(control) => (
          <MultiSelect
            {...tagsControl(control, t)}
            placeholder={t("mcpServers.forwardAuthorizedToken.acceptedAudiences.placeholder")}
            className="rounded-lg"
          />
        )}
      </MountedFormField>

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.forwardAuthorizedToken.requiredScopes.label")}
            <SimpleTooltip content={t("mcpServers.forwardAuthorizedToken.requiredScopes.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="required_scopes"
      >
        {(control) => (
          <MultiSelect
            {...tagsControl(control, t)}
            placeholder={t("mcpServers.forwardAuthorizedToken.requiredScopes.placeholder")}
            className="rounded-lg"
          />
        )}
      </MountedFormField>

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.forwardAuthorizedToken.scopesJwtField.label")}
            <SimpleTooltip content={t("mcpServers.forwardAuthorizedToken.scopesJwtField.tooltip")}>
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
