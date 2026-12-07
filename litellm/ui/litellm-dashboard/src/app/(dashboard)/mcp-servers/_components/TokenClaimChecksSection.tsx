import React from "react";
import { useTranslation } from "react-i18next";

import { MountedFormField } from "@/components/common_components/MountedFormField";
import { TOKEN_CLAIM_LIST_FIELDS, isClientForwardedTokenMode, type MCPServer } from "@/components/mcp_tools/types";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Badge } from "@/components/ui/badge";
import { Input } from "@/components/ui/input";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { tagsControl, textControl } from "./mcpFieldRules";

const CLAIM_LIST_FIELDS = [
  { name: "accepted_audiences", i18nKey: "acceptedAudiences", placeholder: codeSamples.mcpServers.acceptedAudience },
  { name: "accepted_scopes", i18nKey: "acceptedScopes", placeholder: codeSamples.mcpServers.tokenScope },
  { name: "required_scopes", i18nKey: "requiredScopes", placeholder: codeSamples.mcpServers.tokenScope },
] as const;

const fieldLabel = (text: string) => <span className="text-sm font-medium text-foreground">{text}</span>;

export default function TokenClaimChecksSection() {
  const { t } = useTranslation();
  return (
    <div className="space-y-2">
      <p className="text-sm font-medium text-foreground">{t("mcpServers.tokenClaimChecks.title")}</p>
      <p className="text-sm text-muted-foreground">{t("mcpServers.tokenClaimChecks.description")}</p>
      {CLAIM_LIST_FIELDS.map(({ name, i18nKey, placeholder }) => (
        <MountedFormField
          key={name}
          label={fieldLabel(t(`mcpServers.tokenClaimChecks.${i18nKey}.label`))}
          name={name}
          help={t(`mcpServers.tokenClaimChecks.${i18nKey}.help`)}
        >
          {(control) => (
            <MultiSelect
              {...tagsControl(control, t)}
              verbatimCustomValues
              placeholder={placeholder}
              className="rounded-lg"
            />
          )}
        </MountedFormField>
      ))}
      <MountedFormField
        label={fieldLabel(t("mcpServers.tokenClaimChecks.scopesJwtField.label"))}
        name="scopes_jwt_field"
        help={t("mcpServers.tokenClaimChecks.scopesJwtField.help")}
      >
        {(control) => (
          <Input
            {...textControl(control)}
            placeholder={codeSamples.mcpServers.defaultScopeClaims}
            className="rounded-lg border-border focus:border-info focus:ring-ring"
          />
        )}
      </MountedFormField>
    </div>
  );
}

const claimValues = (values: readonly string[] | undefined) =>
  values?.length ? (
    <div className="flex flex-wrap gap-1">
      {values.map((value) => (
        <Badge key={value} variant="outline" className="font-mono">
          {value}
        </Badge>
      ))}
    </div>
  ) : (
    <span className="text-muted-foreground">—</span>
  );

const ViewRow = ({ label, children }: { label: string; children: React.ReactNode }) => (
  <div className="grid grid-cols-3 gap-4 py-3">
    <p className="text-sm font-medium text-muted-foreground">{label}</p>
    <div className="col-span-2 text-sm">{children}</div>
  </div>
);

export function TokenClaimChecksRows({ server }: { server: MCPServer }) {
  const { t } = useTranslation();
  const hasChecks = TOKEN_CLAIM_LIST_FIELDS.some((name) => server[name]?.length);
  if (!isClientForwardedTokenMode(server.auth_type) || !hasChecks) return null;
  return (
    <>
      {CLAIM_LIST_FIELDS.map(({ name, i18nKey }) => (
        <ViewRow key={name} label={t(`mcpServers.tokenClaimChecks.${i18nKey}.label`)}>
          {claimValues(server[name])}
        </ViewRow>
      ))}
      <ViewRow label={t("mcpServers.tokenClaimChecks.scopesJwtField.label")}>
        {server.scopes_jwt_field ? (
          <span className="font-mono">{server.scopes_jwt_field}</span>
        ) : (
          <span className="font-mono text-muted-foreground">{codeSamples.mcpServers.defaultScopeClaims}</span>
        )}
      </ViewRow>
    </>
  );
}
