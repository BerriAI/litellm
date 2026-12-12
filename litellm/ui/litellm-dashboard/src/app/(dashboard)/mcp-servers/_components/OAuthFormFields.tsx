import type { ParseKeys } from "i18next";
import { Info } from "lucide-react";
import React from "react";
import { useTranslation } from "react-i18next";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { SetupSection } from "./SetupSection";
import { OAUTH_FLOW, type DiscoverableMCPServer } from "@/components/mcp_tools/types";
import { McpFormField as MountedFormField } from "./McpFormField";
import { requiredRule } from "@/components/common_components/formRules";
import TokenEndpointAuthMethodField from "./TokenEndpointAuthMethodField";
import UpstreamTokenHeaderField from "./UpstreamTokenHeaderField";
import {
  numberControl,
  parsesAsJson,
  selectControl,
  selectTriggerControl,
  tagsControl,
  textControl,
} from "./mcpFieldRules";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { ControlPlaneActionTooltip } from "@/components/ControlPlaneShared";
import { useControlPlane } from "@/contexts/ControlPlaneContext";

interface OAuthFlowStatus {
  startOAuthFlow: () => void;
  status: string;
  error: string | null;
  tokenResponse: { access_token?: string; expires_in?: number } | null;
}

interface OAuthFormFieldsProps {
  isM2M: boolean;
  isEditing?: boolean;
  catalogClient?: DiscoverableMCPServer["oauth_client"];
  providerName?: string;
  oauthFlow?: OAuthFlowStatus;
  initialFlowType?: string;
  /** Link to provider docs for creating an OAuth app (e.g. GitHub). */
  docsUrl?: string | null;
}

const fieldClassName = "rounded-lg border-border focus:border-info focus:ring-ring";

const OAUTH_FLOW_ITEMS: ReadonlyArray<{ value: string; labelKey: ParseKeys }> = [
  { value: OAUTH_FLOW.M2M, labelKey: "mcpServers.oauthFormFields.flowType.m2m.label" },
  { value: OAUTH_FLOW.INTERACTIVE, labelKey: "mcpServers.oauthFormFields.flowType.interactive.label" },
];

const FieldLabel: React.FC<{ label: string; tooltip: string }> = ({ label, tooltip }) => (
  <span className="text-sm font-medium text-foreground flex items-center">
    {label}
    <SimpleTooltip content={tooltip}>
      <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
    </SimpleTooltip>
  </span>
);

const UpstreamResourceField: React.FC = () => {
  const { t } = useTranslation();
  return (
    <MountedFormField
      label={
        <FieldLabel
          label={t("mcpServers.oauthFormFields.upstreamResource.label")}
          tooltip={t("mcpServers.oauthFormFields.upstreamResource.tooltip")}
        />
      }
      name={["credentials", "upstream_resource"]}
    >
      {(control) => (
        <Input
          {...textControl(control)}
          placeholder={t("mcpServers.oauthFormFields.upstreamResource.placeholder")}
          className={fieldClassName}
        />
      )}
    </MountedFormField>
  );
};

function OAuthSignIn({
  oauthFlow,
  isEditing,
  providerName,
}: Pick<OAuthFormFieldsProps, "isEditing" | "providerName"> & { oauthFlow: OAuthFlowStatus }) {
  const { t } = useTranslation();
  const unavailableReason = useControlPlane() ? t("controlPlane.actionUnavailable") : undefined;
  const authorizeLabel = () => {
    if (oauthFlow.status === "authorizing") return t("mcpServers.oauthFormFields.interactive.authorize.authorizing");
    if (oauthFlow.status === "exchanging") return t("mcpServers.oauthFormFields.interactive.authorize.exchanging");
    return providerName
      ? t("mcpServers.createMcpServer.signInProvider", { name: providerName })
      : t("mcpServers.oauthFormFields.interactive.authorize.start");
  };
  return (
    <div className="rounded-lg border border-dashed border-border p-4 space-y-2">
      <p className="text-sm text-muted-foreground">
        {isEditing
          ? t("mcpServers.oauthFormFields.interactive.authorize.description")
          : t("mcpServers.createMcpServer.signInDescription")}
      </p>
      <ControlPlaneActionTooltip reason={unavailableReason}>
        <Button
          type="button"
          variant="outline"
          onClick={oauthFlow.startOAuthFlow}
          disabled={!!unavailableReason || oauthFlow.status === "authorizing" || oauthFlow.status === "exchanging"}
        >
          {authorizeLabel()}
        </Button>
      </ControlPlaneActionTooltip>
      {oauthFlow.error && <p className="text-sm text-destructive">{oauthFlow.error}</p>}
      {oauthFlow.status === "success" && oauthFlow.tokenResponse?.access_token && (
        <p className="text-sm text-success">
          {t("mcpServers.oauthFormFields.interactive.authorize.success", {
            expiresIn: oauthFlow.tokenResponse.expires_in ?? "?",
          })}
        </p>
      )}
    </div>
  );
}

function InteractiveClientFields({
  isEditing,
  catalogClient,
  docsUrl,
}: Pick<OAuthFormFieldsProps, "isEditing" | "catalogClient" | "docsUrl">) {
  const { t } = useTranslation();
  const requireClientCredentials = catalogClient && !isEditing;
  return (
    <>
      <MountedFormField
        label={
          <span className="flex items-center justify-between w-full">
            <FieldLabel
              label={
                catalogClient
                  ? t("mcpServers.oauthFormFields.m2m.clientId.label")
                  : t("mcpServers.oauthFormFields.interactive.clientId.label")
              }
              tooltip={t("mcpServers.oauthFormFields.interactive.clientId.tooltip")}
            />
            {docsUrl && !catalogClient && (
              <a
                href={docsUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="text-xs text-info hover:text-info/80 ml-2 font-normal"
                onClick={(e) => e.stopPropagation()}
              >
                {t("mcpServers.oauthFormFields.interactive.clientId.createOAuthApp")}
              </a>
            )}
          </span>
        }
        name={["credentials", "client_id"]}
        required={!!catalogClient}
        rules={
          requireClientCredentials
            ? { validate: { required: requiredRule(t("mcpServers.createMcpServer.clientIdRequired")) } }
            : undefined
        }
      >
        {(control) => (
          <PasswordInput
            {...textControl(control)}
            placeholder={
              isEditing
                ? t("mcpServers.oauthFormFields.interactive.clientId.placeholderEditing")
                : t("mcpServers.oauthFormFields.interactive.clientId.placeholder")
            }
            groupClassName={fieldClassName}
          />
        )}
      </MountedFormField>
      <MountedFormField
        label={
          <FieldLabel
            label={
              catalogClient
                ? t("mcpServers.oauthFormFields.m2m.clientSecret.label")
                : t("mcpServers.oauthFormFields.interactive.clientSecret.label")
            }
            tooltip={t("mcpServers.oauthFormFields.interactive.clientSecret.tooltip")}
          />
        }
        name={["credentials", "client_secret"]}
        required={!!catalogClient}
        rules={
          requireClientCredentials
            ? { validate: { required: requiredRule(t("mcpServers.createMcpServer.clientSecretRequired")) } }
            : undefined
        }
      >
        {(control) => (
          <PasswordInput
            {...textControl(control)}
            placeholder={
              isEditing
                ? t("mcpServers.oauthFormFields.interactive.clientSecret.placeholderEditing")
                : t("mcpServers.oauthFormFields.interactive.clientSecret.placeholder")
            }
            groupClassName={fieldClassName}
          />
        )}
      </MountedFormField>
    </>
  );
}

const OAuthFormFields: React.FC<OAuthFormFieldsProps> = ({
  isM2M,
  isEditing = false,
  catalogClient,
  providerName,
  oauthFlow,
  initialFlowType,
  docsUrl,
}) => {
  const { t } = useTranslation();
  const oauthFlowItems = OAUTH_FLOW_ITEMS.map((item) => ({ value: item.value, label: t(item.labelKey) }));
  const requiredWhenCreating = (message: string) =>
    isEditing ? undefined : { validate: { required: requiredRule(message) } };

  const flowTypeField = (
    <MountedFormField
      label={
        <FieldLabel
          label={t("mcpServers.oauthFormFields.flowType.label")}
          tooltip={t("mcpServers.oauthFormFields.flowType.tooltip")}
        />
      }
      name="oauth_flow_type"
      {...(initialFlowType ? { defaultValue: initialFlowType } : {})}
    >
      {(control) => (
        <Select {...selectControl<string>(control)} items={oauthFlowItems}>
          <SelectTrigger {...selectTriggerControl(control)} className="w-full rounded-lg">
            <SelectValue placeholder={t("mcpServers.oauthFormFields.flowType.placeholder")} />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={OAUTH_FLOW.M2M}>
              <div>
                <span className="font-medium">{t("mcpServers.oauthFormFields.flowType.m2m.label")}</span>
                <span className="ml-2 text-xs text-muted-foreground">
                  {t("mcpServers.oauthFormFields.flowType.m2m.description")}
                </span>
              </div>
            </SelectItem>
            <SelectItem value={OAUTH_FLOW.INTERACTIVE}>
              <div>
                <span className="font-medium">{t("mcpServers.oauthFormFields.flowType.interactive.label")}</span>
                <span className="ml-2 text-xs text-muted-foreground">
                  {t("mcpServers.oauthFormFields.flowType.interactive.description")}
                </span>
              </div>
            </SelectItem>
          </SelectContent>
        </Select>
      )}
    </MountedFormField>
  );
  const interactiveClientFields = (
    <InteractiveClientFields isEditing={isEditing} catalogClient={catalogClient} docsUrl={docsUrl} />
  );
  const showCreateOptions = !isEditing && (Boolean(providerName) || !isM2M);
  const scopeField = (
    <MountedFormField
      label={
        <FieldLabel
          label={t("mcpServers.oauthFormFields.interactive.scopes.label")}
          tooltip={t("mcpServers.oauthFormFields.interactive.scopes.tooltip")}
        />
      }
      name={["credentials", "scopes"]}
      help={catalogClient ? t("mcpServers.oauthFormFields.interactive.scopes.help") : undefined}
    >
      {(control) => (
        <MultiSelect
          {...tagsControl(control, t, catalogClient?.scopes)}
          commitInputOnEnter
          placeholder={t("mcpServers.oauthFormFields.interactive.scopes.placeholder")}
          className="rounded-lg"
        />
      )}
    </MountedFormField>
  );
  const extraFields = (
    <>
      {!catalogClient && interactiveClientFields}
      {!catalogClient && scopeField}

      <UpstreamResourceField />
      <UpstreamTokenHeaderField />
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.issuer.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.issuer.tooltip")}
          />
        }
        name="issuer"
      >
        {(control) => (
          <Input {...textControl(control)} placeholder="https://issuer.example.com" className={fieldClassName} />
        )}
      </MountedFormField>
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.authorizationUrl.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.authorizationUrl.tooltip")}
          />
        }
        name="authorization_url"
      >
        {(control) => (
          <Input
            {...textControl(control)}
            placeholder="https://example.com/oauth/authorize"
            className={fieldClassName}
          />
        )}
      </MountedFormField>
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.tokenUrl.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.tokenUrl.tooltip")}
          />
        }
        name="token_url"
      >
        {(control) => (
          <Input {...textControl(control)} placeholder="https://example.com/oauth/token" className={fieldClassName} />
        )}
      </MountedFormField>
      <TokenEndpointAuthMethodField isEditing={isEditing} />
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.registrationUrl.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.registrationUrl.tooltip")}
          />
        }
        name="registration_url"
      >
        {(control) => (
          <Input
            {...textControl(control)}
            placeholder="https://example.com/oauth/register"
            className={fieldClassName}
          />
        )}
      </MountedFormField>
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.tokenValidation.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.tokenValidation.tooltip")}
          />
        }
        name="token_validation_json"
        rules={{
          validate: { json: parsesAsJson(t("mcpServers.oauthFormFields.interactive.tokenValidation.invalidJson")) },
        }}
      >
        {(control) => (
          <Textarea
            {...textControl(control)}
            placeholder={codeSamples.mcpServers.oauthExtraParamsJson}
            rows={4}
            className="font-mono text-sm rounded-lg border-border focus:border-info focus:ring-ring"
          />
        )}
      </MountedFormField>
      <MountedFormField
        label={
          <FieldLabel
            label={t("mcpServers.oauthFormFields.interactive.tokenStorageTtl.label")}
            tooltip={t("mcpServers.oauthFormFields.interactive.tokenStorageTtl.tooltip")}
          />
        }
        name="token_storage_ttl_seconds"
      >
        {(control) => (
          <Input
            {...numberControl(control)}
            min={1}
            placeholder={t("mcpServers.oauthFormFields.interactive.tokenStorageTtl.placeholder")}
            className="w-full rounded-lg"
          />
        )}
      </MountedFormField>
    </>
  );
  return (
    <>
      {(!providerName || isEditing) && flowTypeField}

      {isM2M ? (
        <>
          <MountedFormField
            label={
              <FieldLabel
                label={t("mcpServers.oauthFormFields.m2m.clientId.label")}
                tooltip={t("mcpServers.oauthFormFields.m2m.clientId.tooltip")}
              />
            }
            name={["credentials", "client_id"]}
            required={!isEditing}
            rules={requiredWhenCreating(t("mcpServers.oauthFormFields.m2m.clientId.required"))}
          >
            {(control) => (
              <PasswordInput
                {...textControl(control)}
                placeholder={
                  isEditing
                    ? t("mcpServers.oauthFormFields.m2m.clientId.placeholderEditing")
                    : t("mcpServers.oauthFormFields.m2m.clientId.placeholder")
                }
                groupClassName={fieldClassName}
              />
            )}
          </MountedFormField>
          <MountedFormField
            label={
              <FieldLabel
                label={t("mcpServers.oauthFormFields.m2m.clientSecret.label")}
                tooltip={t("mcpServers.oauthFormFields.m2m.clientSecret.tooltip")}
              />
            }
            name={["credentials", "client_secret"]}
            required={!isEditing}
            rules={requiredWhenCreating(t("mcpServers.oauthFormFields.m2m.clientSecret.required"))}
          >
            {(control) => (
              <PasswordInput
                {...textControl(control)}
                placeholder={
                  isEditing
                    ? t("mcpServers.oauthFormFields.m2m.clientSecret.placeholderEditing")
                    : t("mcpServers.oauthFormFields.m2m.clientSecret.placeholder")
                }
                groupClassName={fieldClassName}
              />
            )}
          </MountedFormField>
          <MountedFormField
            label={
              <FieldLabel
                label={t("mcpServers.oauthFormFields.m2m.tokenUrl.label")}
                tooltip={t("mcpServers.oauthFormFields.m2m.tokenUrl.tooltip")}
              />
            }
            name="token_url"
            required={!isEditing}
            rules={requiredWhenCreating(t("mcpServers.oauthFormFields.m2m.tokenUrl.required"))}
          >
            {(control) => (
              <Input
                {...textControl(control)}
                placeholder="https://auth.example.com/oauth/token"
                className={fieldClassName}
              />
            )}
          </MountedFormField>
          <TokenEndpointAuthMethodField isEditing={isEditing} />
          <MountedFormField
            label={
              <FieldLabel
                label={t("mcpServers.oauthFormFields.m2m.scopes.label")}
                tooltip={t("mcpServers.oauthFormFields.m2m.scopes.tooltip")}
              />
            }
            name={["credentials", "scopes"]}
          >
            {(control) => (
              <MultiSelect
                {...tagsControl(control, t)}
                commitInputOnEnter
                placeholder={t("mcpServers.oauthFormFields.m2m.scopes.placeholder")}
                className="rounded-lg"
              />
            )}
          </MountedFormField>
          <UpstreamResourceField />
          <UpstreamTokenHeaderField />
        </>
      ) : (
        <>
          {catalogClient && (
            <>
              <div className="space-y-1 text-sm text-muted-foreground">
                <p>
                  {t("mcpServers.createMcpServer.registeredApp", { name: providerName })}{" "}
                  <a
                    className="text-info underline"
                    href={catalogClient.setup_url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {t("mcpServers.createMcpServer.appSetup")}
                  </a>
                </p>
                {catalogClient.redirect_uri && (
                  <p>
                    {t("mcpServers.createMcpServer.redirectUrl")}{" "}
                    <code className="select-all break-all">{catalogClient.redirect_uri}</code>
                  </p>
                )}
              </div>
              {interactiveClientFields}
              {scopeField}
            </>
          )}
          {oauthFlow && <OAuthSignIn oauthFlow={oauthFlow} isEditing={isEditing} providerName={providerName} />}
          {isEditing && extraFields}
        </>
      )}
      {showCreateOptions && (
        <SetupSection title={t("mcpServers.createMcpServer.oauthOptions")}>
          {providerName && flowTypeField}
          {!isM2M && extraFields}
        </SetupSection>
      )}
    </>
  );
};

export default OAuthFormFields;
