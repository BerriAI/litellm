import type { TFunction } from "i18next";
import React, { useState } from "react";
import { useWatch } from "react-hook-form";
import { useZodForm } from "@/lib/forms/useZodForm";
import { useTranslation } from "react-i18next";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { Info } from "lucide-react";
import { Button } from "@/components/ui/button";
import { SetupSection } from "./SetupSection";
import { catalogServerDraft } from "./catalogServerDraft";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { createMCPServer, registerMCPServer, storeMCPOAuthUserCredential } from "@/components/networking";
import { setToken } from "@/utils/mcpTokenStore";
import {
  AUTH_TYPE,
  DiscoverableMCPServer,
  OAUTH_FLOW,
  MCPServer,
  MCPServerCostInfo,
  TRANSPORT,
  TRANSPORT_ITEMS,
  mcpAuthTypeItems,
  getMcpOAuthMode,
  MCP_OAUTH2_FLOW_M2M,
  isClientForwardedTokenMode,
  getOAuthAuthorizationIdentity,
  CLEARED_ON_INVALIDATION,
  isHeldOAuthTokenStale,
  preservedAdminCredentials,
  preservedFormCredentials,
  preservedDeclaredAppCredentials,
} from "@/components/mcp_tools/types";
import {
  AUTH_TYPES_REQUIRING_AUTH_VALUE,
  BuildCreatePayloadResult,
  buildCreateServerPayload,
  reduceStaticHeaders,
} from "./createServerPayload";
import { DUPLICATE_IDENTIFIER_MESSAGE_KEY, findDuplicateMcpServer, mcpSubmitErrorReason } from "./duplicateServerCheck";
import { readCreateUiSnapshot, writeCreateUiSnapshot } from "./createOAuthUiState";
import AwsSigV4Fields from "./AwsSigV4Fields";
import OpenApiByokFields from "./OpenApiByokFields";
import OAuthFormFields from "./OAuthFormFields";
import TruePassthroughWarning from "./TruePassthroughWarning";
import PassthroughAuthorizeSection from "./PassthroughAuthorizeSection";
import TokenExchangeFormFields from "./TokenExchangeFormFields";
import IdJagFormFields from "./IdJagFormFields";
import MCPServerCostConfig from "./mcp_server_cost_config";
import MCPConnectionStatus from "./mcp_connection_status";
import MCPToolConfiguration from "./mcp_tool_configuration";
import StdioConfiguration from "./StdioConfiguration";
import { StdioDisabledBanner, TransportSelectItems } from "./StdioAvailability";
import MCPPermissionManagement from "./MCPPermissionManagement";
import OpenAPIFormSection, { OpenAPIKeyTool } from "./OpenAPIFormSection";
import MCPLogoSelector from "./MCPLogoSelector";
import EnvVarsSection from "./EnvVarsSection";
import { isAdminRole } from "@/utils/roles";
import { validateMCPServerUrl, validateMCPServerName } from "./utils";
import { toast } from "@/lib/toast";
import { captureProxySession } from "@/lib/http/controlPlaneProxy";
import { useMcpOAuthFlow, type McpDcrCredentials } from "@/hooks/useMcpOAuthFlow";
import { useTestMCPConnection } from "@/hooks/useTestMCPConnection";
import {
  MountedFormProvider,
  projectMountedValues,
  useMountRegistry,
  type MountedFormValues,
} from "@/components/common_components/MountedFormField";
import { McpFormField as MountedFormField, McpFormProvider } from "./McpFormField";
import { CREATE_DEFAULTS } from "./mapper";
import { useMcpFormSchema } from "./schema";
import { requiredRule, validatorRules } from "@/components/common_components/formRules";
import { allFieldsValue, mountedPaths, resetFields, setFieldsValue, singleBranchChange } from "./mcpFormStore";
import { numberControl, notOnlyWhitespace, selectControl, selectTriggerControl, textControl } from "./mcpFieldRules";
import { Logo } from "@/components/molecules/logo/Logo";

interface CreateMCPServerProps {
  userRole: string;
  userID?: string | null;
  accessToken: string | null;
  onCreateSuccess: (newMcpServer: MCPServer) => void;
  isModalVisible: boolean;
  setModalVisible: (visible: boolean) => void;
  availableAccessGroups: string[];
  existingServers?: MCPServer[];
  prefillData?: DiscoverableMCPServer | null;
  onBackToDiscovery?: () => void;
  stdioEnabled?: boolean;
}

const payloadErrorMessage = (result: Exclude<BuildCreatePayloadResult, { kind: "ok" }>, t: TFunction): string => {
  switch (result.kind) {
    case "invalid_tool_display_name":
      return t("mcpServers.createMcpServer.payloadErrors.invalidToolDisplayName", { displayName: result.displayName });
    case "invalid_stdio_json":
      return t("mcpServers.createMcpServer.payloadErrors.invalidStdioJson");
    case "invalid_token_validation_json":
      return t("mcpServers.createMcpServer.payloadErrors.invalidTokenValidationJson");
  }
};

const stringField = (value: unknown) => (typeof value === "string" ? value : undefined);

const CreateMCPServer: React.FC<CreateMCPServerProps> = ({
  userID,
  userRole,
  accessToken,
  onCreateSuccess,
  isModalVisible,
  setModalVisible,
  availableAccessGroups,
  existingServers,
  prefillData,
  onBackToDiscovery,
  stdioEnabled = true,
}) => {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const authTypeItems = mcpAuthTypeItems(t);
  const { schema, registerValidation } = useMcpFormSchema();
  const form = useZodForm(schema, { mode: "onChange", defaultValues: CREATE_DEFAULTS });
  const registry = useMountRegistry();
  const [isLoading, setIsLoading] = useState(false);
  const [costConfig, setCostConfig] = useState<MCPServerCostInfo>({});
  const [formValues, setFormValues] = useState<Record<string, any>>({});
  const [pendingRestoredValues, setPendingRestoredValues] = useState<{
    values: Record<string, any>;
    transport?: string;
  } | null>(null);
  const [aliasManuallyEdited, setAliasManuallyEdited] = useState(false);
  const [allowedTools, setAllowedTools] = useState<string[]>([]);
  const [hasToolAllowlistInteraction, setHasToolAllowlistInteraction] = useState(false);
  const [toolNameToDisplayName, setToolNameToDisplayName] = useState<Record<string, string>>({});
  const [toolNameToDescription, setToolNameToDescription] = useState<Record<string, string>>({});
  const [transportType, setTransportType] = useState<string>("");
  const [keyTools, setKeyTools] = useState<OpenAPIKeyTool[]>([]);
  const [oauthAccessToken, setOauthAccessToken] = useState<string | null>(null);
  const [logoUrl, setLogoUrl] = useState<string | undefined>(undefined);
  const [logoPending, setLogoPending] = useState(false);
  const [oauthDocsUrl, setOauthDocsUrl] = useState<string | null>(null);
  // The OAuth authorization identity (see getOAuthAuthorizationIdentity) captured at the moment a token
  // was fetched; undefined when no valid token is held. If any mint-relevant field diverges from this,
  // the held token is stale and is discarded so the admin must re-authorize.
  const [authorizedIdentity, setAuthorizedIdentity] = useState<string | undefined>(undefined);
  // The DCR-minted OAuth client from an interactive (oauth2) Authorize. Held OUT of form.credentials so
  // it can never be collected as a client-forwarded server's declared app; injected into the payload
  // only on an oauth2 submit (where persisting the registered client is correct), and cleared on any
  // invalidation or modal close. An abandoned authorize leaves it null, which is the desired asymmetry.
  const dcrClientRef = React.useRef<McpDcrCredentials | null>(null);
  // Set when the upstream identity (url/endpoints) changed while a declared app is present, so the
  // section can warn that the saved app may not match the new upstream (the app is kept, not wiped).
  const [appMayNotMatchUpstream, setAppMayNotMatchUpstream] = useState(false);

  // Single hook call shared by MCPConnectionStatus and MCPToolConfiguration to avoid duplicate requests.
  const {
    tools,
    isLoadingTools,
    toolsError,
    toolsErrorStatus,
    toolsErrorStackTrace,
    canFetchTools,
    fetchTools,
    clearTools,
  } = useTestMCPConnection({
    accessToken,
    oauthAccessToken,
    formValues,
    enabled: !controlPlane,
  });

  const authSectionMounted = transportType !== "stdio" && transportType !== "";
  const watchedAuthType = useWatch({ control: form.control, name: "auth_type" }) as string | undefined;
  const authType = formValues.auth_type as string | undefined;
  const shouldShowAuthValueField = authType ? AUTH_TYPES_REQUIRING_AUTH_VALUE.includes(authType) : false;
  const isOAuthAuthType = authType === AUTH_TYPE.OAUTH2;
  const isTokenExchangeAuthType = authType === AUTH_TYPE.OAUTH2_TOKEN_EXCHANGE;
  const isIdJagAuthType = authType === AUTH_TYPE.OAUTH2_ID_JAG;
  const isAwsSigV4AuthType = authType === AUTH_TYPE.AWS_SIGV4;
  const isM2MFlow = isOAuthAuthType && formValues.oauth_flow_type === OAUTH_FLOW.M2M;

  const persistCreateUiState = () => {
    writeCreateUiSnapshot({
      modalVisible: isModalVisible,
      formValues: allFieldsValue(form),
      transportType,
      costConfig,
      allowedTools,
      hasToolAllowlistInteraction,
      aliasManuallyEdited,
      logoUrl,
      authorizedIdentity,
    });
  };

  const {
    startOAuthFlow,
    status: oauthStatus,
    error: oauthError,
    tokenResponse: oauthTokenResponse,
    reset: resetOAuthFlow,
  } = useMcpOAuthFlow({
    accessToken,
    // Merge the ref-held DCR client so a re-authorize reuses the registered client instead of
    // re-registering; the form store itself never holds the DCR client (see onTokenReceived).
    getCredentials: () => ({
      ...((allFieldsValue(form).credentials as Record<string, unknown> | undefined) ?? {}),
      ...(dcrClientRef.current ?? {}),
    }),
    getTemporaryPayload: () => {
      const values = allFieldsValue(form);
      const transport = values.transport || transportType;
      // For OpenAPI transport the form has spec_path instead of url.
      // We pass the spec_path as url so the temp-session endpoint has something
      // to store; the backend uses authorization_url / token_url for the actual
      // OAuth redirect, so the spec_path value is never used for OAuth itself.
      const url = values.url || (transport === TRANSPORT.OPENAPI ? values.spec_path : undefined);
      if (!url || !transport) {
        return null;
      }
      const staticHeaders = reduceStaticHeaders(values.static_headers);

      return {
        server_id: undefined,
        server_name: values.server_name,
        alias: values.alias,
        description: values.description,
        url,
        transport: transport === TRANSPORT.OPENAPI ? "http" : transport,
        auth_type: isClientForwardedTokenMode(values.auth_type) ? values.auth_type : AUTH_TYPE.OAUTH2,
        // Mirror getCredentials: merge the ref-held DCR client for oauth2 so a re-authorize reuses the
        // registered client (useMcpOAuthFlow keys reuse off credentials.client_id) instead of re-DCRing;
        // the client-forwarded modes carry only the declared app.
        credentials: isClientForwardedTokenMode(values.auth_type)
          ? preservedAdminCredentials(values.credentials)
          : { ...((values.credentials as Record<string, unknown> | undefined) ?? {}), ...(dcrClientRef.current ?? {}) },
        issuer: values.issuer,
        authorization_url: values.authorization_url,
        token_url: values.token_url,
        registration_url: values.registration_url,
        mcp_access_groups: values.mcp_access_groups,
        static_headers: staticHeaders,
        command: values.command,
        args: values.args,
        env: values.env,
      };
    },
    onTokenReceived: (token, registeredClient) => {
      setOauthAccessToken(token?.access_token ?? null);

      if (!token?.access_token) {
        return;
      }

      if (isClientForwardedTokenMode(allFieldsValue(form).auth_type)) {
        // Browser-only modes: the token is held in local state (oauthAccessToken) for tool preview
        // and committed to sessionStorage on submit; it must never be written into form.credentials,
        // which would persist it as server-level credentials on the created server row. Mirrors the
        // edit form's onTokenReceived early return.
        setAuthorizedIdentity(getOAuthAuthorizationIdentity(allFieldsValue(form)));
        toast.success(t("mcpServers.createMcpServer.toasts.browserTokenHeld"));
        return;
      }

      // The DCR-minted client is held in a ref, NOT written into form.credentials, so it can never be
      // collected as a client-forwarded server's declared app; it is injected into the payload only on
      // an oauth2 submit. An admin-typed client already lives in form.credentials and is left untouched.
      dcrClientRef.current = registeredClient ?? null;

      const current = (allFieldsValue(form).credentials as Record<string, unknown> | undefined) ?? {};
      const nextCredentials = {
        ...(preservedFormCredentials(current) ?? {}),
        ...(current.scopes !== undefined && { scopes: current.scopes }),
        access_token: token.access_token,
        ...(token.refresh_token && { refresh_token: token.refresh_token }),
        ...(token.expires_in && { expires_in: token.expires_in }),
        ...(token.scope && { scope: token.scope }),
      };
      // Path-replace (not deep-merge) so a re-authorize with fewer token fields does not leave stale
      // siblings from the previous token behind; the admin-typed client keys and scopes are carried
      // explicitly above.
      form.setValue("credentials", nextCredentials);
      // Capture the identity AFTER writing the token so the held token is not spuriously invalidated by
      // its own credential write.
      setAuthorizedIdentity(getOAuthAuthorizationIdentity(allFieldsValue(form)));

      toast.success(t("mcpServers.createMcpServer.toasts.oauthAuthorized"));
    },
    onBeforeRedirect: persistCreateUiState,
    flowSource: "create",
  });

  // Discard the held browser-authorized token and its tool preview when the authorization identity
  // changes (or the modal closes). The CLEARED_ON_INVALIDATION form fields (shared with the edit form
  // via types.tsx) are reset too; whatever the admin just changed (passed via changedValues) is
  // re-applied so the invalidation never wipes their in-flight edit. Admin-typed endpoint fields are
  // left alone (see CLEARED_ON_INVALIDATION).
  const clearHeldOAuthToken = (changedValues: Record<string, unknown> = {}) => {
    setOauthAccessToken(null);
    clearTools();
    resetOAuthFlow();
    setAuthorizedIdentity(undefined);
    dcrClientRef.current = null;
    // Capture the admin-typed app before resetFields destroys it, then re-apply it: the app is
    // upstream-scoped config, not minted material, so it survives every invalidation (the token is
    // what gets discarded). Token-shaped keys are excluded by the helper's key filter.
    const keptAdminCredentials = preservedFormCredentials(allFieldsValue(form).credentials);
    resetFields(form, [...CLEARED_ON_INVALIDATION]);
    if (keptAdminCredentials) {
      setFieldsValue(form, { credentials: keptAdminCredentials });
    }
    // Re-apply the in-flight edit last; rc-field-form deep-merges nested objects, so a changed
    // credentials sub-field composes with the preserved sibling instead of replacing the object.
    const preserved = Object.fromEntries(
      CLEARED_ON_INVALIDATION.filter((key) => key in changedValues).map((key) => [key, changedValues[key]]),
    );
    if (Object.keys(preserved).length > 0) {
      setFieldsValue(form, preserved);
    }
  };

  React.useEffect(() => {
    const restored = readCreateUiSnapshot();
    if (!restored) {
      return;
    }
    if (restored.modalVisible) {
      setModalVisible(true);
    }
    if (restored.transportType) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- Restore the transport before applying the OAuth draft.
      setTransportType(restored.transportType);
    }
    if (restored.formValues) {
      setPendingRestoredValues({ values: restored.formValues, transport: restored.transportType });
    }
    if (restored.authorizedIdentity !== undefined) {
      setAuthorizedIdentity(restored.authorizedIdentity);
    }
    if (restored.costConfig) {
      setCostConfig(restored.costConfig);
    }
    if (restored.allowedTools) {
      setAllowedTools([...restored.allowedTools]);
    }
    if (restored.hasToolAllowlistInteraction !== undefined) {
      setHasToolAllowlistInteraction(restored.hasToolAllowlistInteraction);
    }
    if (restored.aliasManuallyEdited !== undefined) {
      setAliasManuallyEdited(restored.aliasManuallyEdited);
    }
    if (restored.logoUrl) {
      setLogoUrl(restored.logoUrl);
    }
  }, [form, setModalVisible]);

  React.useEffect(() => {
    if (!pendingRestoredValues) {
      return;
    }
    if (pendingRestoredValues.transport && !transportType) {
      // wait until transportType state catches up so the URL field is mounted
      return;
    }
    setFieldsValue(form, pendingRestoredValues.values);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- Keep the mounted-field snapshot in sync with the restored draft.
    setFormValues(pendingRestoredValues.values);
    setPendingRestoredValues(null);
  }, [pendingRestoredValues, form, transportType]);

  const catalogDraft = React.useMemo(() => (prefillData ? catalogServerDraft(prefillData) : undefined), [prefillData]);

  // Pre-fill form from discovery selection
  React.useEffect(() => {
    if (!isModalVisible || !prefillData || !catalogDraft) {
      return;
    }
    // eslint-disable-next-line react-hooks/set-state-in-effect -- Apply the catalog draft when the dialog opens.
    setTransportType(prefillData.transport);
    setLogoUrl(prefillData.icon_url || undefined);
    form.reset({ ...CREATE_DEFAULTS, ...catalogDraft });
    setFormValues(catalogDraft);
    setAliasManuallyEdited(false);
  }, [isModalVisible, prefillData, catalogDraft, form]);

  const formElement = React.useRef<HTMLFormElement>(null);
  const revealField = (name: string) => {
    const field = document.getElementById(name);
    if (!field || !formElement.current?.contains(field)) return;
    for (let parent = field.parentElement; parent && parent !== formElement.current; parent = parent.parentElement) {
      if (parent instanceof HTMLDetailsElement) parent.open = true;
      if (parent.matches('[data-slot="collapsible-content"][hidden]')) {
        parent.parentElement?.querySelector<HTMLButtonElement>('[data-slot="collapsible-trigger"]')?.click();
      }
    }
    requestAnimationFrame(() => {
      field.focus({ preventScroll: true });
      field.scrollIntoView?.({ block: "nearest" });
    });
  };

  const validateFields = async (names: string[]) => {
    if (await form.trigger(names)) return true;
    const errors = names.filter((name) => form.getFieldState(name).error);
    const first =
      Array.from(formElement.current?.querySelectorAll("[id]") ?? []).find((el) => errors.includes(el.id))?.id ??
      errors[0];
    if (first) {
      toast.error(form.getFieldState(first).error?.message || t("mcpServers.createMcpServer.checkFields"));
      revealField(first);
    }
    return false;
  };

  const usesCatalogConnection =
    !!prefillData && prefillData.url === formValues.url && transportType === prefillData.transport;
  const catalogClient = usesCatalogConnection && isOAuthAuthType ? prefillData?.oauth_client : undefined;
  const authorize = async () => {
    const fields = [transportType === TRANSPORT.OPENAPI ? "spec_path" : "url", "transport"];
    if (catalogClient) fields.push("credentials.client_id", "credentials.client_secret");
    if (await validateFields(fields)) await startOAuthFlow();
  };

  const handleSubmit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (logoPending) return;
    const isSameSession = captureProxySession();
    if (transportType === TRANSPORT.STDIO && !stdioEnabled) {
      toast.error(t("mcpServers.stdioAvailability.disabledMessage"));
      revealField("transport");
      return;
    }
    const isValid = await validateFields(mountedPaths(registry) as string[]);
    if (!isValid) {
      return;
    }
    if (!isSameSession()) {
      toast.error(t("controlPlane.dataplaneChanged"));
      return;
    }
    await handleCreate(projectMountedValues(registry, form.getValues));
  };

  const handleCreate = async (values: Record<string, unknown>) => {
    const duplicate = findDuplicateMcpServer(
      existingServers,
      stringField(values.server_name),
      stringField(values.alias),
    );
    if (duplicate) {
      form.setError(duplicate.field, { type: "duplicate", message: t(DUPLICATE_IDENTIFIER_MESSAGE_KEY) });
      toast.fromError(t(DUPLICATE_IDENTIFIER_MESSAGE_KEY));
      revealField(duplicate.field);
      return;
    }
    const uiState = {
      transportType,
      costConfig,
      allowedTools,
      hasToolAllowlistInteraction,
      toolNameToDisplayName,
      toolNameToDescription,
      logoUrl,
      displayName: values.server_name === catalogDraft?.server_name ? prefillData?.title : undefined,
      dcrClient: dcrClientRef.current,
    };
    const built = buildCreateServerPayload(values, uiState);
    if (built.kind !== "ok") {
      toast.fromError(payloadErrorMessage(built, t));
      return;
    }
    const payload = built.payload;

    const isSameSession = captureProxySession();
    setIsLoading(true);
    try {
      if (accessToken != null) {
        const response = isAdmin
          ? await createMCPServer(accessToken, payload)
          : await registerMCPServer(accessToken, payload);

        // Persist the token obtained via "Authorize & Fetch" once the server
        // exists (so we have its server_id). OBO holds the per-user token in the
        // backend, so write it to the DB (has_credentials=True). Passthrough
        // forwards a browser-held token, so it stays in sessionStorage only.
        if (oauthTokenResponse?.access_token && response?.server_id) {
          if (!isSameSession()) throw new Error(t("controlPlane.dataplaneChanged"));
          const oauthMode = getMcpOAuthMode({
            auth_type: values.auth_type as string | undefined,
            oauth2_flow: values.oauth_flow_type === OAUTH_FLOW.M2M ? MCP_OAUTH2_FLOW_M2M : null,
            delegate_auth_to_upstream: Boolean(values.delegate_auth_to_upstream),
          });
          if (oauthMode === "authorization_code") {
            const scope = oauthTokenResponse.scope;
            const oauthCredentialPayload = {
              access_token: oauthTokenResponse.access_token,
              refresh_token: oauthTokenResponse.refresh_token,
              expires_in: oauthTokenResponse.expires_in,
              scopes: typeof scope === "string" && scope ? scope.split(" ") : undefined,
            };
            await storeMCPOAuthUserCredential(accessToken, response.server_id, oauthCredentialPayload);
          } else {
            const browserHeldToken = {
              access_token: oauthTokenResponse.access_token,
              expires_in: oauthTokenResponse.expires_in,
              token_type: oauthTokenResponse.token_type,
            };
            setToken(response.server_id, browserHeldToken, userID);
          }
        }

        if (isAdmin) {
          toast.success(t("mcpServers.createMcpServer.toasts.created"));
        } else {
          toast.success(t("mcpServers.createMcpServer.toasts.submittedForReview"), {
            description: t("mcpServers.createMcpServer.toasts.submittedForReviewDescription"),
          });
        }
        form.reset(CREATE_DEFAULTS);
        setCostConfig({});
        clearTools();
        setAllowedTools([]);
        setHasToolAllowlistInteraction(false);
        setAliasManuallyEdited(false);
        setLogoUrl(undefined);
        setModalVisible(false);
        onCreateSuccess(response);
      }
    } catch (error) {
      const reason = mcpSubmitErrorReason(error);
      toast.fromError(
        isAdmin
          ? t("mcpServers.createMcpServer.toasts.createFailed", { reason })
          : t("mcpServers.createMcpServer.toasts.submitFailed", { reason }),
      );
    } finally {
      setIsLoading(false);
    }
  };

  // state
  const handleCancel = () => {
    form.reset(CREATE_DEFAULTS);
    setCostConfig({});
    clearTools();
    setAllowedTools([]);
    setHasToolAllowlistInteraction(false);
    setAliasManuallyEdited(false);
    setLogoUrl(undefined);
    setAuthorizedIdentity(undefined);
    dcrClientRef.current = null;
    setAppMayNotMatchUpstream(false);
    setModalVisible(false);
  };

  const handleTransportChange = (value: string) => {
    setTransportType(value);
    // Clear fields that are not relevant for the selected transport
    if (value === TRANSPORT.STDIO) {
      const remoteFields = { url: undefined, spec_path: undefined, auth_type: undefined, credentials: undefined };
      setFieldsValue(form, remoteFields);
    } else {
      const inactiveUrl = value === TRANSPORT.OPENAPI ? "url" : "spec_path";
      const unusedFields = { [inactiveUrl]: undefined, command: undefined, args: undefined, env: undefined };
      setFieldsValue(form, unusedFields);
    }
    if (transportType === TRANSPORT.STDIO && prefillData?.transport === value && catalogDraft) {
      setFieldsValue(form, {
        url: catalogDraft.url,
        auth_type: catalogDraft.auth_type,
        credentials: catalogDraft.credentials,
      });
    }
    if (isHeldOAuthTokenStale(allFieldsValue(form), authorizedIdentity)) {
      clearHeldOAuthToken();
    }
    setFormValues(allFieldsValue(form));
  };

  const handleTransportSelected =
    (onChange: (value: string) => void) =>
    (value: string | null): void => {
      if (value === null) return;
      onChange(value);
      handleTransportChange(value);
    };

  // Auto-populate alias from server_name unless manually edited
  React.useEffect(() => {
    if (!aliasManuallyEdited && formValues.server_name) {
      const normalized = formValues.server_name.replace(/\s+/g, "_");
      setFieldsValue(form, { alias: normalized });
      // eslint-disable-next-line react-hooks/set-state-in-effect -- Keep the derived alias synchronized with the mounted fields.
      setFormValues((prev) => ({ ...prev, alias: normalized }));
    }
  }, [formValues.server_name]);

  // Clear form, tools, and OAuth state when the modal closes so a previous server's
  // authorization, credentials, or tool list never bleed into the next "Add New MCP
  // Server" session, including when a parent dismisses the modal without routing
  // through handleCancel or handleCreate. Only a real open -> closed transition may
  // trigger this: on the post-OAuth-redirect remount the modal starts closed while
  // resumeOAuthFlow's token exchange is in flight, and resetting then discards the
  // fetched token.
  const wasModalVisibleRef = React.useRef(isModalVisible);
  React.useEffect(() => {
    const wasVisible = wasModalVisibleRef.current;
    wasModalVisibleRef.current = isModalVisible;
    if (!isModalVisible && wasVisible) {
      form.reset(CREATE_DEFAULTS);
      setFormValues({});
      setOauthAccessToken(null);
      setCostConfig({});
      setLogoUrl(undefined);
      setAllowedTools([]);
      setToolNameToDisplayName({});
      setToolNameToDescription({});
      setKeyTools([]);
      setHasToolAllowlistInteraction(false);
      setAliasManuallyEdited(false);
      setOauthDocsUrl(null);
      clearTools();
      resetOAuthFlow();
      setAuthorizedIdentity(undefined);
      dcrClientRef.current = null;
      setAppMayNotMatchUpstream(false);
    }
  }, [isModalVisible, form, clearTools, resetOAuthFlow]);

  const isAdmin = isAdminRole(userRole);
  const submitLabel = isAdmin
    ? t("mcpServers.createMcpServer.actions.submit")
    : t("mcpServers.servers.header.submitServer");

  const handleFormValuesChange = (changedValues: Record<string, unknown>, allValues: Record<string, unknown>) => {
    // Any change to a mint-relevant field (url, auth_type, oauth_flow_type, client creds/scopes, or the
    // authorization/token/registration endpoints — see getOAuthAuthorizationIdentity) makes a held token
    // stale, so discard it and force a fresh authorize. The stale check reads getFieldsValue(true): the
    // onValuesChange allValues argument holds only MOUNTED paths, so an unmounted identity field (e.g.
    // an oauth_flow_type initialValue while in a client-forwarded mode) would compare as changed on
    // every keystroke and churn the held token. When a clear happens, formValues is rebuilt from the
    // form's post-reset state (not the pre-reset snapshot, which still holds the discarded token).
    // Editing the client fields is the admin managing/acknowledging the app, so it always dismisses
    // the "may not match upstream" warning regardless of the stale-token branch below.
    // Editing the client fields is the admin managing/acknowledging the app, so it dismisses the "may
    // not match upstream" warning. Otherwise a url/endpoint change while a declared app is present keeps
    // the app but flags that it may not match the new upstream (the "keep + warn" behavior). This is
    // independent of the held-token stale check below so it fires even without an authorize this session.
    if ("credentials" in changedValues) {
      setAppMayNotMatchUpstream(false);
    } else {
      const upstreamChanged = ["url", "spec_path", "issuer", "authorization_url", "token_url", "registration_url"].some(
        (key) => key in changedValues,
      );
      const hasDeclaredApp = preservedDeclaredAppCredentials(allFieldsValue(form).credentials) !== undefined;
      if (upstreamChanged && hasDeclaredApp) {
        setAppMayNotMatchUpstream(true);
      }
    }
    if (isHeldOAuthTokenStale(allFieldsValue(form), authorizedIdentity)) {
      clearHeldOAuthToken(changedValues);
      setFormValues(allFieldsValue(form));
      return;
    }
    setFormValues(allValues);
  };

  const valuesChangeRef = React.useRef(handleFormValuesChange);
  // eslint-disable-next-line react-hooks/refs -- The RHF subscription needs the latest handler without resubscribing.
  valuesChangeRef.current = handleFormValuesChange;

  React.useEffect(() => {
    const subscription = form.watch((values, { name, type }) => {
      if (type !== "change" || name === undefined) {
        return;
      }
      valuesChangeRef.current(
        singleBranchChange(name, values as MountedFormValues),
        projectMountedValues(registry, form.getValues),
      );
    });
    return () => subscription.unsubscribe();
  }, [form, registry]);

  const createTitle = prefillData
    ? t("mcpServers.createMcpServer.addPreset", { name: prefillData.title })
    : t("mcpServers.createMcpServer.title.admin");

  const connectionFields = (
    <>
      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground flex items-center">
            {t("mcpServers.createMcpServer.serverName.label")}
            <SimpleTooltip content={t("mcpServers.createMcpServer.serverName.tooltip")}>
              <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
            </SimpleTooltip>
          </span>
        }
        name="server_name"
        rules={{ validate: validatorRules({ validator: (_, value) => validateMCPServerName(value, t) }) }}
      >
        {(control) => (
          <Input
            {...textControl(control)}
            placeholder={t("mcpServers.createMcpServer.serverName.placeholder")}
            className="rounded-lg border-border focus:border-info focus:ring-ring"
          />
        )}
      </MountedFormField>

      <MountedFormField
        label={
          <span className="text-sm font-medium text-foreground">{t("mcpServers.createMcpServer.transport.label")}</span>
        }
        name="transport"
        required
        rules={{
          validate: { required: requiredRule(t("mcpServers.createMcpServer.transport.required")) },
        }}
      >
        {(control) => (
          <Select
            items={TRANSPORT_ITEMS.map((item) => ({ ...item, label: t(item.label) }))}
            value={(control.value as string | undefined) ?? null}
            onValueChange={handleTransportSelected(control.onChange)}
          >
            <SelectTrigger {...selectTriggerControl(control)} className="w-full rounded-lg">
              <SelectValue placeholder={t("mcpServers.createMcpServer.transport.placeholder")} />
            </SelectTrigger>
            <SelectContent>
              <TransportSelectItems stdioEnabled={stdioEnabled} />
            </SelectContent>
          </Select>
        )}
      </MountedFormField>

      {/* URL field - only show for HTTP and SSE */}
      {(transportType === "http" || transportType === "sse") && (
        <MountedFormField
          label={
            <span className="text-sm font-medium text-foreground">{t("mcpServers.createMcpServer.url.label")}</span>
          }
          name="url"
          required
          rules={{
            validate: {
              required: requiredRule(t("mcpServers.createMcpServer.url.required")),
              ...validatorRules({ validator: (_, value) => validateMCPServerUrl(value, t) }),
            },
          }}
        >
          {(control) => (
            <Input
              {...textControl(control)}
              placeholder="https://your-mcp-server.com"
              className="rounded-lg border-border focus:border-info focus:ring-ring"
            />
          )}
        </MountedFormField>
      )}

      {/* OpenAPI: logo picker + spec URL input */}
      {transportType === TRANSPORT.OPENAPI && (
        <OpenAPIFormSection
          form={form}
          accessToken={isModalVisible ? accessToken : null}
          onValuesChange={(updates) => handleFormValuesChange(updates, { ...allFieldsValue(form), ...updates })}
          onKeyToolsChange={setKeyTools}
          onLogoUrlChange={setLogoUrl}
          onOAuthDocsUrlChange={setOauthDocsUrl}
        />
      )}

      {/* BYOK toggle - only for OpenAPI */}
      {transportType === TRANSPORT.OPENAPI && <OpenApiByokFields />}

      {/* Authentication - show for HTTP, SSE, and OpenAPI */}
      {authSectionMounted && (
        <MountedFormField
          label={t("mcpServers.createMcpServer.auth.typeLabel")}
          name="auth_type"
          required
          rules={{
            validate: { required: requiredRule(t("mcpServers.createMcpServer.auth.typeRequired")) },
          }}
        >
          {(control) => (
            <Select {...selectControl<string>(control)} items={authTypeItems}>
              <SelectTrigger {...selectTriggerControl(control)} className="w-full rounded-lg">
                <SelectValue placeholder={t("mcpServers.createMcpServer.auth.typePlaceholder")} />
              </SelectTrigger>
              <SelectContent>
                {authTypeItems.map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </MountedFormField>
      )}
    </>
  );

  // rendering
  return (
    <Dialog open={isModalVisible} onOpenChange={(open) => !open && handleCancel()}>
      <DialogContent className="flex max-h-[calc(100dvh-2rem)] flex-col overflow-hidden sm:max-w-2xl">
        <DialogHeader className="shrink-0">
          <div className="flex items-center gap-3 border-b border-border pb-4">
            {isAdmin && onBackToDiscovery && (
              <Button
                variant="link"
                size="sm"
                aria-label={t("mcpServers.createMcpServer.backToCatalog")}
                className="shrink-0 px-0"
                onClick={onBackToDiscovery}
              >
                &#8592;
              </Button>
            )}
            {logoUrl && (
              <Logo src={logoUrl} label={prefillData?.title ?? ""} className="size-6 shrink-0 object-contain" />
            )}
            <DialogTitle className="text-xl font-semibold">
              {isAdmin ? createTitle : t("mcpServers.createMcpServer.title.submitForReview")}
            </DialogTitle>
          </div>
        </DialogHeader>

        <div className="flex min-h-0 flex-col">
          <McpFormProvider form={form} registerValidation={registerValidation}>
            <MountedFormProvider value={{ control: form.control, registry }}>
              <form
                ref={formElement}
                onSubmit={handleSubmit}
                onInvalidCapture={(event) => revealField((event.target as HTMLElement).id)}
                className="flex min-h-0 flex-col"
              >
                <div className="min-h-0 space-y-4 overflow-y-auto px-1 pb-2">
                  {prefillData && <p className="text-sm text-muted-foreground">{prefillData.description}</p>}
                  {usesCatalogConnection && isOAuthAuthType && (
                    <p className="text-sm text-muted-foreground">
                      {t(isM2MFlow ? "mcpServers.agentSetup.sharedIdentity" : "mcpServers.agentSetup.personalIdentity")}
                    </p>
                  )}
                  {prefillData?.http_setup_url && transportType === TRANSPORT.HTTP && (
                    <p className="text-sm text-muted-foreground">
                      {t("mcpServers.createMcpServer.enterDeploymentUrl")}{" "}
                      <a
                        href={prefillData.http_setup_url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-info underline"
                      >
                        {t("mcpServers.createMcpServer.httpSetupGuide")}
                      </a>
                    </p>
                  )}
                  {!isAdmin && (
                    <div className="rounded-md bg-info/10 border border-info/20 px-4 py-3 text-sm text-info">
                      {t("mcpServers.createMcpServer.reviewNotice")}
                    </div>
                  )}
                  <div className="grid gap-4">
                    {prefillData?.url && prefillData.auth_type && !prefillData.self_hosted ? (
                      <SetupSection
                        title={t("mcpServers.createMcpServer.connectionSettings")}
                        description={formValues.url}
                      >
                        {connectionFields}
                      </SetupSection>
                    ) : (
                      connectionFields
                    )}
                    {authSectionMounted && (
                      <>
                        <TruePassthroughWarning authType={authType} />

                        <PassthroughAuthorizeSection
                          authType={authType}
                          dcrBridgeInitialChecked
                          oauthFlow={{
                            startOAuthFlow: authorize,
                            status: oauthStatus,
                            error: oauthError,
                            tokenResponse: oauthTokenResponse,
                          }}
                          appMayNotMatchUpstream={appMayNotMatchUpstream}
                        />

                        {shouldShowAuthValueField && (
                          <MountedFormField
                            label={
                              <span className="text-sm font-medium text-foreground flex items-center">
                                {t("mcpServers.createMcpServer.auth.valueLabel")}
                                <SimpleTooltip content={t("mcpServers.createMcpServer.auth.valueTooltip")}>
                                  <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
                                </SimpleTooltip>
                              </span>
                            }
                            name={["credentials", "auth_value"]}
                            rules={{
                              validate: {
                                notWhitespace: notOnlyWhitespace(t("mcpServers.createMcpServer.auth.valueWhitespace")),
                              },
                            }}
                          >
                            {(control) => (
                              <PasswordInput
                                {...textControl(control)}
                                placeholder={t("mcpServers.createMcpServer.auth.valuePlaceholder")}
                                groupClassName="rounded-lg border-border focus:border-info focus:ring-ring"
                              />
                            )}
                          </MountedFormField>
                        )}

                        {isOAuthAuthType && (
                          <OAuthFormFields
                            isM2M={isM2MFlow}
                            initialFlowType={OAUTH_FLOW.INTERACTIVE}
                            catalogClient={catalogClient}
                            providerName={usesCatalogConnection ? prefillData?.title : undefined}
                            docsUrl={catalogClient?.setup_url || oauthDocsUrl}
                            oauthFlow={{
                              startOAuthFlow: authorize,
                              status: oauthStatus,
                              error: oauthError,
                              tokenResponse: oauthTokenResponse,
                            }}
                          />
                        )}

                        {isTokenExchangeAuthType && <TokenExchangeFormFields />}

                        {isIdJagAuthType && <IdJagFormFields />}
                      </>
                    )}

                    {authSectionMounted && isAwsSigV4AuthType && <AwsSigV4Fields />}

                    {/* Stdio Configuration - only show for stdio transport */}
                    {transportType === "stdio" && !stdioEnabled && <StdioDisabledBanner />}
                    <StdioConfiguration
                      isVisible={transportType === "stdio"}
                      catalogTemplate={
                        typeof catalogDraft?.stdio_config === "string" ? catalogDraft.stdio_config : undefined
                      }
                    />
                  </div>

                  <SetupSection title={t("mcpServers.createMcpServer.advancedSettings")}>
                    <MountedFormField
                      label={
                        <span className="text-sm font-medium text-foreground flex items-center">
                          {t("mcpServers.createMcpServer.alias.label")}
                          <SimpleTooltip content={t("mcpServers.createMcpServer.alias.tooltip")}>
                            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
                          </SimpleTooltip>
                        </span>
                      }
                      name="alias"
                      rules={{ validate: validatorRules({ validator: (_, value) => validateMCPServerName(value, t) }) }}
                    >
                      {(control) => (
                        <Input
                          {...textControl(control)}
                          placeholder={t("mcpServers.createMcpServer.alias.placeholder")}
                          className="rounded-lg border-border focus:border-info focus:ring-ring"
                          onChange={(event) => {
                            control.onChange(event);
                            setAliasManuallyEdited(true);
                          }}
                        />
                      )}
                    </MountedFormField>

                    <MountedFormField
                      label={
                        <span className="text-sm font-medium text-foreground">
                          {t("mcpServers.createMcpServer.description.label")}
                        </span>
                      }
                      name="description"
                    >
                      {(control) => (
                        <Input
                          {...textControl(control)}
                          placeholder={t("mcpServers.createMcpServer.description.placeholder")}
                          className="rounded-lg border-border focus:border-info focus:ring-ring"
                        />
                      )}
                    </MountedFormField>

                    {isModalVisible && (
                      <MCPLogoSelector value={logoUrl} onChange={setLogoUrl} onPendingChange={setLogoPending} />
                    )}

                    <MountedFormField
                      label={
                        <span className="text-sm font-medium text-foreground">
                          {t("mcpServers.createMcpServer.sourceUrl.label")}
                        </span>
                      }
                      name="source_url"
                    >
                      {(control) => (
                        <Input
                          {...textControl(control)}
                          placeholder="https://github.com/org/mcp-server"
                          className="rounded-lg border-border focus:border-info focus:ring-ring"
                        />
                      )}
                    </MountedFormField>

                    <MountedFormField
                      label={
                        <span className="text-sm font-medium text-foreground flex items-center">
                          {t("mcpServers.createMcpServer.maxConcurrentRequests.label")}
                          <SimpleTooltip content={t("mcpServers.createMcpServer.maxConcurrentRequests.tooltip")}>
                            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
                          </SimpleTooltip>
                        </span>
                      }
                      name="max_concurrent_requests"
                    >
                      {(control) => (
                        <Input
                          {...numberControl(control, 0)}
                          min={1}
                          step={1}
                          placeholder={t("mcpServers.createMcpServer.maxConcurrentRequests.placeholder")}
                          className="w-full rounded-lg"
                        />
                      )}
                    </MountedFormField>

                    <MountedFormField
                      label={
                        <span className="text-sm font-medium text-foreground flex items-center">
                          {t("mcpServers.createMcpServer.rpm.label")}
                          <SimpleTooltip content={t("mcpServers.createMcpServer.rpm.tooltip")}>
                            <Info className="ml-2 size-4 text-info hover:text-info/80 cursor-help" />
                          </SimpleTooltip>
                        </span>
                      }
                      name="rpm"
                    >
                      {(control) => (
                        <Input
                          {...numberControl(control, 0)}
                          min={0}
                          step={1}
                          placeholder={t("mcpServers.createMcpServer.rpm.placeholder")}
                          className="w-full rounded-lg"
                        />
                      )}
                    </MountedFormField>

                    {/* Environment Variables Section */}
                    <div className="mt-8">
                      <EnvVarsSection />
                    </div>

                    {/* Permission Management / Access Control Section */}
                    <div className="mt-8">
                      <MCPPermissionManagement
                        availableAccessGroups={availableAccessGroups}
                        mcpServer={null}
                        mountedAuthType={authSectionMounted ? watchedAuthType : undefined}
                      />
                    </div>
                  </SetupSection>
                  <SetupSection title={t("mcpServers.createMcpServer.toolsAndCosts")}>
                    {!controlPlane && (
                      <>
                        {/* Connection Status Section */}
                        <div className="mt-8 pt-6 border-t border-border">
                          <MCPConnectionStatus
                            formValues={formValues}
                            tools={tools}
                            isLoadingTools={isLoadingTools}
                            toolsError={toolsError}
                            toolsErrorStatus={toolsErrorStatus}
                            toolsErrorStackTrace={toolsErrorStackTrace}
                            canFetchTools={canFetchTools}
                            fetchTools={fetchTools}
                          />
                        </div>

                        {/* Tool Configuration Section */}
                        <div className="mt-6">
                          <MCPToolConfiguration
                            accessToken={accessToken}
                            formValues={formValues}
                            allowedTools={allowedTools}
                            existingAllowedTools={null}
                            onAllowedToolsChange={setAllowedTools}
                            hasToolAllowlistInteraction={hasToolAllowlistInteraction}
                            onToolAllowlistInteraction={() => setHasToolAllowlistInteraction(true)}
                            toolNameToDisplayName={toolNameToDisplayName}
                            toolNameToDescription={toolNameToDescription}
                            onToolNameToDisplayNameChange={setToolNameToDisplayName}
                            onToolNameToDescriptionChange={setToolNameToDescription}
                            keyTools={keyTools}
                            externalTools={tools}
                            externalIsLoading={isLoadingTools}
                            externalError={toolsError}
                            externalErrorStatus={toolsErrorStatus}
                            externalCanFetch={canFetchTools}
                          />
                        </div>
                      </>
                    )}
                    {/* Cost Configuration Section */}
                    <div className="mt-6">
                      <MCPServerCostConfig
                        value={costConfig}
                        onChange={setCostConfig}
                        tools={tools.filter((tool) => allowedTools.includes(tool.name))}
                        disabled={false}
                      />
                    </div>
                  </SetupSection>
                </div>
                <div className="flex shrink-0 items-center justify-end gap-3 border-t border-border pt-4">
                  <Button variant="secondary" onClick={handleCancel}>
                    {t("mcpServers.createMcpServer.actions.cancel")}
                  </Button>
                  <Button type="submit" disabled={isLoading || logoPending} aria-busy={isLoading || logoPending}>
                    {isLoading && <UiLoadingSpinner className="size-4" />}
                    {isLoading ? t("mcpServers.createMcpServer.actions.creating") : submitLabel}
                  </Button>
                </div>
              </form>
            </MountedFormProvider>
          </McpFormProvider>
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default CreateMCPServer;
