import { useProviderFields } from "@/app/(dashboard)/hooks/providers/useProviderFields";
import { PasswordInput } from "@/components/shared/PasswordInput";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Upload as UploadIcon } from "lucide-react";
import React from "react";
import { useFormContext } from "react-hook-form";
import { Trans, useTranslation } from "react-i18next";
import { requiredRule } from "../common_components/formRules";
import type { MountedFieldControlProps, MountedFormValues } from "../common_components/MountedFormField";
import { DeploymentMountedField as MountedFormField } from "./deployment-form/DeploymentMountedField";
import { authTypesFor, hiddenAuthFieldKeys, inferAuthTypeId } from "./provider_auth_types";
import { ProviderCredentialFieldMetadata } from "../networking";
import { Providers } from "../provider_info_helpers";
import { labelWithHint } from "@/components/shared/form/LabelWithHint";
import { isAnthropicProvider } from "../model_add/anthropic_federation";
import type { ProviderFieldValidators } from "../model_add/credential_federation";

interface ProviderSpecificFieldsProps {
  pluginFields?: ProviderCredentialFieldMetadata[];
  selectedProvider: string | null;
  hiddenFieldKeys?: readonly string[];
  subscription?: boolean;
  context?: "model" | "credential";
  onCreateCredential?: (authTypeId: string) => void;
  initialAuthTypeId?: string;
  onAuthTypeChange?: (authTypeId: string) => void;
  fieldValidators?: ProviderFieldValidators;
}

const readTextFile = (file: File, onLoaded: (contents: string) => void) => {
  const reader = new FileReader();
  reader.onload = (event) => {
    if (event.target) {
      onLoaded(event.target.result as string);
    }
  };
  reader.readAsText(file);
};

// Browsers often report an empty or generic MIME type for .json files, so trust the extension too.
const isJsonFile = (file: File) => file.type === "application/json" || file.name.toLowerCase().endsWith(".json");

const uploadedMessageKey = (fieldKey: string) =>
  fieldKey === "github_copilot_app_private_key"
    ? "addModel.providerAuthTypes.githubApp.keyProvided"
    : "addModel.providerSpecificFields.jsonFileLoaded";

interface ProviderCredentialField {
  key: string;
  label: string;
  placeholder?: string;
  tooltip?: string;
  required?: boolean;
  type?: "text" | "password" | "select" | "upload" | "textarea";
  options?: string[];
  defaultValue?: string;
}

const getApiVersionFromApiBase = (apiBase: string): string | null => {
  const queryStartIndex = apiBase.indexOf("?");
  if (queryStartIndex === -1) {
    return null;
  }

  const queryString = apiBase.slice(queryStartIndex + 1).split("#")[0];
  const searchParams = new URLSearchParams(queryString);

  return searchParams.get("api_version") || searchParams.get("api-version");
};

const mapFieldMetadataToUiField = (field: ProviderCredentialFieldMetadata): ProviderCredentialField => {
  const type: ProviderCredentialField["type"] =
    field.field_type === "password"
      ? "password"
      : field.field_type === "select"
        ? "select"
        : field.field_type === "upload"
          ? "upload"
          : field.field_type === "textarea"
            ? "textarea"
            : "text";

  return {
    key: field.key,
    label: field.label,
    placeholder: field.placeholder ?? undefined,
    tooltip: field.tooltip ?? undefined,
    required: field.required ?? false,
    type,
    options: field.options ?? undefined,
    defaultValue: field.default_value ?? undefined,
  };
};

const providerFieldsByDisplayName: Record<string, ProviderCredentialField[]> = {};

const ProviderSpecificFieldsContent: React.FC<ProviderSpecificFieldsProps> = ({
  selectedProvider,
  pluginFields,
  hiddenFieldKeys,
  subscription = false,
  context = "credential",
  onCreateCredential,
  initialAuthTypeId,
  onAuthTypeChange,
  fieldValidators,
}) => {
  const { t } = useTranslation();
  const selectedProviderEnum = Providers[selectedProvider as keyof typeof Providers] as Providers;
  const form = useFormContext<MountedFormValues>();
  const hasAppKeyReference = Boolean(form.watch("github_copilot_app_private_key_ref"));
  const authTypes = authTypesFor(
    context === "credential" && isAnthropicProvider(selectedProvider) ? null : selectedProvider,
  );
  const availableAuthTypes = React.useMemo(
    () =>
      authTypes.filter(
        ({ credentialOnly }) => context !== "model" || onCreateCredential !== undefined || !credentialOnly,
      ),
    [authTypes, context, onCreateCredential],
  );
  const [selectedAuthTypeId, setSelectedAuthTypeId] = React.useState(() =>
    initialAuthTypeId && availableAuthTypes.some(({ id }) => id === initialAuthTypeId)
      ? initialAuthTypeId
      : inferAuthTypeId(availableAuthTypes, form.getValues()),
  );
  const selectedAuthType = availableAuthTypes.find(({ id }) => id === selectedAuthTypeId) ?? availableAuthTypes[0];
  const credentialOnlySelected = context === "model" && selectedAuthType?.credentialOnly === true;
  const authTypeSelectId = React.useId();
  const credentialsFileRef = React.useRef<HTMLInputElement>(null);

  React.useEffect(() => {
    if (selectedAuthType) {
      onAuthTypeChange?.(selectedAuthType.id);
    }
  }, [onAuthTypeChange, selectedAuthType]);
  React.useEffect(() => {
    if (!credentialOnlySelected) {
      Object.entries(selectedAuthType?.fixedValues ?? {}).forEach(([key, value]) => form.setValue(key, value));
    }
  }, [credentialOnlySelected, selectedAuthType, form]);

  const pickCredentialsFile =
    (field: ProviderCredentialField, onLoaded: (contents: string) => void) =>
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      event.target.value = "";
      if (!file) return;
      if (field.key === "github_copilot_app_private_key") {
        if (!file.name.toLowerCase().endsWith(".pem") || file.size > 16384) {
          form.setError(field.key, { message: t("addModel.providerAuthTypes.githubApp.invalidFile") });
          return;
        }
        readTextFile(file, (contents) => {
          form.clearErrors(field.key);
          onLoaded(contents);
        });
      } else if (isJsonFile(file)) {
        readTextFile(file, (contents) => {
          form.clearErrors(field.key);
          onLoaded(contents);
        });
      } else {
        form.setError(field.key, { message: t("addModel.providerSpecificFields.invalidJsonFile") });
      }
    };

  const { data: providerMetadata, isLoading, error: loadError } = useProviderFields();

  // Memoize the expensive cache computation
  const cacheEntries = React.useMemo(() => {
    if (!providerMetadata) {
      return null;
    }

    // Compute cache entries keyed by provider display name and identifiers
    const entries: Record<string, ProviderCredentialField[]> = {};
    providerMetadata.forEach((providerInfo) => {
      const displayName = providerInfo.provider_display_name;
      const mappedFields = providerInfo.credential_fields.map(mapFieldMetadataToUiField);

      // Primary key: human-readable display name
      entries[displayName] = mappedFields;

      // Also cache by backend identifiers so lookups by provider slug work
      if (providerInfo.provider) {
        entries[providerInfo.provider] = mappedFields;
      }
      if (providerInfo.litellm_provider) {
        entries[providerInfo.litellm_provider] = mappedFields;
      }
    });
    return entries;
  }, [providerMetadata]);

  // Sync memoized cache entries to module-level cache
  React.useEffect(() => {
    if (!cacheEntries) {
      return;
    }

    Object.assign(providerFieldsByDisplayName, cacheEntries);
  }, [cacheEntries]);

  const providerFields = React.useMemo(() => {
    if (selectedProvider === null) return [];
    if (pluginFields) return pluginFields.map(mapFieldMetadataToUiField);
    // First try to resolve from the in-memory cache. We support both the
    // enum/display-name form and the raw provider slug (e.g. "petals").
    const cachedFields =
      providerFieldsByDisplayName[selectedProviderEnum] ?? providerFieldsByDisplayName[selectedProvider];
    if (cachedFields) {
      return cachedFields;
    }

    if (!providerMetadata) {
      return [];
    }

    const providerInfo = providerMetadata.find(
      (p) =>
        p.provider_display_name === selectedProviderEnum ||
        p.provider === selectedProvider ||
        p.litellm_provider === selectedProvider,
    );
    if (!providerInfo) {
      return [];
    }

    const mapped = providerInfo.credential_fields.map(mapFieldMetadataToUiField);
    providerFieldsByDisplayName[providerInfo.provider_display_name] = mapped;
    if (providerInfo.provider) {
      providerFieldsByDisplayName[providerInfo.provider] = mapped;
    }
    if (providerInfo.litellm_provider) {
      providerFieldsByDisplayName[providerInfo.litellm_provider] = mapped;
    }
    return mapped;
  }, [selectedProviderEnum, selectedProvider, providerMetadata, pluginFields]);

  const authTypeHiddenFieldKeys = React.useMemo(
    () => hiddenAuthFieldKeys(authTypes, selectedAuthType?.id ?? ""),
    [authTypes, selectedAuthType?.id],
  );

  const allFields = React.useMemo(() => {
    if (credentialOnlySelected) {
      return [];
    }

    if (subscription) {
      return providerFields
        .filter((field) => field.key === "api_key")
        .map((field) => ({
          ...field,
          required: true,
          label: t("addModel.providerAuthTypes.claudeSubscription.token"),
          tooltip: t("addModel.providerAuthTypes.claudeSubscription.description"),
          placeholder: "os.environ/CLAUDE_SUBSCRIPTION_TOKEN",
        }));
    }

    if (availableAuthTypes.length === 0) {
      return hiddenFieldKeys ? providerFields.filter((field) => !hiddenFieldKeys.includes(field.key)) : providerFields;
    }

    const fieldsToHide = [...(hiddenFieldKeys ?? []), ...authTypeHiddenFieldKeys, "github_copilot_app_private_key_ref"];
    const requiresAppKey = selectedAuthType?.id === "github_app" && !hasAppKeyReference;

    return providerFields
      .filter((field) => !fieldsToHide.includes(field.key))
      .map((field) =>
        selectedAuthType?.requiredFieldKeys.includes(field.key) ||
        (requiresAppKey && field.key === "github_copilot_app_private_key")
          ? { ...field, required: true }
          : field,
      );
  }, [
    providerFields,
    hiddenFieldKeys,
    availableAuthTypes,
    authTypeHiddenFieldKeys,
    selectedAuthType,
    credentialOnlySelected,
    hasAppKeyReference,
    subscription,
    t,
  ]);

  const hasApiVersionField = React.useMemo(() => allFields.some((field) => field.key === "api_version"), [allFields]);
  const lastInferredApiVersionRef = React.useRef<string | null>(null);

  const handleApiBaseChange = React.useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      if (!hasApiVersionField) {
        return;
      }

      const apiVersion = getApiVersionFromApiBase(event.target.value);
      if (apiVersion) {
        lastInferredApiVersionRef.current = apiVersion;
        form.setValue("api_version", apiVersion);
        return;
      }

      if (form.getValues("api_version") === lastInferredApiVersionRef.current) {
        form.setValue("api_version", "");
      }
      lastInferredApiVersionRef.current = null;
    },
    [form, hasApiVersionField],
  );

  const renderFieldControl = (field: ProviderCredentialField, control: MountedFieldControlProps) => {
    if (field.type === "select") {
      return (
        <Select
          items={(field.options ?? []).map((option) => ({ value: option, label: option }))}
          value={(control.value as string | undefined) ?? field.defaultValue ?? null}
          onValueChange={control.onChange}
        >
          <SelectTrigger id={control.id} onBlur={control.onBlur} className="w-full">
            <SelectValue placeholder={field.placeholder} />
          </SelectTrigger>
          <SelectContent>
            {field.options?.map((option) => (
              <SelectItem key={option} value={option}>
                {option}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      );
    }

    if (field.type === "upload") {
      const hasUpload =
        Boolean(control.value) || (field.key === "github_copilot_app_private_key" && hasAppKeyReference);
      return (
        <>
          <Button type="button" variant="outline" className="w-fit" onClick={() => credentialsFileRef.current?.click()}>
            <UploadIcon />
            {t("addModel.providerSpecificFields.clickToUpload")}
          </Button>
          <input
            ref={credentialsFileRef}
            id={control.id}
            type="file"
            aria-label={field.label}
            accept={field.key === "github_copilot_app_private_key" ? ".pem" : ".json"}
            className="sr-only"
            onBlur={control.onBlur}
            onChange={pickCredentialsFile(field, control.onChange)}
          />
          {hasUpload && <p className="text-sm text-muted-foreground">{t(uploadedMessageKey(field.key))}</p>}
        </>
      );
    }

    if (field.type === "textarea") {
      return (
        <Textarea
          id={control.id}
          value={(control.value as string | undefined) ?? field.defaultValue ?? ""}
          onChange={control.onChange}
          onBlur={control.onBlur}
          placeholder={field.placeholder}
          rows={6}
          className="font-mono text-xs"
        />
      );
    }

    if (field.type === "password") {
      return (
        <PasswordInput
          id={control.id}
          value={(control.value as string | undefined) ?? field.defaultValue ?? ""}
          onChange={control.onChange}
          onBlur={control.onBlur}
          placeholder={field.placeholder}
        />
      );
    }

    return (
      <Input
        id={control.id}
        aria-label={field.label}
        value={(control.value as string | undefined) ?? field.defaultValue ?? ""}
        onBlur={control.onBlur}
        placeholder={field.placeholder}
        type="text"
        onChange={(event) => {
          control.onChange(event);
          if (field.key === "api_base") {
            handleApiBaseChange(event);
          }
        }}
      />
    );
  };

  return (
    <>
      {availableAuthTypes.length > 0 && selectedAuthType && (
        <div className="mb-4 flex flex-col gap-2">
          <label htmlFor={authTypeSelectId} className="text-sm font-medium">
            {labelWithHint(
              t("addModel.providerSpecificFields.authType"),
              t("addModel.providerSpecificFields.authTypeHint"),
            )}
          </label>
          <Select
            items={availableAuthTypes.map(({ id, label }) => ({ value: id, label: label(t) }))}
            value={selectedAuthType.id}
            onValueChange={(value) => setSelectedAuthTypeId(value ?? "")}
          >
            <SelectTrigger id={authTypeSelectId} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {availableAuthTypes.map((authType) => (
                <SelectItem key={authType.id} value={authType.id}>
                  {authType.label(t)}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          <p className="text-sm text-muted-foreground">{t(selectedAuthType.descriptionKey)}</p>
        </div>
      )}
      {credentialOnlySelected ? (
        <>
          <p className="mb-4 text-sm">{t("addModel.providerSpecificFields.credentialOnlyHint")}</p>
          <Button type="button" onClick={() => onCreateCredential?.(selectedAuthType.id)}>
            {t("addModel.providerSpecificFields.createCredential")}
          </Button>
        </>
      ) : (
        Object.entries(selectedAuthType?.fixedValues ?? {}).map(([fieldKey, fixedValue]) => (
          <MountedFormField key={`${selectedProvider}:${fieldKey}`} name={fieldKey} defaultValue={fixedValue} bare>
            {() => null}
          </MountedFormField>
        ))
      )}
      {isLoading && allFields.length === 0 && (
        <p className="text-sm mb-2">{t("addModel.providerSpecificFields.loadingFields")}</p>
      )}
      {loadError && allFields.length === 0 && (
        <p className="text-sm mb-2 text-destructive">
          {loadError instanceof Error ? loadError.message : t("addModel.providerSpecificFields.failedToLoadFields")}
        </p>
      )}
      {allFields.map((field) => (
        <React.Fragment key={`${selectedProvider}:${field.key}`}>
          <MountedFormField
            label={
              field.tooltip
                ? labelWithHint(field.label, field.tooltip, selectedAuthType?.id === "github_app" ? "info" : "help")
                : field.label
            }
            name={field.key}
            required={field.required}
            rules={{
              validate: {
                ...(field.required ? { required: requiredRule(t("addModel.providerSpecificFields.required")) } : {}),
                ...(fieldValidators?.[field.key] ? { provider: fieldValidators[field.key] } : {}),
              },
            }}
            className={field.key === "vertex_credentials" ? "mb-0" : "mb-4"}
          >
            {(control) => renderFieldControl(field, control)}
          </MountedFormField>

          {field.key === "github_copilot_app_private_key" && (
            <p className="mb-4 text-sm text-muted-foreground">{t("addModel.providerAuthTypes.githubApp.uploadHelp")}</p>
          )}

          {/* Special case for Vertex Credentials help text */}
          {field.key === "vertex_credentials" && (
            <p className="text-sm mb-3 mt-1">{t("addModel.providerSpecificFields.vertexCredentialsHelp")}</p>
          )}

          {/* Special case for Azure Base Model help text */}
          {field.key === "base_model" && (
            <div className="grid grid-cols-24">
              <p className="col-start-11 col-span-10 text-sm mb-2">
                <Trans
                  i18nKey="addModel.providerSpecificFields.baseModelHelp"
                  components={{
                    docs: (
                      <a
                        href="https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json"
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-primary underline-offset-4 hover:underline"
                      />
                    ),
                  }}
                />
              </p>
            </div>
          )}
        </React.Fragment>
      ))}
    </>
  );
};

const ProviderSpecificFields: React.FC<ProviderSpecificFieldsProps> = (props) => (
  <ProviderSpecificFieldsContent key={props.selectedProvider ?? "no-provider"} {...props} />
);

export default ProviderSpecificFields;
