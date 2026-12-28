import type { ParseKeys } from "i18next";
import { Input } from "@/components/ui/input";
import { SearchSelect, type SearchSelectOption } from "@/components/shared/SearchSelect";
import { SimpleTooltip } from "@/components/ui/tooltip";
import { Button } from "@/components/ui/button";
import { useState } from "react";
import { FormProvider, useForm, type UseFormReturn } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { authTypeFieldKeys } from "../add_model/provider_auth_types";
import ProviderSpecificFields from "../add_model/provider_specific_fields";
import { requiredRule } from "../common_components/formRules";
import { labelWithHint } from "@/components/shared/form/LabelWithHint";
import { useMountRegistry, type MountedFormValues } from "../common_components/MountedFormField";
import {
  DeploymentMountedField as MountedFormField,
  DeploymentMountedProvider,
  useDeploymentForm,
} from "../add_model/deployment-form/DeploymentMountedField";
import { readDeploymentDraft } from "../add_model/deployment-form/mapper";
import type { FieldValidation } from "../add_model/deployment-form/schema";
import { CredentialItem } from "../networking";
import { getProviderLogoAndName, Providers } from "../provider_info_helpers";
import { Logo } from "@/components/molecules/logo/Logo";
import {
  displayNameChange,
  initialFormValues,
  resetCredentialFormOnProviderChange,
  withoutRestrictedFields,
  type CredentialSubmission,
} from "./credential_form_helpers";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import FederationFields from "./FederationFields";
import InternalIssuerJwks from "./InternalIssuerJwks";
import { DEFAULT_IDENTITY_SOURCE, inferIdentitySource, type IdentitySourceId } from "./anthropic_federation";
import {
  buildCreateCredentialValues,
  buildCredentialPatch,
  buildProviderChangePatch,
  federatedProviderOf,
  inferAuthMethod,
  isFederatedCredential,
  jwksPanelFor,
  providerFieldValidators,
  selectionFor,
  type AuthMethod,
} from "./credential_federation";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import ChatGPTOwnerFields from "./ChatGPTOwnerFields";
import ChatGPTSignInModal from "./ChatGPTSignInModal";
import {
  chatGPTSignInFrom,
  credentialSubmitLabelKey,
  storedChatGPTOwner,
  type ChatGPTOwnerKind,
  type ChatGPTSignIn,
} from "./chatgpt_sign_in_flow";

const providerOptions: SearchSelectOption[] = Object.entries(Providers).map(([providerEnum, providerDisplayName]) => ({
  label: providerDisplayName,
  value: providerEnum,
  icon: <Logo provider={providerEnum} label={providerDisplayName} className="w-5 h-5" />,
}));

const AUTH_METHOD_SELECT_ID = "credential_auth_method";
const API_KEY_FIELDS: readonly string[] = ["api_key"];
const NO_HIDDEN_FIELDS: readonly string[] = [];

const defaultAuthMethods: { value: AuthMethod; labelKey: ParseKeys }[] = [
  { value: "api_key", labelKey: "modelAdd.credentialModal.authMethods.apiKey" },
  { value: "federation", labelKey: "modelAdd.credentialModal.authMethods.federation" },
];

const isChatGPTSubscription = (provider: string | null): boolean =>
  provider !== null && getProviderLogoAndName(provider).displayName === Providers.CHATGPT;

interface CredentialModalProps {
  open: boolean;
  onCancel: () => void;
  onSubmit: (submission: CredentialSubmission, valuesToDelete: readonly string[]) => void;
  onSignedIn?: () => void;
  mode: "add" | "edit";
  existingCredential?: CredentialItem | null;
  initialProvider?: string | null;
  initialAuthMethod?: AuthMethod;
  initialAuthTypeId?: string;
  providerLocked?: boolean;
}

const sameProvider = (left: string | null | undefined, right: string | null | undefined): boolean =>
  (left ?? "").toLowerCase() === (right ?? "").toLowerCase();

export default function CredentialModal(props: CredentialModalProps) {
  return props.mode === "edit" ? <EditCredentialModal {...props} /> : <CreateCredentialModal {...props} />;
}

function CreateCredentialModal(props: CredentialModalProps) {
  const initialValues = initialFormValues(props.existingCredential, props.initialProvider);
  const { form, rules } = useDeploymentForm(initialValues);
  return <CredentialModalForm {...props} form={form} rules={rules} initialValues={initialValues} />;
}

function EditCredentialModal(props: CredentialModalProps) {
  const initialValues = initialFormValues(props.existingCredential, props.initialProvider);
  const form = useForm<MountedFormValues>({ mode: "onChange", defaultValues: initialValues });
  return <CredentialModalForm {...props} form={form} rules={null} initialValues={initialValues} />;
}

function CredentialModalForm({
  open,
  onCancel,
  onSubmit,
  onSignedIn,
  mode,
  existingCredential = null,
  initialProvider = null,
  initialAuthMethod,
  initialAuthTypeId,
  providerLocked = false,
  form,
  rules,
  initialValues,
}: CredentialModalProps & {
  form: UseFormReturn<MountedFormValues>;
  rules: Map<string, FieldValidation> | null;
  initialValues: MountedFormValues | undefined;
}) {
  const { t } = useTranslation();
  const isEdit = mode === "edit";
  const [selectedProvider, setSelectedProvider] = useState<string | null>(
    (existingCredential?.credential_info.custom_llm_provider as Providers) ?? initialProvider ?? Providers.OpenAI,
  );
  const authMethodItems: { value: AuthMethod; labelKey: ParseKeys }[] =
    federatedProviderOf(selectedProvider) === "anthropic"
      ? [
          ...defaultAuthMethods,
          { value: "claude_subscription", labelKey: "addModel.providerAuthTypes.claudeSubscription.label" },
        ]
      : defaultAuthMethods;
  const storedProvider = existingCredential?.credential_info.custom_llm_provider ?? null;
  const storedValues: Record<string, unknown> = existingCredential?.credential_values ?? {};
  const storedAuthMethod = inferAuthMethod(storedValues);
  const storedIdentitySource = isFederatedCredential(storedValues)
    ? inferIdentitySource(storedValues)
    : DEFAULT_IDENTITY_SOURCE;
  const storedSelection = selectionFor(federatedProviderOf(storedProvider), storedAuthMethod, storedIdentitySource);
  const [authMethod, setAuthMethod] = useState<AuthMethod>(() =>
    existingCredential
      ? storedAuthMethod
      : initialAuthMethod ?? (initialAuthTypeId === "claude_subscription" ? "claude_subscription" : "api_key"),
  );
  const [identitySource, setIdentitySource] = useState<IdentitySourceId>(storedIdentitySource);
  const selection = selectionFor(federatedProviderOf(selectedProvider), authMethod, identitySource);
  const storedOwner = storedChatGPTOwner(existingCredential);
  const [chatGPTOwnerKind, setChatGPTOwnerKind] = useState<ChatGPTOwnerKind>(storedOwner.kind);
  const [chatGPTSignIn, setChatGPTSignIn] = useState<ChatGPTSignIn | null>(null);
  const signsInWithChatGPT = isChatGPTSubscription(selectedProvider);

  const registry = useMountRegistry();

  const formAdapterFor = (provider: string | null) => ({
    getFieldValue: (field: string) => form.getValues(field),
    resetFields: () => form.reset(isEdit && !sameProvider(provider, storedProvider) ? {} : initialValues),
    setFieldValue: (field: string, value: unknown) => form.setValue(field, value),
  });

  const changeProvider = (provider: string | null) => {
    const backToStored = isEdit && sameProvider(provider, storedProvider);
    setAuthMethod(backToStored ? storedAuthMethod : "api_key");
    setIdentitySource(backToStored ? storedIdentitySource : DEFAULT_IDENTITY_SOURCE);
    resetCredentialFormOnProviderChange(formAdapterFor(provider), provider, setSelectedProvider);
  };

  const changeAuthMethod = (method: AuthMethod) => {
    form.clearErrors(Object.keys(providerFieldValidators(selection)));
    if (method !== authMethod && (method === "claude_subscription" || authMethod === "claude_subscription")) {
      form.setValue("api_key", "");
    }
    setAuthMethod(method);
  };

  const handleSubmit = async () => {
    const isValid = await form.trigger(registry.mountedNames() as string[]);
    if (!isValid) {
      return;
    }
    const values = readDeploymentDraft(registry, form.getValues);
    const meta = {
      credential_name: String(values.credential_name),
      custom_llm_provider: String(values.custom_llm_provider),
      ...displayNameChange(values.display_name, existingCredential),
    };
    if (!isEdit) {
      onSubmit(
        { ...meta, credential_values: buildCreateCredentialValues(withoutRestrictedFields(values), selection) },
        [],
      );
      return;
    }
    const sameStoredProvider = sameProvider(selectedProvider, storedProvider);
    const projectedValues = withoutRestrictedFields(values);
    const patch = sameStoredProvider
      ? buildCredentialPatch(storedValues, projectedValues, storedSelection, selection)
      : buildProviderChangePatch(storedValues, projectedValues, selection);
    const preservedKeyReference =
      projectedValues.github_copilot_auth_type === "github_app" && !projectedValues.github_copilot_app_private_key
        ? "github_copilot_app_private_key_ref"
        : undefined;
    const authTypeValuesToDelete = sameStoredProvider
      ? authTypeFieldKeys(selectedProvider).filter(
          (key) => key in storedValues && !(key in projectedValues) && key !== preservedKeyReference,
        )
      : [];
    const valuesToDelete = Array.from(new Set([...patch.credential_values_to_delete, ...authTypeValuesToDelete]));
    onSubmit({ ...meta, credential_values: patch.credential_values }, valuesToDelete);
  };

  const startChatGPTSignIn = async () => {
    const isValid = await form.trigger(registry.mountedNames() as string[]);
    if (!isValid) {
      return;
    }
    setChatGPTSignIn(chatGPTSignInFrom(chatGPTOwnerKind, readDeploymentDraft(registry, form.getValues)));
  };

  const finishChatGPTSignIn = () => {
    setChatGPTSignIn(null);
    onSignedIn?.();
  };

  const closeAndReset = () => {
    onCancel();
    form.reset();
  };

  return (
    <Dialog open={open} onOpenChange={(open) => !open && closeAndReset()}>
      <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[600px]">
        <DialogHeader>
          <DialogTitle>
            {isEdit ? t("modelAdd.credentialModal.editTitle") : t("modelAdd.credentialModal.addTitle")}
          </DialogTitle>
        </DialogHeader>
        <FormProvider {...form}>
          <DeploymentMountedProvider rules={rules} value={{ control: form.control, registry }}>
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void (signsInWithChatGPT ? startChatGPTSignIn() : handleSubmit());
              }}
            >
              <MountedFormField
                label={t("modelAdd.credentialModal.credentialName")}
                name="credential_name"
                required
                rules={{ validate: { required: requiredRule(t("modelAdd.credentialModal.credentialNameRequired")) } }}
                className="mb-4"
              >
                {(control) => (
                  <Input
                    id={control.id}
                    value={typeof control.value === "string" ? control.value : ""}
                    onChange={control.onChange}
                    onBlur={control.onBlur}
                    placeholder={t("modelAdd.credentialModal.credentialNamePlaceholder")}
                    disabled={isEdit}
                  />
                )}
              </MountedFormField>

              <MountedFormField label={t("modelAdd.credentialModal.displayName")} name="display_name" className="mb-4">
                {(control) => (
                  <Input
                    id={control.id}
                    value={typeof control.value === "string" ? control.value : ""}
                    onChange={control.onChange}
                    onBlur={control.onBlur}
                    placeholder={t("modelAdd.credentialModal.displayNamePlaceholder")}
                  />
                )}
              </MountedFormField>

              <MountedFormField
                label={labelWithHint(
                  t("modelAdd.credentialModal.provider"),
                  t("modelAdd.credentialModal.providerHint"),
                )}
                name="custom_llm_provider"
                required
                rules={{ validate: { required: requiredRule(t("modelAdd.credentialModal.required")) } }}
                className="mb-4"
              >
                {(control) => {
                  const provider = typeof control.value === "string" ? control.value : null;
                  const displayName = getProviderLogoAndName(provider ?? "").displayName;
                  const selectedOption =
                    providerOptions.find(({ value }) => value === provider) ??
                    providerOptions.find(({ label }) => label === displayName);
                  return (
                    <SearchSelect
                      inputId={control.id}
                      placeholder={t("modelAdd.credentialModal.selectProvider")}
                      options={providerOptions}
                      value={selectedOption?.value ?? provider}
                      disabled={providerLocked}
                      onValueChange={(value) => {
                        control.onChange(value);
                        changeProvider(value);
                      }}
                    />
                  );
                }}
              </MountedFormField>

              {federatedProviderOf(selectedProvider) !== null && (
                <div className="mb-4 flex flex-col gap-2">
                  <label htmlFor={AUTH_METHOD_SELECT_ID} className="text-sm font-medium">
                    {labelWithHint(
                      t("modelAdd.credentialModal.authentication"),
                      t("modelAdd.credentialModal.authenticationHint"),
                    )}
                  </label>
                  <Select
                    items={authMethodItems.map((item) => ({ value: item.value, label: t(item.labelKey) }))}
                    value={authMethod}
                    onValueChange={(value) => changeAuthMethod(value as AuthMethod)}
                  >
                    <SelectTrigger id={AUTH_METHOD_SELECT_ID} className="w-full">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      {authMethodItems.map((item) => (
                        <SelectItem key={item.value} value={item.value}>
                          {t(item.labelKey)}
                        </SelectItem>
                      ))}
                    </SelectContent>
                  </Select>
                </div>
              )}

              {signsInWithChatGPT ? (
                <ChatGPTOwnerFields
                  ownerKind={chatGPTOwnerKind}
                  onOwnerKindChange={setChatGPTOwnerKind}
                  storedOwnerTeamId={storedOwner.teamId}
                  storedOwnerKeyHash={storedOwner.keyHash}
                />
              ) : (
                <ProviderSpecificFields
                  selectedProvider={selectedProvider}
                  hiddenFieldKeys={selection.authMethod === "federation" ? API_KEY_FIELDS : NO_HIDDEN_FIELDS}
                  initialAuthTypeId={initialAuthTypeId}
                  subscription={selection.authMethod === "claude_subscription"}
                  fieldValidators={providerFieldValidators(selection)}
                />
              )}

              {selection.authMethod === "federation" && (
                <FederationFields
                  selection={selection}
                  onIdentitySourceChange={setIdentitySource}
                  storedValues={storedValues}
                />
              )}

              <InternalIssuerJwks panel={jwksPanelFor(existingCredential, selection)} />

              <div className="flex justify-between items-center">
                <SimpleTooltip content={t("modelAdd.credentialModal.helpTooltip")}>
                  <a href="https://github.com/BerriAI/litellm/issues" className="text-sm text-primary hover:underline">
                    {t("modelAdd.credentialModal.needHelp")}
                  </a>
                </SimpleTooltip>

                <div>
                  <Button variant="outline" className="mr-2.5" onClick={closeAndReset}>
                    {t("modelAdd.credentialModal.cancel")}
                  </Button>
                  <Button type="submit">{t(credentialSubmitLabelKey(signsInWithChatGPT, mode))}</Button>
                </div>
              </div>
            </form>
          </DeploymentMountedProvider>
        </FormProvider>
        {chatGPTSignIn && (
          <ChatGPTSignInModal
            credentialName={chatGPTSignIn.credentialName}
            request={chatGPTSignIn.request}
            onClose={() => setChatGPTSignIn(null)}
            onConnected={finishChatGPTSignIn}
          />
        )}
      </DialogContent>
    </Dialog>
  );
}
