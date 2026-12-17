import { availableRoleDisplayLabel } from "@/utils/roles";
import { useQueryClient } from "@tanstack/react-query";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { Alert, AlertDescription, AlertTitle } from "@/components/shared/Alert";
import { ChevronRight, CircleHelp, Info, UserPlus } from "lucide-react";
import React, { useEffect, useState } from "react";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import TeamDropdown from "./common_components/team_dropdown";
import { getModelDisplayName } from "./key_team_helpers/fetch_available_models_team_key";
import { BudgetWindowEntry, BudgetWindowsEditor } from "./key_team_helpers/BudgetWindowsEditor";
import { hasIncompleteBudgetLimits } from "./key_team_helpers/budgetLimitsPayload";
import { ModelMaxBudget, ModelMaxBudgetField } from "./key_team_helpers/ModelMaxBudgetEditor";
import { toast } from "@/lib/toast";
import {
  getProxyBaseUrl,
  getProxyUISettings,
  invitationCreateCall,
  modelAvailableCall,
  userCreateCall,
} from "./networking";
import OnboardingModal, { InvitationLink } from "./onboarding_link";
import { useZodForm } from "@/lib/forms/useZodForm";
import { buildCreateUserPayload } from "./user-create/mapper";
import { createUserSchema, USER_ALIAS_PATTERN, type CreateUserFormValues } from "./user-create/schema";

// Helper function to generate UUID compatible across all environments
const generateUUID = (): string => {
  if (typeof crypto !== "undefined" && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  // Fallback UUID generation for environments without crypto.randomUUID
  return "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx".replace(/[xy]/g, function (c) {
    const r = (Math.random() * 16) | 0;
    const v = c == "x" ? r : (r & 0x3) | 0x8;
    return v.toString(16);
  });
};

interface CreateuserProps {
  userID: string;
  accessToken: string;
  possibleUIRoles: null | Record<string, Record<string, string>>;
  onUserCreated?: (userId: string) => void;
  isEmbedded?: boolean;
  premiumUser?: boolean;
}

// Define an interface for the UI settings
interface UISettings {
  PROXY_BASE_URL: string | null;
  PROXY_LOGOUT_URL: string | null;
  DEFAULT_TEAM_DISABLED: boolean;
  SSO_ENABLED: boolean;
}

const EMBEDDED_DEFAULTS: CreateUserFormValues = {
  supply_user_id: false,
  user_id: "",
  user_email: undefined,
  user_alias: undefined,
  user_role: "internal_user_viewer",
  team_id: undefined,
  metadata: undefined,
  send_invite_email: true,
};

const STANDALONE_DEFAULTS: CreateUserFormValues = {
  supply_user_id: false,
  user_id: "",
  user_email: undefined,
  user_alias: undefined,
  user_role: "internal_user_viewer",
  team_id: undefined,
  organization_ids: undefined,
  metadata: undefined,
  send_invite_email: true,
};

const SSO_INVITE_LIFETIME_MS = 7 * 24 * 60 * 60 * 1000;

const buildSsoInvitationLink = (userId: string, createdBy: string): InvitationLink => {
  const now = new Date();
  return {
    id: generateUUID(),
    user_id: userId,
    is_accepted: false,
    accepted_at: null,
    expires_at: new Date(now.getTime() + SSO_INVITE_LIFETIME_MS),
    created_at: now,
    created_by: createdBy,
    updated_at: now,
    updated_by: createdBy,
    has_user_setup_sso: true,
  };
};

const labelWithHint = (label: string, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  </>
);

const EmailInvitationsNotice: React.FC = () => {
  const { t } = useTranslation();
  return (
    <Alert variant="info" className="mb-4">
      <Info />
      <AlertTitle>{t("users.createUser.emailNotice.title")}</AlertTitle>
      <AlertDescription>
        {t("users.createUser.emailNotice.body")}{" "}
        <a href="https://docs.litellm.ai/docs/proxy/email" target="_blank" rel="noreferrer">
          {t("users.createUser.emailNotice.docsLink")}
        </a>
      </AlertDescription>
    </Alert>
  );
};

export const CreateUserButton: React.FC<CreateuserProps> = ({
  userID,
  accessToken,
  possibleUIRoles,
  onUserCreated,
  isEmbedded = false,
  premiumUser = false,
}) => {
  const { t } = useTranslation();
  const controlPlane = useControlPlane();
  const queryClient = useQueryClient();
  const [uiSettings, setUISettings] = useState<UISettings | null>(null);
  const defaultValues = isEmbedded ? EMBEDDED_DEFAULTS : STANDALONE_DEFAULTS;
  const form = useZodForm(createUserSchema, { defaultValues });
  const supplyUserId = useWatch({ control: form.control, name: "supply_user_id" });
  const [isModalVisible, setIsModalVisible] = useState(false);
  const [apiuser, setApiuser] = useState<boolean>(false);
  const [userModels, setUserModels] = useState<string[]>([]);
  const [budgetLimits, setBudgetLimits] = useState<BudgetWindowEntry[]>([]);
  const [modelMaxBudget, setModelMaxBudget] = useState<ModelMaxBudget>({});
  const [isPersonalKeyOpen, setIsPersonalKeyOpen] = useState(false);
  const [isInvitationLinkModalVisible, setIsInvitationLinkModalVisible] = useState(false);
  const [invitationLinkData, setInvitationLinkData] = useState<InvitationLink | null>(null);
  const [baseUrl, setBaseUrl] = useState<string | null>(null);
  const { data: organizations = [] } = useOrganizations();
  const organizationOptions = organizations.map((org) => ({
    label: `${org.organization_alias} (${org.organization_id})`,
    value: org.organization_id ?? "",
  }));

  useEffect(() => {
    const fetchData = async () => {
      try {
        const userRole = "any";
        const modelDataResponse = await modelAvailableCall(accessToken, userID, userRole);
        const availableModels = [];
        for (let i = 0; i < modelDataResponse.data.length; i++) {
          const model = modelDataResponse.data[i];
          availableModels.push(model.id);
        }
        setUserModels(availableModels);
        if (!controlPlane) setUISettings(await getProxyUISettings(accessToken));
      } catch (error) {
        console.error("Error fetching model data:", error);
      }
    };

    setBaseUrl(getProxyBaseUrl());
    fetchData();
  }, []);

  const handleCancel = () => {
    setIsModalVisible(false);
    setApiuser(false);
    setBudgetLimits([]);
    setModelMaxBudget({});
    form.reset(defaultValues);
  };

  const showInvitationLink = (userId: string) => {
    if (controlPlane) return;
    if (uiSettings?.SSO_ENABLED) {
      setInvitationLinkData(buildSsoInvitationLink(userId, userID));
      setIsInvitationLinkModalVisible(true);
    } else {
      invitationCreateCall(accessToken, userId).then((data) => {
        data.has_user_setup_sso = false;
        setInvitationLinkData(data);
        setIsInvitationLinkModalVisible(true);
      });
    }
  };

  const validateCreateInputs = (formValues: CreateUserFormValues): boolean => {
    if (formValues.supply_user_id && !formValues.user_id?.trim()) {
      form.setError("user_id", { message: t("users.createUser.fields.userIdRequired") }, { shouldFocus: true });
      return false;
    }
    if (formValues.supply_user_id && formValues.user_id?.includes("\u0000")) {
      form.setError("user_id", { message: t("users.createUser.fields.userIdContainsNul") }, { shouldFocus: true });
      return false;
    }
    const trimmedAlias = formValues.user_alias?.trim();
    if (trimmedAlias && !USER_ALIAS_PATTERN.test(trimmedAlias)) {
      form.setError("user_alias", { message: t("users.createUser.fields.userAliasInvalid") }, { shouldFocus: true });
      return false;
    }
    if (hasIncompleteBudgetLimits(budgetLimits)) {
      toast.fromError(t("keyTeamHelpers.budgetWindowsEditor.incompleteError"));
      return false;
    }
    return true;
  };

  const handleCreate = async (formValues: CreateUserFormValues) => {
    if (!validateCreateInputs(formValues)) {
      return;
    }
    try {
      toast.info(t("users.createUser.toasts.makingApiCall"));
      if (!isEmbedded) {
        setIsModalVisible(true);
      }
      const payload = buildCreateUserPayload(formValues, isPersonalKeyOpen, budgetLimits, modelMaxBudget);
      const response = await userCreateCall(accessToken, null, payload);
      await queryClient.invalidateQueries({ queryKey: ["userList"] });
      setApiuser(true);
      const user_id = response.data?.user_id || response.user_id;

      if (onUserCreated && isEmbedded) {
        onUserCreated(user_id);
        setBudgetLimits([]);
        setModelMaxBudget({});
        form.reset(defaultValues);
        return;
      }

      showInvitationLink(user_id);

      toast.success(t("users.createUser.toasts.created"));
      setBudgetLimits([]);
      setModelMaxBudget({});
      form.reset(defaultValues);
      localStorage.removeItem("userData" + userID);
    } catch (error: any) {
      const errorMessage = error.response?.data?.detail || error?.message || t("users.createUser.toasts.createFailed");
      toast.fromError(errorMessage);
      console.error("Error creating the user:", error);
    }
  };

  const roleOptions = Object.entries(possibleUIRoles ?? {}).map(([role, { ui_label, description }]) => ({
    value: role,
    label: availableRoleDisplayLabel(role, ui_label),
    description,
  }));

  const userEmailField = (
    <FormField control={form.control} name="user_email" label={t("users.createUser.fields.userEmail")}>
      {({ ref, value, ...control }) => <Input {...control} ref={ref} value={value ?? ""} />}
    </FormField>
  );

  const userAliasField = (
    <FormField
      control={form.control}
      name="user_alias"
      label={t("users.createUser.fields.userAlias")}
      description={t("users.createUser.fields.userAliasDescription")}
    >
      {({ ref, value, ...control }) => (
        <Input
          {...control}
          ref={ref}
          value={value ?? ""}
          placeholder={t("users.createUser.fields.userAliasPlaceholder")}
        />
      )}
    </FormField>
  );

  const userIdField = (
    <>
      <FormField
        control={form.control}
        name="supply_user_id"
        label={t("users.createUser.fields.supplyUserId")}
        orientation="horizontal"
      >
        {({ id, value, onChange, onBlur }) => (
          <Checkbox
            id={id}
            checked={value}
            onCheckedChange={(checked) => {
              onChange(checked);
              form.resetField("user_id");
            }}
            onBlur={onBlur}
          />
        )}
      </FormField>
      {supplyUserId && (
        <FormField
          control={form.control}
          name="user_id"
          label={t("users.createUser.fields.userId")}
          description={t("users.createUser.fields.userIdDescription")}
        >
          {({ ref, value, ...control }) => <Input {...control} ref={ref} value={value ?? ""} />}
        </FormField>
      )}
    </>
  );

  const teamField = (
    <FormField
      control={form.control}
      name="team_id"
      label={t("users.createUser.fields.team")}
      description={t("users.createUser.fields.teamDescription")}
    >
      {({ id, value, onChange }) => <TeamDropdown id={id} value={value} onChange={onChange} />}
    </FormField>
  );

  const metadataField = (
    <FormField control={form.control} name="metadata" label={t("users.createUser.fields.metadata")}>
      {({ ref, value, ...control }) => (
        <Textarea
          {...control}
          ref={ref}
          value={value ?? ""}
          rows={4}
          placeholder={t("users.createUser.fields.metadataPlaceholder")}
        />
      )}
    </FormField>
  );

  const sendInviteEmailField = (
    <FormField
      control={form.control}
      name="send_invite_email"
      label={t("users.createUser.fields.sendInviteEmail")}
      orientation="horizontal"
    >
      {({ id, value, onChange, onBlur }) => (
        <Checkbox id={id} checked={value} onCheckedChange={onChange} onBlur={onBlur} />
      )}
    </FormField>
  );

  const roleField = (label: React.ReactNode) => (
    <FormField control={form.control} name="user_role" label={label}>
      {({ id, value, onChange }) => (
        <Select
          items={roleOptions}
          value={value === undefined || value === "" ? null : value}
          onValueChange={(selected: string | null) => onChange(selected ?? undefined)}
        >
          <SelectTrigger id={id} className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {roleOptions.map((option) => (
              <SelectItem key={option.value} value={option.value}>
                <span>{option.label}</span>
                <span className="ml-2 text-xs text-muted-foreground">{option.description}</span>
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      )}
    </FormField>
  );

  // Modify the return statement to handle embedded mode
  if (isEmbedded) {
    return (
      <TooltipProvider>
        <form onSubmit={form.handleSubmit(handleCreate)}>
          {!controlPlane && <EmailInvitationsNotice />}
          <FieldGroup>
            {userEmailField}
            {userAliasField}
            {userIdField}
            {roleField(t("users.createUser.fields.userRole"))}
            {teamField}
            {metadataField}
            {sendInviteEmailField}
          </FieldGroup>
          <div className="mt-4 text-right">
            <Button type="submit">{t("users.createUser.createButton")}</Button>
          </div>
        </form>
      </TooltipProvider>
    );
  }

  // Original return for standalone mode
  return (
    <>
      <Button type="button" onClick={() => setIsModalVisible(true)}>
        {t("users.createUser.openButton")}
      </Button>
      <Dialog open={isModalVisible} onOpenChange={(open) => !open && handleCancel()}>
        <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[800px]">
          <DialogHeader>
            <DialogTitle>{t("users.createUser.title")}</DialogTitle>
          </DialogHeader>
          <div className="flex flex-col gap-3">
            <p className="mb-1 text-sm text-foreground">{t("users.createUser.subtitle")}</p>
            {!controlPlane && <EmailInvitationsNotice />}
          </div>
          <TooltipProvider>
            <form onSubmit={form.handleSubmit(handleCreate)}>
              <FieldGroup>
                {userEmailField}
                {userAliasField}
                {userIdField}
                {roleField(
                  labelWithHint(t("users.createUser.fields.globalRole"), t("users.createUser.fields.globalRoleHint")),
                )}
                {teamField}

                <FormField
                  control={form.control}
                  name="organization_ids"
                  label={t("users.createUser.fields.organization")}
                  description={t("users.createUser.fields.organizationDescription")}
                >
                  {({ id, value, onChange }) => (
                    <Select
                      multiple
                      items={organizationOptions}
                      value={value ?? []}
                      onValueChange={(selected: string[]) => onChange(selected.length === 0 ? undefined : selected)}
                    >
                      <SelectTrigger id={id} className="w-full">
                        <SelectValue placeholder={t("users.createUser.fields.organizationPlaceholder")}>
                          {(selected: string[]) =>
                            selected.length === 0
                              ? t("users.createUser.fields.organizationPlaceholder")
                              : organizationOptions
                                  .filter((option) => selected.includes(option.value))
                                  .map((option) => option.label)
                                  .join(", ")
                          }
                        </SelectValue>
                      </SelectTrigger>
                      <SelectContent>
                        {organizationOptions.map((option) => (
                          <SelectItem key={option.value} value={option.value}>
                            {option.label}
                          </SelectItem>
                        ))}
                      </SelectContent>
                    </Select>
                  )}
                </FormField>

                <Field>
                  <FieldLabel>
                    {labelWithHint(
                      t("keyDetail.keyEditView.fields.budgetWindows"),
                      t("keyDetail.keyEditView.fields.budgetWindowsHint"),
                    )}
                  </FieldLabel>
                  <BudgetWindowsEditor value={budgetLimits} onChange={setBudgetLimits} />
                </Field>

                <ModelMaxBudgetField
                  premiumUser={premiumUser}
                  value={modelMaxBudget}
                  onChange={setModelMaxBudget}
                  availableModels={userModels}
                  hint={t("users.editView.fields.modelMaxBudgetHint")}
                />

                {metadataField}
                {sendInviteEmailField}

                <Collapsible open={isPersonalKeyOpen} onOpenChange={setIsPersonalKeyOpen}>
                  <CollapsibleTrigger className="flex w-full items-center gap-2 rounded-md border border-border px-3 py-2 text-left text-sm font-semibold text-foreground">
                    <ChevronRight
                      className={`size-4 transition-transform ${isPersonalKeyOpen ? "rotate-90" : ""}`}
                      aria-hidden
                    />
                    {t("users.createUser.fields.personalKeyCreation")}
                  </CollapsibleTrigger>
                  <CollapsibleContent className="pt-4">
                    <FormField
                      control={form.control}
                      name="models"
                      label={labelWithHint(
                        t("users.createUser.fields.models"),
                        t("users.createUser.fields.modelsHint"),
                      )}
                      description={t("users.createUser.fields.modelsDescription")}
                    >
                      {({ value, onChange }) => (
                        <MultiSelect
                          options={[
                            { label: t("users.createUser.fields.allProxyModels"), value: "all-proxy-models" },
                            { label: t("users.createUser.fields.noDefaultModels"), value: "no-default-models" },
                            ...userModels.map((model) => ({ label: getModelDisplayName(model), value: model })),
                          ]}
                          value={value ?? []}
                          onValueChange={onChange}
                          placeholder={t("users.createUser.fields.modelsPlaceholder")}
                        />
                      )}
                    </FormField>
                  </CollapsibleContent>
                </Collapsible>
              </FieldGroup>

              <div className="sticky bottom-0 -mx-6 mt-4 -mb-6 flex justify-end border-t bg-popover px-6 py-4">
                <Button type="submit">
                  <UserPlus />
                  {t("users.createUser.submitButton")}
                </Button>
              </div>
            </form>
          </TooltipProvider>
        </DialogContent>
      </Dialog>
      {apiuser && (
        <OnboardingModal
          isInvitationLinkModalVisible={isInvitationLinkModalVisible}
          setIsInvitationLinkModalVisible={setIsInvitationLinkModalVisible}
          baseUrl={baseUrl || ""}
          invitationLinkData={invitationLinkData}
        />
      )}
    </>
  );
};
