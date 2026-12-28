import { canDetachKeyProject, KeyProjectField } from "./KeyProjectField";
import GuardrailSelector from "@/components/guardrails/GuardrailSelector";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import PolicySelector from "@/components/policies/PolicySelector";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { TooltipProvider } from "@/components/ui/tooltip";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { SearchSelect, SearchSelectOption } from "@/components/shared/SearchSelect";
import React, { useEffect, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { hasCapability } from "../../utils/capabilities";
import { isProxyAdminRole, rolesWithWriteAccess } from "../../utils/roles";
import AccessGroupSelector from "../common_components/AccessGroupSelector";
import BudgetDurationDropdown from "../common_components/budget_duration_dropdown";
import { mapInternalToDisplayNames } from "../callback_info_helpers";
import KeyLifecycleSettings from "../common_components/KeyLifecycleSettings";
import ModelAliasManager from "../common_components/ModelAliasManager";
import PassThroughRoutesSelector from "../common_components/PassThroughRoutesSelector";
import OrganizationDropdown from "../common_components/OrganizationDropdown";
import RouterSettingsAccordion, { RouterSettingsAccordionRef } from "../common_components/RouterSettingsAccordion";
import { routerSettingsEditorValue, routerSettingsUpdate } from "../common_components/routerSettingsPayload";
import { estimateTooltips, withNormalizedEstimates } from "./estimatedOutputTokens";
import { keyAliasesUpdate, storedKeyAliases } from "./keyAliasesPayload";
import {
  currentValuePlaceholder,
  keyTypeFromRoutes,
  modelSentinelOptions,
  parseAllowedRoutes,
} from "./keyEditFieldNormalizers";
import {
  KeyAgentAndSkillFields,
  KeyBudgetNumberField,
  KeyMetadataField,
  KeyRateLimitFields,
  KeyTypeSelect,
  labelWithHint,
  moveMetadataBudgetAlertsToKeyRows,
  moveMetadataTagsToTagsField,
} from "./KeyEditViewControls";
import {
  KeyEditFormValues,
  keyEditFormSchema,
  McpServersAndGroups,
  toKeyEditFormValues,
  toSubmittedValues,
  clearMcpGrants,
  writeMcpToolPermissions,
} from "./keyEditFormValues";
import { BudgetAlertEmailsEditor } from "../key_team_helpers/BudgetAlertEmailsEditor";
import { BudgetFallbacksEditor } from "../key_team_helpers/BudgetFallbacksEditor";
import { END_USER_BUDGET_HINT, EndUserBudgetSelect } from "../key_team_helpers/EndUserBudgetSelect";
import { KeyBudgetPresetSelect } from "../key_team_helpers/KeyBudgetPresetSelect";
import { budgetPresetUpdate } from "../shared/keyBudgetPreset";
import {
  endUserBudgetIdUpdate,
  keyOffersEndUserBudget,
  storedEndUserBudgetId,
} from "../key_team_helpers/endUserBudgetPayload";
import { ModelMaxBudgetField } from "../key_team_helpers/ModelMaxBudgetEditor";
import {
  ModelRateLimitEditor,
  type ModelRateLimitEntry,
  modelLimitsToRows,
  modelRowsToLimits,
  perModelLimitOptions,
  sameModelLimits,
} from "../key_team_helpers/ModelRateLimitEditor";
import { useModelMaxBudgetField } from "../key_team_helpers/useModelMaxBudgetField";
import { BudgetWindowEntry, BudgetWindowsEditor } from "../key_team_helpers/BudgetWindowsEditor";
import {
  TagRateLimitEditor,
  TagRateLimitEntry,
  tagLimitsToRows,
  tagRowsToLimits,
} from "../key_team_helpers/TagRateLimitEditor";
import { excludeProxyWideSentinel, hasAllModelsSentinel } from "../key_team_helpers/fetch_available_models_team_key";
import { KeyResponse } from "../key_team_helpers/key_list";
import MCPServerSelector from "../mcp_server_management/MCPServerSelector";
import MCPToolPermissions from "../mcp_server_management/MCPToolPermissions";
import { toast } from "@/lib/toast";
import { getPromptsList, modelAvailableCall, tagListCall } from "../networking";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { fetchTeamModels } from "../organisms/create_key_button";
import NumericalInput from "../shared/numerical_input";
import { MultiSelect } from "../shared/MultiSelect";
import { TagsInput } from "@/app/(dashboard)/guardrails/_components/content_filter/TagsInput";
import { Tag } from "../tag_management/types";
import EditLoggingSettings from "../team/EditLoggingSettings";
import { useZodForm } from "@/lib/forms/useZodForm";
import { SemanticCacheJsonControls } from "@/components/shared/SemanticCacheControls";
import VectorStoreSelector from "../vector_store_management/VectorStoreSelector";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

interface KeyEditViewProps {
  keyData: KeyResponse;
  onCancel: () => void;
  onSubmit: (values: any, dirtyFields: readonly string[]) => Promise<void>;
  teams?: any[] | null;
  accessToken: string | null;
  userID: string | null;
  userRole: string | null;
  premiumUser?: boolean;
  editingMemberKeyAsTeamAdmin?: boolean;
  isViewOnly?: boolean;
}

const sessionKey = (keyData: KeyResponse) => keyData.token || keyData.token_id;

export const KeyEditView = (props: KeyEditViewProps) => <KeyEditSession key={sessionKey(props.keyData)} {...props} />;

function KeyEditSession({
  keyData,
  onCancel,
  onSubmit,
  teams,
  accessToken,
  userID,
  userRole,
  premiumUser = false,
  editingMemberKeyAsTeamAdmin = false,
  isViewOnly = false,
}: KeyEditViewProps) {
  const { t } = useTranslation();
  const canEditGuardrails = premiumUser || (userRole != null && rolesWithWriteAccess.includes(userRole));
  const controlPlane = useControlPlane();
  const canViewPolicies = !controlPlane && hasCapability(userRole, "viewPolicies");
  const canViewPrompts = !controlPlane && hasCapability(userRole, "viewPrompts");
  const canEditEstimates = userRole != null && isProxyAdminRole(userRole);
  const canEditBudgetPreset = userRole != null && isProxyAdminRole(userRole);
  const estimateTooltip = estimateTooltips(canEditEstimates);
  const form = useZodForm<KeyEditFormValues, KeyEditFormValues>(keyEditFormSchema, {
    // Refresh untouched fields without erasing the user's in-progress edits.
    values: toKeyEditFormValues(keyData),
    resetOptions: { keepDirtyValues: true },
  });
  const { dirtyFields } = form.formState;
  const [promptsList, setPromptsList] = useState<string[]>([]);
  const [tagsList, setTagsList] = useState<Record<string, Tag>>({});
  const team = teams?.find((team) => team.team_id === keyData.team_id);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [disabledCallbacks, setDisabledCallbacks] = useState<string[]>(
    Array.isArray(keyData.metadata?.litellm_disabled_callbacks)
      ? mapInternalToDisplayNames(keyData.metadata.litellm_disabled_callbacks)
      : [],
  );
  const [autoRotationEnabled, setAutoRotationEnabled] = useState<boolean>(keyData.auto_rotate || false);
  const [rotationInterval, setRotationInterval] = useState<string>(keyData.rotation_interval || "");
  const [neverExpire, setNeverExpire] = useState<boolean>(!keyData.expires);
  const [isKeySaving, setIsKeySaving] = useState(false);
  const [budgetLimits, setBudgetLimits] = useState<BudgetWindowEntry[]>(
    Array.isArray(keyData.budget_limits) ? keyData.budget_limits : [],
  );
  const [tagRateLimits, setTagRateLimits] = useState<TagRateLimitEntry[]>(
    tagLimitsToRows(keyData.metadata?.tag_rpm_limit),
  );
  const [modelRateLimits, setModelRateLimits] = useState<ModelRateLimitEntry[]>(() =>
    modelLimitsToRows(keyData.metadata?.model_tpm_limit, keyData.metadata?.model_rpm_limit),
  );
  const [loadedModelLimits] = useState(() => modelRowsToLimits(modelRateLimits));
  const [budgetFallbacks, setBudgetFallbacks] = useState<Record<string, string[]>>(
    keyData.budget_fallbacks && typeof keyData.budget_fallbacks === "object" ? keyData.budget_fallbacks : {},
  );
  const [storedAliases] = useState(() => storedKeyAliases(keyData.aliases));
  const [modelAliases, setModelAliases] = useState(storedAliases);
  const modelBudget = useModelMaxBudgetField(keyData.token, keyData.model_max_budget);
  const storedEndUserBudgetIdValue = storedEndUserBudgetId(keyData.metadata);
  const [endUserBudgetId, setEndUserBudgetId] = useState<string | null>(storedEndUserBudgetIdValue || null);
  const [budgetPresetId, setBudgetPresetId] = useState<string | null>(keyData.budget_id || null);
  const routerSettingsRef = useRef<RouterSettingsAccordionRef>(null);
  const keyTypeFieldId = React.useId();
  const budgetPresetFieldId = React.useId();
  const endUserBudgetFieldId = React.useId();
  const { data: organizations, isLoading: isOrganizationsLoading } = useOrganizations();
  const hasProject = Boolean(keyData.project_id);
  const canChangeOrganization = userRole === "Admin" && !hasProject;
  const detachProject = hasProject && form.watch("project_id") === null;
  const canDetachProject = canDetachKeyProject(team, organizations, userID, userRole);

  const selectedOrganizationId = form.watch("organization_id") ?? null;
  const allowedRoutesValue = form.watch("allowed_routes");
  const selectedModels = (form.watch("models") as string[] | undefined) ?? [];
  const allowedRoutes = parseAllowedRoutes(allowedRoutesValue);
  const isModelsDisabled = allowedRoutes.includes("management_routes") || allowedRoutes.includes("info_routes");
  const mcpSelection = form.watch("mcp_servers_and_groups") as McpServersAndGroups | undefined;
  const mcpScope = { teamId: form.watch("team_id") ?? null, userId: keyData.user_id };
  const mcpToolPermissions = form.watch("mcp_tool_permissions");

  useEffect(() => {
    const fetchModels = async () => {
      if (!userID || !userRole || !accessToken) return;

      try {
        if (keyData.team_id === null) {
          // Fetch user models if no team
          const model_available = await modelAvailableCall(accessToken, userID, userRole);
          const available_model_names = model_available["data"].map((element: { id: string }) => element.id);
          setAvailableModels(excludeProxyWideSentinel(available_model_names));
        } else if (team?.team_id) {
          // Fetch team models if team exists
          const models = await fetchTeamModels(userID, userRole, accessToken, team.team_id);
          setAvailableModels(excludeProxyWideSentinel(Array.from(new Set([...team.models, ...models]))));
        }
      } catch (error) {
        console.error("Error fetching models:", error);
      }
    };

    const fetchPrompts = async () => {
      if (!accessToken) return;
      try {
        const response = await getPromptsList(accessToken);
        setPromptsList(Array.from(new Set(response.prompts.map((prompt) => prompt.prompt_id))));
      } catch (error) {
        console.error("Failed to fetch prompts:", error);
      }
    };

    if (canViewPrompts) fetchPrompts();
    fetchModels();
  }, [userID, userRole, accessToken, team, keyData.team_id, canViewPrompts]);

  // Sync disabled callbacks with form when component mounts
  useEffect(() => {
    form.setValue("disabled_callbacks", disabledCallbacks, { shouldDirty: true });
  }, [form, disabledCallbacks]);

  // Sync auto-rotation state with form values
  useEffect(() => {
    form.setValue("auto_rotate", autoRotationEnabled, { shouldDirty: true });
  }, [autoRotationEnabled, form]);

  useEffect(() => {
    if (rotationInterval) form.setValue("rotation_interval", rotationInterval, { shouldDirty: true });
  }, [rotationInterval, form]);

  // Fetch tags for selector
  useEffect(() => {
    const fetchTags = async () => {
      if (!accessToken) return;
      try {
        const response = await tagListCall(accessToken);
        setTagsList(response);
      } catch (error) {
        toast.fromError(t("keyDetail.keyEditView.errors.fetchTags") + error);
      }
    };
    fetchTags();
  }, [accessToken, t]);

  const handleSubmit = async (values: any) => {
    try {
      setIsKeySaving(true);

      // Parse allowed_routes from comma-separated string to array
      if (typeof values.allowed_routes === "string") {
        const trimmedInput = values.allowed_routes.trim();
        if (trimmedInput === "") {
          values.allowed_routes = [];
        } else {
          values.allowed_routes = trimmedInput
            .split(",")
            .map((route: string) => route.trim())
            .filter((route: string) => route.length > 0);
        }
      }
      // If it's already an array (shouldn't happen, but handle it), keep as is

      // Backend rejects non-empty allowed_routes from non-admins, so re-sending
      // an unchanged value 403s a team admin. Set compare tolerates reorder.
      const originalRoutesSet = new Set<string>(Array.isArray(keyData.allowed_routes) ? keyData.allowed_routes : []);
      const submittedRoutesSet = new Set<string>(Array.isArray(values.allowed_routes) ? values.allowed_routes : []);
      const allowedRoutesUnchanged =
        originalRoutesSet.size === submittedRoutesSet.size &&
        [...submittedRoutesSet].every((r) => originalRoutesSet.has(r));
      if (allowedRoutesUnchanged) {
        delete values.allowed_routes;
      }

      if (neverExpire) {
        values.duration = null;
      }

      if (keyData.budget_duration && !values.budget_duration) {
        values.budget_duration = null;
      }

      // Reconcile multi-window budget limits from the editor state, dropping
      // incomplete entries (no max_budget). The backend treats any budget_limits
      // in a /key/update request as an admin-only budget change, so re-sending
      // the stored windows on an unrelated edit 403s a non-admin key owner
      // (issue #33246). Only send the field when the user actually changed the
      // windows, mirroring how allowed_routes is dropped above when unchanged:
      // compare on (duration, cap), ignoring server-owned reset_at and order.
      // Sending [] clears every window, so send it only when the user removed
      // the last one; otherwise leave the field off (JSON.stringify drops the
      // undefined key) so an unchanged or incomplete editor state never touches
      // storage.
      const windowSignature = (windows: Array<{ budget_duration: string; max_budget: number | null }> | undefined) =>
        (windows ?? [])
          .filter((w) => w.budget_duration && w.max_budget !== null && w.max_budget !== undefined)
          .map((w) => `${w.budget_duration}:${w.max_budget}`)
          .sort()
          .join("|");
      const validWindows = budgetLimits.filter(
        (w) => w.budget_duration && w.max_budget !== null && w.max_budget !== undefined,
      );
      const budgetLimitsUnchanged = windowSignature(keyData.budget_limits) === windowSignature(validWindows);
      if (budgetLimitsUnchanged) {
        // no-op: leave budget_limits off the payload
      } else if (validWindows.length > 0) {
        values.budget_limits = validWindows;
      } else if (budgetLimits.length === 0) {
        values.budget_limits = [];
      }

      // Always send the current per-tag limit map so removing every row
      // clears the stored limits ({} overwrites the metadata field).
      const { tag_rpm_limit } = tagRowsToLimits(tagRateLimits);
      values.tag_rpm_limit = tag_rpm_limit;
      const modelLimits = modelRowsToLimits(modelRateLimits);
      const modelLimitsEdited = !sameModelLimits(modelLimits, loadedModelLimits);
      if (modelLimitsEdited) {
        Object.assign(values, modelLimits);
      }

      const hadExistingFallbacks = keyData.budget_fallbacks != null && Object.keys(keyData.budget_fallbacks).length > 0;
      if (Object.keys(budgetFallbacks).length > 0) {
        values.budget_fallbacks = budgetFallbacks;
      } else if (hadExistingFallbacks) {
        values.budget_fallbacks = {};
      }

      const aliasesUpdate = keyAliasesUpdate(modelAliases, storedAliases);
      if (aliasesUpdate !== undefined) {
        values.aliases = aliasesUpdate;
      }

      modelBudget.applyTo(values);

      const endUserBudgetUpdate = endUserBudgetIdUpdate(endUserBudgetId, storedEndUserBudgetIdValue);
      if (endUserBudgetUpdate !== undefined) {
        values.end_user_budget_id = endUserBudgetUpdate;
      }

      const budgetPresetChange = budgetPresetUpdate(budgetPresetId, keyData.budget_id);
      if (budgetPresetChange !== undefined) {
        values.budget_id = budgetPresetChange;
      }

      const routerSettings = routerSettingsUpdate(
        routerSettingsRef.current?.getValue()?.router_settings,
        keyData.router_settings,
      );
      if (routerSettings) {
        values.router_settings = routerSettings;
      }

      await onSubmit(
        withNormalizedEstimates({
          ...values,
          ...(detachProject && canDetachProject ? { project_id: null } : {}),
        }),
        [
          ...Object.keys(form.formState.dirtyFields),
          ...(budgetLimitsUnchanged ? [] : ["budget_limits"]),
          ...(modelLimitsEdited ? ["model_tpm_limit", "model_rpm_limit"] : []),
          ...(aliasesUpdate === undefined ? [] : ["aliases"]),
        ],
      );
    } finally {
      setIsKeySaving(false);
    }
  };

  const handleOrganizationChange = (setField: (value: string | null) => void, orgId: string | null) => {
    setField(orgId);
    form.setValue("team_id", null, { shouldDirty: true });
  };

  const handleTeamChange = (setField: (value: string | null) => void, teamId: string | null) => {
    setField(teamId);
    clearMcpGrants(form.setValue);
    const organizationId = teams?.find((t) => t.team_id === teamId)?.organization_id;
    if (!organizationId) return;
    form.setValue("organization_id", organizationId, { shouldDirty: true });
  };

  const handleDisabledCallbacksChange = (internalValues: string[]) => {
    setDisabledCallbacks(mapInternalToDisplayNames(internalValues));
    form.setValue("disabled_callbacks", internalValues, { shouldDirty: true });
  };

  const modelOptions = [
    ...modelSentinelOptions(keyData.team_id, team != null, t),
    ...availableModels.map((model) => ({
      value: model,
      label: model,
      disabled: hasAllModelsSentinel(selectedModels),
    })),
  ];

  const visibleTeams =
    canChangeOrganization && selectedOrganizationId
      ? teams?.filter((t) => t.organization_id === selectedOrganizationId)
      : teams;

  const teamOptionsFor = (selectedTeamId: string | null): SearchSelectOption[] => {
    const selectedTeamOutsideFilter = teams?.find((t) => t.team_id === selectedTeamId && !visibleTeams?.includes(t));
    return [...(selectedTeamOutsideFilter ? [selectedTeamOutsideFilter] : []), ...(visibleTeams ?? [])].map(
      ({ team_id, team_alias }: { team_id: string; team_alias?: string | null }) => ({
        label: team_alias || "-",
        value: team_id,
        sublabel: team_id,
      }),
    );
  };

  const submitForm = (event: React.FormEvent<HTMLFormElement>) => {
    moveMetadataTagsToTagsField(form, t);
    if (!editingMemberKeyAsTeamAdmin) moveMetadataBudgetAlertsToKeyRows(form, t);
    return form.handleSubmit((values) =>
      handleSubmit(
        toSubmittedValues(values, {
          canViewPolicies,
          canViewPrompts,
          allowedIpsChanged: isProxyAdminRole(userRole ?? "") && form.getFieldState("allowed_ips").isDirty,
        }),
      ),
    )(event);
  };

  return (
    <TooltipProvider>
      <form onSubmit={submitForm}>
        <FieldGroup>
          <FormField control={form.control} name="key_alias" label={t("keyDetail.keyEditView.fields.keyAlias")}>
            {(field) => <Input {...field} value={(field.value as string | undefined) ?? ""} />}
          </FormField>

          <FormField
            control={form.control}
            name="models"
            label={t("keyDetail.keyEditView.fields.models")}
            description={isModelsDisabled ? t("keyDetail.keyEditView.fields.modelsDisabled") : undefined}
          >
            {({ value, onChange, id }) => (
              <MultiSelect
                id={id}
                options={modelOptions}
                value={isModelsDisabled ? [] : (value as string[] | undefined) ?? []}
                onValueChange={(next) => {
                  if (next.includes("all-team-models")) {
                    onChange(["all-team-models"]);
                  } else if (next.includes("all-proxy-models")) {
                    onChange(["all-proxy-models"]);
                  } else {
                    onChange(next);
                  }
                }}
                disabled={isModelsDisabled}
                placeholder={t("keyDetail.keyEditView.fields.modelsPlaceholder")}
              />
            )}
          </FormField>

          {!editingMemberKeyAsTeamAdmin && (
            <Field>
              <FieldLabel>
                {labelWithHint(
                  t("keyDetail.keyEditView.fields.modelAliases"),
                  t("keyDetail.keyEditView.fields.modelAliasesHint"),
                )}
              </FieldLabel>
              <div
                onKeyDown={(event) => {
                  if (event.key === "Enter" && event.target instanceof HTMLInputElement) event.preventDefault();
                }}
              >
                <ModelAliasManager
                  accessToken={accessToken || ""}
                  initialModelAliases={modelAliases}
                  onAliasUpdate={setModelAliases}
                  showExampleConfig={false}
                />
              </div>
            </Field>
          )}

          <Field>
            <FieldLabel htmlFor={keyTypeFieldId}>{t("keyDetail.keyEditView.fields.keyType")}</FieldLabel>
            <KeyTypeSelect
              id={keyTypeFieldId}
              value={keyTypeFromRoutes(allowedRoutes)}
              canPickManagement={
                !isViewOnly &&
                (isProxyAdminRole(userRole ?? "") || keyData.allowed_routes?.join() === "management_routes")
              }
              onChange={(value) => {
                switch (value) {
                  case "default":
                    form.setValue("allowed_routes", "", { shouldDirty: true });
                    break;
                  case "llm_api":
                    form.setValue("allowed_routes", "llm_api_routes", { shouldDirty: true });
                    break;
                  case "management":
                    form.setValue("allowed_routes", "management_routes", { shouldDirty: true });
                    form.setValue("models", [], { shouldDirty: true });
                    break;
                }
              }}
            />
          </Field>

          <FormField
            control={form.control}
            name="allowed_routes"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.allowedRoutes"),
              t("keyDetail.keyEditView.fields.allowedRoutesHint"),
            )}
          >
            {(field) => (
              <Input
                {...field}
                value={(field.value as string | undefined) ?? ""}
                placeholder={t("keyDetail.keyEditView.fields.allowedRoutesPlaceholder")}
              />
            )}
          </FormField>

          {isProxyAdminRole(userRole ?? "") && (
            <FormField control={form.control} name="allowed_ips" label={t("keyDetail.keyEditView.fields.allowedIps")}>
              {(field) => (
                <Input
                  {...field}
                  value={field.value ?? ""}
                  placeholder={t("keyDetail.keyEditView.fields.allowedIpsPlaceholder")}
                />
              )}
            </FormField>
          )}

          <KeyBudgetNumberField
            control={form.control}
            name="max_budget"
            label={t("keyDetail.keyEditView.fields.maxBudget")}
            placeholder={t("keyDetail.keyEditView.fields.maxBudgetPlaceholder")}
          />

          <KeyBudgetNumberField
            control={form.control}
            name="soft_budget"
            label={t("keyDetail.keyEditView.fields.softBudget")}
            placeholder={t("keyDetail.keyEditView.fields.softBudgetPlaceholder")}
          />

          {!editingMemberKeyAsTeamAdmin && (
            <BudgetAlertEmailsEditor
              control={form.control}
              name="max_budget_alert_emails"
              label={labelWithHint(
                t("keyDetail.maxBudgetAlertEmails.budgetAlertThresholds"),
                t("keyDetail.maxBudgetAlertEmails.budgetAlertThresholdsHint"),
              )}
              text={{
                thresholdPlaceholder: t("keyDetail.maxBudgetAlertEmails.thresholdPlaceholder"),
                recipientsPlaceholder: t("keyDetail.maxBudgetAlertEmails.recipientsPlaceholder"),
                removeThreshold: t("keyDetail.maxBudgetAlertEmails.removeThreshold"),
                addThreshold: t("keyDetail.maxBudgetAlertEmails.addThreshold"),
              }}
            />
          )}

          <FormField
            control={form.control}
            name="budget_duration"
            label={t("keyDetail.keyEditView.fields.resetBudget")}
          >
            {({ value, onChange, id }) => (
              <BudgetDurationDropdown
                id={id}
                value={value as string | null}
                onChange={(next) => onChange(next ?? null)}
                placeholder={t("keyDetail.keyEditView.fields.resetBudgetPlaceholder")}
              />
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
            key={keyData.token}
            premiumUser={premiumUser}
            value={modelBudget.value}
            onChange={modelBudget.setValue}
            availableModels={availableModels}
            usage={keyData.model_max_budget_usage}
            hint={t("keyDetail.keyEditView.fields.modelMaxBudgetHint")}
          />

          <Field>
            <FieldLabel>
              {labelWithHint(
                t("keyDetail.keyEditView.fields.budgetFallbacks"),
                t("keyDetail.keyEditView.fields.budgetFallbacksHint"),
              )}
            </FieldLabel>
            <BudgetFallbacksEditor
              value={budgetFallbacks}
              onChange={setBudgetFallbacks}
              availableModels={availableModels}
            />
          </Field>

          {canEditBudgetPreset && (
            <Field>
              <FieldLabel htmlFor={budgetPresetFieldId}>
                {labelWithHint(
                  t("keyDetail.keyEditView.fields.budgetPreset"),
                  t("keyDetail.keyEditView.fields.budgetPresetHint"),
                )}
              </FieldLabel>
              <KeyBudgetPresetSelect
                id={budgetPresetFieldId}
                accessToken={accessToken}
                value={budgetPresetId}
                onChange={setBudgetPresetId}
              />
            </Field>
          )}

          {keyOffersEndUserBudget(keyData.metadata) && (
            <Field>
              <FieldLabel htmlFor={endUserBudgetFieldId}>
                {labelWithHint(t("keyDetail.keyEditView.fields.defaultCustomerBudget"), t(END_USER_BUDGET_HINT))}
              </FieldLabel>
              <EndUserBudgetSelect
                id={endUserBudgetFieldId}
                accessToken={accessToken}
                value={endUserBudgetId}
                onChange={setEndUserBudgetId}
                canEdit={userRole != null && isProxyAdminRole(userRole)}
              />
            </Field>
          )}

          <KeyRateLimitFields control={form.control} />

          <FormField
            control={form.control}
            name="throttle_on_budget_exceeded"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.throttleOnBudgetExceeded"),
              t("keyDetail.keyEditView.fields.throttleOnBudgetExceededHint"),
            )}
          >
            {({ value, onChange, ref: _ref, ...field }) => (
              <Switch {...field} checked={Boolean(value)} onCheckedChange={onChange} />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="enable_prompt_caching"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.enablePromptCaching"),
              t("keyDetail.keyEditView.fields.enablePromptCachingHint"),
            )}
          >
            {({ value, onChange, ref: _ref, ...field }) => (
              <Switch {...field} checked={Boolean(value)} onCheckedChange={onChange} />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="max_parallel_requests"
            label={t("keyDetail.keyEditView.fields.maxParallelRequests")}
          >
            {({ ref: _ref, ...field }) => <NumericalInput {...field} value={field.value ?? ""} min={0} />}
          </FormField>

          <Field>
            <FieldLabel>
              {labelWithHint(
                t("keyDetail.keyEditView.fields.perModelRateLimits"),
                t("keyDetail.keyEditView.fields.perModelRateLimitsHint"),
              )}
            </FieldLabel>
            <ModelRateLimitEditor
              value={modelRateLimits}
              onChange={setModelRateLimits}
              availableModels={perModelLimitOptions(availableModels)}
            />
          </Field>

          <FormField
            control={form.control}
            name="default_estimated_output_tokens"
            label={labelWithHint(t("keyDetail.keyEditView.fields.estimatedOutputTokens"), estimateTooltip.estimate)}
          >
            {({ ref: _ref, ...field }) => (
              <NumericalInput {...field} value={field.value ?? ""} min={1} step={1} disabled={!canEditEstimates} />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="default_estimated_output_tokens_per_model"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.estimatedOutputTokensPerModel"),
              estimateTooltip.perModel,
            )}
          >
            {(field) => (
              <Textarea
                {...field}
                value={(field.value as string | undefined) ?? ""}
                rows={4}
                placeholder={codeSamples.models.perModelMaxTokensJson}
                disabled={!canEditEstimates}
              />
            )}
          </FormField>

          <Field>
            <FieldLabel>
              {labelWithHint(
                t("keyDetail.keyEditView.fields.perTagRateLimits"),
                t("keyDetail.keyEditView.fields.perTagRateLimitsHint"),
              )}
            </FieldLabel>
            <TagRateLimitEditor value={tagRateLimits} onChange={setTagRateLimits} />
          </Field>

          <FormField control={form.control} name="guardrails" label={t("keyDetail.keyEditView.fields.guardrails")}>
            {({ value, onChange }) =>
              accessToken ? (
                <GuardrailSelector
                  onChange={onChange}
                  value={value as string[] | undefined}
                  accessToken={accessToken}
                  disabled={!canEditGuardrails}
                />
              ) : (
                <div />
              )
            }
          </FormField>

          {userRole != null && isProxyAdminRole(userRole) && (
            <FormField
              control={form.control}
              name="disable_global_guardrails"
              label={labelWithHint(
                t("keyDetail.keyEditView.fields.disableGlobalGuardrails"),
                t("keyDetail.keyEditView.fields.disableGlobalGuardrailsHint"),
              )}
            >
              {({ value, onChange, ref: _ref, ...field }) => (
                <Switch {...field} checked={Boolean(value)} onCheckedChange={onChange} disabled={!canEditGuardrails} />
              )}
            </FormField>
          )}

          {canViewPolicies && (
            <FormField
              control={form.control}
              name="policies"
              label={labelWithHint(
                t("keyDetail.keyEditView.fields.policies"),
                t("keyDetail.keyEditView.fields.policiesHint"),
              )}
            >
              {({ value, onChange }) =>
                accessToken ? (
                  <PolicySelector
                    onChange={onChange}
                    value={value as string[] | undefined}
                    accessToken={accessToken}
                    disabled={!premiumUser}
                  />
                ) : (
                  <div />
                )
              }
            </FormField>
          )}

          <FormField control={form.control} name="tags" label={t("keyDetail.keyEditView.fields.tags")}>
            {({ value, onChange, id }) => (
              <TagsInput
                id={id}
                value={(value as string[] | undefined) ?? []}
                onValueChange={onChange}
                options={Object.values(tagsList).map((tag) => ({ value: tag.name, label: tag.name }))}
                placeholder={t("keyDetail.keyEditView.fields.tagsPlaceholder")}
              />
            )}
          </FormField>

          {canViewPrompts && (
            <FormField
              control={form.control}
              name="prompts"
              label={
                premiumUser
                  ? t("keyDetail.keyEditView.fields.prompts")
                  : labelWithHint(
                      t("keyDetail.keyEditView.fields.prompts"),
                      t("keyDetail.keyEditView.fields.promptsPremiumHint"),
                    )
              }
            >
              {({ value, onChange, id }) => (
                <TagsInput
                  id={id}
                  value={(value as string[] | undefined) ?? []}
                  onValueChange={onChange}
                  options={promptsList.map((name) => ({ value: name, label: name }))}
                  disabled={!premiumUser}
                  placeholder={currentValuePlaceholder(
                    premiumUser,
                    keyData.metadata?.prompts,
                    t("keyDetail.keyEditView.fields.promptsPremiumPlaceholder"),
                    t("keyDetail.keyEditView.fields.promptsPlaceholder"),
                  )}
                />
              )}
            </FormField>
          )}

          <FormField
            control={form.control}
            name="access_group_ids"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.accessGroups"),
              t("keyDetail.keyEditView.fields.accessGroupsHint"),
            )}
          >
            {({ value, onChange }) => (
              <AccessGroupSelector
                value={value as string[] | undefined}
                onChange={onChange}
                placeholder={t("keyDetail.keyEditView.fields.accessGroupsPlaceholder")}
              />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="allowed_passthrough_routes"
            label={
              premiumUser
                ? t("keyDetail.keyEditView.fields.allowedPassThroughRoutes")
                : labelWithHint(
                    t("keyDetail.keyEditView.fields.allowedPassThroughRoutes"),
                    t("keyDetail.keyEditView.fields.allowedPassThroughRoutesPremiumHint"),
                  )
            }
          >
            {({ value, onChange }) => (
              <PassThroughRoutesSelector
                value={value as string[] | undefined}
                onChange={onChange}
                accessToken={accessToken || ""}
                placeholder={currentValuePlaceholder(
                  premiumUser,
                  keyData.metadata?.allowed_passthrough_routes,
                  t("keyDetail.keyEditView.fields.allowedPassThroughRoutesPremiumPlaceholder"),
                  t("keyDetail.keyEditView.fields.allowedPassThroughRoutesPlaceholder"),
                )}
                disabled={!premiumUser}
              />
            )}
          </FormField>

          <FormField control={form.control} name="vector_stores" label={t("keyDetail.keyEditView.fields.vectorStores")}>
            {({ value, onChange }) => (
              <VectorStoreSelector
                onChange={onChange}
                value={value as string[] | undefined}
                accessToken={accessToken || ""}
                placeholder={t("keyDetail.keyEditView.fields.vectorStoresPlaceholder")}
              />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="mcp_servers_and_groups"
            label={t("keyDetail.keyEditView.fields.mcpServers")}
          >
            {({ value, onChange }) => (
              <MCPServerSelector
                onChange={onChange}
                value={value as McpServersAndGroups | undefined}
                accessToken={accessToken || ""}
                {...mcpScope}
                placeholder={t("keyDetail.keyEditView.fields.mcpServersPlaceholder")}
                allowNoMcpServers
              />
            )}
          </FormField>

          <div className="mb-6">
            <MCPToolPermissions
              accessToken={accessToken || ""}
              selectedServers={mcpSelection?.servers || []}
              selectedAccessGroups={mcpSelection?.accessGroups || []}
              selectedToolsets={mcpSelection?.toolsets || []}
              toolPermissions={(mcpToolPermissions as Record<string, string[]> | undefined) || {}}
              onChange={writeMcpToolPermissions(form)}
            />
          </div>

          <KeyAgentAndSkillFields control={form.control} accessToken={accessToken || ""} />

          <FormField
            control={form.control}
            name="organization_id"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.organization"),
              t("keyDetail.keyEditView.fields.organizationHint"),
            )}
            description={hasProject ? t("keyDetail.keyEditView.fields.organizationLocked") : undefined}
          >
            {({ value, onChange, id }) => (
              <OrganizationDropdown
                id={id}
                value={value}
                organizations={organizations}
                loading={isOrganizationsLoading}
                disabled={!canChangeOrganization}
                onChange={(orgId) => handleOrganizationChange(onChange, orgId)}
              />
            )}
          </FormField>

          <FormField
            control={form.control}
            name="team_id"
            label={t("keyDetail.keyEditView.fields.team")}
            description={hasProject ? t("keyDetail.keyEditView.fields.teamLocked") : undefined}
          >
            {({ value, onChange, id }) => (
              <SearchSelect
                options={teamOptionsFor((value as string | null) ?? null)}
                value={(value as string | null) ?? null}
                onValueChange={(teamId) => handleTeamChange(onChange, teamId)}
                disabled={hasProject}
                inputId={id}
                placeholder={t("keyDetail.keyEditView.fields.teamPlaceholder")}
                emptyText={t("keyDetail.keyEditView.fields.teamEmpty")}
              />
            )}
          </FormField>

          {hasProject && (
            <KeyProjectField
              projectId={keyData.project_id}
              canDetach={canDetachProject}
              pending={detachProject}
              disabled={isKeySaving}
              onToggle={() =>
                form.setValue("project_id", detachProject ? keyData.project_id : null, { shouldDirty: true })
              }
            />
          )}

          <Field>
            <FieldLabel>{t("keyDetail.keyEditView.fields.routerSettings")}</FieldLabel>
            <RouterSettingsAccordion
              ref={routerSettingsRef}
              accessToken={accessToken || ""}
              teamId={keyData.team_id}
              value={routerSettingsEditorValue(keyData.router_settings)}
            />
          </Field>

          <FormField
            control={form.control}
            name="logging_settings"
            label={t("keyDetail.keyEditView.fields.loggingSettings")}
          >
            {({ value, onChange }) => (
              <EditLoggingSettings
                value={(value as unknown[] | undefined) ?? []}
                onChange={onChange}
                disabledCallbacks={disabledCallbacks}
                onDisabledCallbacksChange={handleDisabledCallbacksChange}
              />
            )}
          </FormField>

          {!editingMemberKeyAsTeamAdmin && (
            <FormField control={form.control} name="metadata">
              {({ value, onChange }) => <SemanticCacheJsonControls value={value} onChange={onChange} />}
            </FormField>
          )}
          <KeyMetadataField form={form} budgetAlertRowsShown={!editingMemberKeyAsTeamAdmin} />

          <div className="mb-4">
            <FormField control={form.control} name="duration">
              {({ value, onChange, id }) => (
                <KeyLifecycleSettings
                  id={id}
                  value={(value as string | null) ?? ""}
                  onChange={onChange}
                  autoRotationEnabled={autoRotationEnabled}
                  onAutoRotationChange={setAutoRotationEnabled}
                  rotationInterval={rotationInterval}
                  onRotationIntervalChange={setRotationInterval}
                  neverExpire={neverExpire}
                  onNeverExpireChange={setNeverExpire}
                />
              )}
            </FormField>
          </div>
        </FieldGroup>

        <div className="sticky z-chrome bg-background p-4 border-t border-border -bottom-6 -inset-x-6">
          <div className="flex justify-end items-center gap-2">
            <Button type="button" variant="secondary" onClick={onCancel} disabled={isKeySaving}>
              {t("keyDetail.keyEditView.actions.cancel")}
            </Button>
            <Button type="submit" disabled={isKeySaving} aria-busy={isKeySaving}>
              {isKeySaving && <UiLoadingSpinner className="size-4" />}
              {t("keyDetail.keyEditView.actions.save")}
            </Button>
          </div>
        </div>
      </form>
    </TooltipProvider>
  );
}
