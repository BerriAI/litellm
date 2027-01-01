import React from "react";
import { useTranslation } from "react-i18next";

import BudgetDurationDropdown from "@/components/common_components/budget_duration_dropdown";
import { BudgetWindowsEditor } from "@/components/key_team_helpers/BudgetWindowsEditor";
import { getModelDisplayName } from "@/components/key_team_helpers/fetch_available_models_team_key";
import { ModelMaxBudgetField } from "@/components/key_team_helpers/ModelMaxBudgetEditor";
import { McpAccessField } from "@/components/mcp_server_management/McpAccessField";
import type { UserInfoV2Response } from "@/components/networking";
import { FormField } from "@/components/shared/form/FormField";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { SemanticCacheJsonControls } from "@/components/shared/SemanticCacheControls";
import SkillSelector from "@/components/skills/SkillSelector";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Field, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useEditForm } from "@/lib/forms/useEditForm";
import { all_admin_roles, availableRoleDisplayLabel, isProxyAdminRole } from "@/utils/roles";
import { CircleHelp } from "lucide-react";

import { userForm, type UserPatch } from "./userForm";

interface UserEditFormProps {
  user: UserInfoV2Response;
  save: (changes: UserPatch) => Promise<UserInfoV2Response>;
  onSaved: () => void;
  onCancel: () => void;
  accessToken: string | null;
  userRole: string | null;
  userModels: string[];
  possibleUIRoles: Record<string, Record<string, string>> | null;
  premiumUser?: boolean;
}

const labelWithHint = (label: string, hint: string): React.ReactNode => (
  <>
    {label}
    <Tooltip>
      <TooltipTrigger render={<CircleHelp className="size-3.5 shrink-0 cursor-help text-muted-foreground" />} />
      <TooltipContent>{hint}</TooltipContent>
    </Tooltip>
  </>
);

const NumberInput = (props: React.ComponentProps<typeof Input>) => (
  <Input {...props} type="number" onWheel={(event) => event.currentTarget.blur()} />
);

export function UserEditForm({
  user,
  save,
  onSaved,
  onCancel,
  accessToken,
  userRole,
  userModels,
  possibleUIRoles,
  premiumUser = false,
}: UserEditFormProps) {
  const { t } = useTranslation();
  const { form, submit } = useEditForm(userForm, user, { save, onSaved });
  const { control } = form;
  const { isDirty, isSubmitting, errors } = form.formState;

  const modelOptions = [
    { label: t("users.editView.modelOptions.allProxyModels"), value: "all-proxy-models" },
    { label: t("users.editView.modelOptions.noDefaultModels"), value: "no-default-models" },
    ...userModels.map((model) => ({ label: getModelDisplayName(model), value: model })),
  ];
  const roleOptions = Object.entries(possibleUIRoles ?? {}).map(([role, { ui_label, description }]) => ({
    value: role,
    label: availableRoleDisplayLabel(role, ui_label),
    description,
  }));
  const rateLimits = [
    ["tpm_limit", labelWithHint(t("users.editView.fields.tpmLimit"), t("users.editView.fields.rateLimitHint"))],
    ["rpm_limit", labelWithHint(t("users.editView.fields.rpmLimit"), t("users.editView.fields.rateLimitHint"))],
    ["max_parallel_requests", t("users.editView.fields.maxParallelRequests")],
  ] as const;

  return (
    <TooltipProvider>
      <form onSubmit={submit}>
        <FieldGroup>
          <Field>
            <FieldLabel htmlFor="user-edit-id">{t("users.editView.fields.userId")}</FieldLabel>
            <Input id="user-edit-id" value={user.user_id} disabled />
          </Field>
          <FormField control={control} name="user_email" label={t("users.editView.fields.email")}>
            {(field) => <Input {...field} />}
          </FormField>
          <FormField control={control} name="user_alias" label={t("users.editView.fields.userAlias")}>
            {(field) => <Input {...field} />}
          </FormField>

          <FormField
            control={control}
            name="account.role"
            label={labelWithHint(
              t("users.editView.fields.globalProxyRole"),
              t("users.editView.fields.globalProxyRoleHint"),
            )}
          >
            {({ id, value, onChange }) => (
              <Select
                items={roleOptions}
                value={value || null}
                onValueChange={(selected: string | null) => onChange(selected ?? "")}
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

          <FormField
            control={control}
            name="models"
            label={labelWithHint(
              t("users.editView.fields.personalModels"),
              t("users.editView.fields.personalModelsHint"),
            )}
          >
            {({ value, onChange }) => (
              <MultiSelect
                options={modelOptions}
                value={value}
                onValueChange={onChange}
                placeholder={t("users.editView.fields.modelsPlaceholder")}
                disabled={!all_admin_roles.includes(userRole || "")}
              />
            )}
          </FormField>

          <FormField
            control={control}
            name="account.max_budget"
            label={
              <>
                {t("users.editView.fields.maxBudget")}
                <label className="ml-3 inline-flex items-center gap-2 font-normal">
                  <Checkbox
                    checked={form.watch("account.max_budget") === null}
                    onCheckedChange={(unlimited) =>
                      form.setValue("account.max_budget", unlimited ? null : "", { shouldDirty: true })
                    }
                  />
                  {t("users.editView.fields.unlimitedBudget")}
                </label>
              </>
            }
          >
            {({ value, ...field }) => (
              <NumberInput
                {...field}
                step={0.01}
                value={value ?? ""}
                placeholder={t("users.editView.fields.maxBudgetPlaceholder")}
                disabled={value === null}
              />
            )}
          </FormField>

          <FormField control={control} name="account.budget_duration" label={t("users.editView.fields.resetBudget")}>
            {({ id, value, onChange }) => (
              <BudgetDurationDropdown id={id} value={value} onChange={(duration) => onChange(duration ?? "")} />
            )}
          </FormField>

          <FormField
            control={control}
            name="rollover_max_budget"
            label={labelWithHint(t("users.editView.fields.rolloverCap"), t("users.editView.fields.rolloverCapHint"))}
          >
            {(field) => <NumberInput {...field} min={0.01} step="any" />}
          </FormField>

          {rateLimits.map(([name, label]) => (
            <FormField key={name} control={control} name={name} label={label}>
              {(field) => (
                <NumberInput
                  {...field}
                  min={0}
                  step={1}
                  placeholder={t("users.editView.fields.rateLimitPlaceholder")}
                />
              )}
            </FormField>
          ))}

          <FormField
            control={control}
            name="budget_limits"
            label={labelWithHint(
              t("keyDetail.keyEditView.fields.budgetWindows"),
              t("keyDetail.keyEditView.fields.budgetWindowsHint"),
            )}
          >
            {({ value, onChange }) => <BudgetWindowsEditor value={value} onChange={onChange} />}
          </FormField>

          <FormField control={control} name="model_max_budget">
            {({ value, onChange }) => (
              <ModelMaxBudgetField
                premiumUser={premiumUser}
                value={value}
                onChange={onChange}
                availableModels={userModels}
                usage={user.model_max_budget_usage}
                hint={t("users.editView.fields.modelMaxBudgetHint")}
              />
            )}
          </FormField>

          <FormField control={control} name="metadata" label={t("users.editView.fields.metadata")}>
            {(field) => (
              <>
                <Textarea {...field} rows={4} placeholder={t("users.editView.fields.metadataPlaceholder")} />
                <SemanticCacheJsonControls
                  value={field.value}
                  onChange={(metadata) =>
                    field.onChange(metadata === "{}" ? JSON.stringify({ cache_params: null }, null, 2) : metadata)
                  }
                />
              </>
            )}
          </FormField>

          {isProxyAdminRole(userRole || "") && (
            <>
              <FormField control={control} name="skills" label={t("objectPermissionsView.skills.title")}>
                {({ value, onChange }) => (
                  <SkillSelector value={value} onChange={onChange} accessToken={accessToken || ""} />
                )}
              </FormField>
              <FormField
                control={control}
                name="mcp"
                label={labelWithHint(t("users.editView.fields.mcpServers"), t("users.editView.fields.mcpServersHint"))}
              >
                {({ value, onChange }) => (
                  <McpAccessField
                    value={value}
                    onChange={onChange}
                    accessToken={accessToken || ""}
                    userId={user.user_id}
                    placeholder={t("users.editView.fields.mcpServersPlaceholder")}
                  />
                )}
              </FormField>
            </>
          )}
          <FieldError>{errors.root?.server?.message}</FieldError>
        </FieldGroup>

        <div className="mt-6 flex justify-end gap-2">
          <Button variant="secondary" type="button" onClick={onCancel}>
            {t("users.editView.actions.cancel")}
          </Button>
          <Button type="submit" disabled={!isDirty || isSubmitting}>
            {t("users.editView.actions.save")}
          </Button>
        </div>
      </form>
    </TooltipProvider>
  );
}
