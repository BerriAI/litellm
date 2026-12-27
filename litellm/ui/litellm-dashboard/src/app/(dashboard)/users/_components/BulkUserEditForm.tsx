import type { TFunction } from "i18next";
import React, { useMemo, useState } from "react";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import { availableRoleDisplayLabel, all_admin_roles } from "@/utils/roles";
import BudgetDurationDropdown from "@/components/common_components/budget_duration_dropdown";
import { getModelDisplayName } from "@/components/key_team_helpers/fetch_available_models_team_key";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { FieldGroup } from "@/components/ui/field";
import { FormField } from "@/components/shared/form/FormField";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { useZodForm } from "@/lib/forms/useZodForm";
import { CircleHelp } from "lucide-react";

const isBlank = (value: string | number | null | undefined): boolean =>
  value === null || value === undefined || String(value).trim() === "";

interface BulkUserEditFormProps {
  userData: any;
  onCancel: () => void;
  onSubmit: (values: any) => void;
  userRole: string | null;
  userModels: string[];
  possibleUIRoles: Record<string, Record<string, string>> | null;
}

const bulkUserEditShape = {
  user_alias: z.string().nullish(),
  user_role: z.string().nullish(),
  models: z.array(z.string()),
  budget_duration: z.string().nullish(),
  metadata: z.string().nullish(),
};

const bulkUserEditSchema = (unlimitedBudget: boolean, t: TFunction) =>
  z.object({
    ...bulkUserEditShape,
    max_budget: z
      .union([z.string(), z.number()])
      .nullish()
      .refine((value) => unlimitedBudget || !isBlank(value), t("users.editView.errors.budgetRequired")),
  });

type BulkUserEditInput = z.input<ReturnType<typeof bulkUserEditSchema>>;
type BulkUserEditValues = z.output<ReturnType<typeof bulkUserEditSchema>>;

const toFormValues = (userData: any): BulkUserEditInput => {
  const maxBudget = userData.user_info?.max_budget;
  const isUnlimited = maxBudget === null || maxBudget === undefined;
  return {
    user_alias: userData.user_info?.user_alias,
    user_role: userData.user_info?.user_role,
    models: userData.user_info?.models || [],
    max_budget: isUnlimited ? "" : maxBudget,
    budget_duration: userData.user_info?.budget_duration,
    metadata: userData.user_info?.metadata ? JSON.stringify(userData.user_info.metadata, null, 2) : undefined,
  };
};

type ParsedMetadata = { ok: true; value: unknown } | { ok: false };

const parseMetadata = (metadata: string | null | undefined): ParsedMetadata => {
  if (!metadata) {
    return { ok: true, value: metadata };
  }
  try {
    return { ok: true, value: JSON.parse(metadata) };
  } catch (error) {
    console.error("Error parsing metadata JSON:", error);
    return { ok: false };
  }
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

export function BulkUserEditForm({
  userData,
  onCancel,
  onSubmit,
  userRole,
  userModels,
  possibleUIRoles,
}: BulkUserEditFormProps) {
  const { t } = useTranslation();
  const [unlimitedBudget, setUnlimitedBudget] = useState(false);
  const schema = useMemo(() => bulkUserEditSchema(unlimitedBudget, t), [unlimitedBudget, t]);
  const form = useZodForm(schema, {
    defaultValues: toFormValues(userData),
  });

  React.useEffect(() => {
    const maxBudget = userData.user_info?.max_budget;
    setUnlimitedBudget(maxBudget === null || maxBudget === undefined);
    form.reset(toFormValues(userData));
  }, [userData, form]);

  const handleUnlimitedBudgetChange = (checked: boolean) => {
    setUnlimitedBudget(checked);
    if (checked) {
      form.setValue("max_budget", "", { shouldDirty: true });
    }
  };

  const handleSubmit = (values: BulkUserEditValues) => {
    const metadata = parseMetadata(values.metadata);
    if (!metadata.ok) {
      return;
    }

    onSubmit({
      ...values,
      ...("metadata" in values ? { metadata: metadata.value } : {}),
      max_budget:
        unlimitedBudget || values.max_budget === "" || values.max_budget === undefined ? null : values.max_budget,
    });
  };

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

  return (
    <TooltipProvider>
      <form onSubmit={form.handleSubmit(handleSubmit)}>
        <FieldGroup>
          <FormField control={form.control} name="user_alias" label={t("users.editView.fields.userAlias")}>
            {({ ref, value, ...control }) => <Input {...control} ref={ref} value={value ?? ""} />}
          </FormField>

          <FormField
            control={form.control}
            name="user_role"
            label={labelWithHint(
              t("users.editView.fields.globalProxyRole"),
              t("users.editView.fields.globalProxyRoleHint"),
            )}
          >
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

          <FormField
            control={form.control}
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
            control={form.control}
            name="max_budget"
            label={
              <>
                {t("users.editView.fields.maxBudget")}
                <label className="ml-3 inline-flex items-center gap-2 font-normal">
                  <Checkbox checked={unlimitedBudget} onCheckedChange={handleUnlimitedBudgetChange} />
                  {t("users.editView.fields.unlimitedBudget")}
                </label>
              </>
            }
          >
            {({ ref, value, onChange, ...control }) => (
              <Input
                {...control}
                ref={ref}
                type="number"
                step={0.01}
                value={value ?? ""}
                onChange={(event) => onChange(event.target.value)}
                onWheel={(event) => event.currentTarget.blur()}
                placeholder={t("users.editView.fields.maxBudgetPlaceholder")}
                disabled={unlimitedBudget}
              />
            )}
          </FormField>

          <FormField control={form.control} name="budget_duration" label={t("users.editView.fields.resetBudget")}>
            {({ id, value, onChange }) => (
              <BudgetDurationDropdown
                id={id}
                value={value}
                onChange={onChange}
                placeholder={t("users.editView.fields.noChange")}
              />
            )}
          </FormField>

          <FormField control={form.control} name="metadata" label={t("users.editView.fields.metadata")}>
            {({ ref, value, ...control }) => (
              <Textarea
                {...control}
                ref={ref}
                value={value ?? ""}
                rows={4}
                placeholder={t("users.editView.fields.metadataPlaceholder")}
              />
            )}
          </FormField>
        </FieldGroup>

        <div className="mt-6 flex justify-end gap-2">
          <Button variant="secondary" type="button" onClick={onCancel}>
            {t("users.editView.actions.cancel")}
          </Button>
          <Button type="submit">{t("users.editView.actions.save")}</Button>
        </div>
      </form>
    </TooltipProvider>
  );
}
