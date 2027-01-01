import React, { useEffect, useMemo } from "react";
import dayjs from "dayjs";
import utc from "dayjs/plugin/utc";
import type { TFunction } from "i18next";
import type { RefCallBack } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { z } from "zod";
import NumericalInput from "../shared/numerical_input";
import BudgetDurationDropdown from "../common_components/budget_duration_dropdown";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { UtcDateTimeInput } from "@/components/shared/form/UtcDateTimeInput";
import { ModelMaxBudgetEditor } from "../key_team_helpers/ModelMaxBudgetEditor";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import {
  buildMemberFormData,
  buildMemberFormValues,
  emptyMemberFormValues,
  isModelMaxBudget,
  TEMP_BUDGET_PAIR_MESSAGE_KEY,
  tempBudgetPairError,
  type MemberAdditionalField,
  type MemberFieldsConfig,
  type MemberFormValues,
} from "./memberFormValues";
import { codeSamples } from "@/i18n/untranslated/codeSamples";

dayjs.extend(utc);

interface BaseMember {
  user_email?: string;
  user_id?: string;
  role: string;
}

interface ModalConfig extends MemberFieldsConfig {
  title: string;
}

interface MemberModalProps<T extends BaseMember> {
  visible: boolean;
  onCancel: () => void;
  onSubmit: (data: T) => void | Promise<void>;
  initialData?: T | null;
  mode: "add" | "edit";
  config: ModalConfig;
}

const isEmailish = (value: string): boolean =>
  value === "" || z.email({ pattern: z.regexes.html5Email }).safeParse(value).success;

const modelMaxBudgetSchema = z.record(z.string(), z.looseObject({ budget_limit: z.number(), time_period: z.string() }));

const memberFieldSchema = z
  .union([z.string(), z.number(), z.null(), z.array(z.string()), modelMaxBudgetSchema])
  .optional();

const validateNumericalField = (
  value: MemberFormValues[string],
  field: MemberAdditionalField,
  t: TFunction,
): string | null => {
  if (value === undefined || value === null || value === "") return null;
  if (typeof value !== "string" && typeof value !== "number") return null;
  const num = Number(value);
  const min = field.min ?? 0;
  if (!Number.isFinite(num) || num < min) {
    return t("teams.editMembership.errors.minValue", { min });
  }
  const step = field.step ?? 1;
  if (step === 1 && !Number.isInteger(num)) {
    return t("teams.editMembership.errors.wholeNumber");
  }
  if (step > 0 && step < 1) {
    const snapped = Math.round(num / step) * step;
    if (Math.abs(snapped - num) > 1e-9) {
      const decimals = Math.max(0, Math.round(-Math.log10(step)));
      return t("teams.editMembership.errors.decimalStep", { decimals });
    }
  }
  return null;
};

const buildMemberSchema = (
  mode: "add" | "edit",
  config: ModalConfig,
  t: TFunction,
): z.ZodType<MemberFormValues, MemberFormValues> => {
  const roleRequired = t("teams.editMembership.errors.roleRequired");
  const shape = {
    user_email:
      mode === "edit"
        ? z.string().nullish()
        : z.string().refine(isEmailish, t("teams.editMembership.errors.invalidEmail")).nullish(),
    user_id: z.string().nullish(),
    role: z.string({ error: roleRequired }).min(1, roleRequired),
    ...Object.fromEntries((config.additionalFields ?? []).map((field) => [field.name, memberFieldSchema])),
  };

  return z.object(shape).superRefine((values: MemberFormValues, ctx) => {
    const path = tempBudgetPairError(values);
    if (path !== null) ctx.addIssue({ code: "custom", path: [path], message: t(TEMP_BUDGET_PAIR_MESSAGE_KEY) });

    for (const field of config.additionalFields ?? []) {
      if (field.type === "numerical") {
        const errorMessage = validateNumericalField(values[field.name], field, t);
        if (errorMessage !== null) {
          ctx.addIssue({ code: "custom", path: [field.name], message: errorMessage });
        }
        continue;
      }
      if (field.type === "model-max-budget") {
        const budgetMap = values[field.name];
        if (isModelMaxBudget(budgetMap)) {
          const hasNegative = Object.values(budgetMap).some(
            (entry) => typeof entry?.budget_limit === "number" && entry.budget_limit < 0,
          );
          if (hasNegative) {
            ctx.addIssue({
              code: "custom",
              path: [field.name],
              message: t("teams.editMembership.errors.minValue", { min: 0 }),
            });
          }
        }
      }
    }
  });
};

const buildServerFieldMap = (config: ModalConfig): Record<string, string> => ({
  user_email: "user_email",
  "member.user_email": "user_email",
  user_id: "user_id",
  "member.user_id": "user_id",
  role: "role",
  "member.role": "role",
  ...Object.fromEntries((config.additionalFields ?? []).map((field) => [field.name, field.name])),
});

const MemberModal = <T extends BaseMember>({
  visible,
  onCancel,
  onSubmit,
  initialData,
  mode,
  config,
}: MemberModalProps<T>) => {
  const { t } = useTranslation();
  const schema = useMemo(() => buildMemberSchema(mode, config, t), [mode, config, t]);
  const serverFieldMap = useMemo(() => buildServerFieldMap(config), [config]);
  const form = useZodForm(schema, {
    defaultValues: emptyMemberFormValues(config),
    mode: "onTouched",
  });
  const { reset } = form;

  useEffect(() => {
    if (visible) {
      reset(buildMemberFormValues(mode, initialData as MemberFormValues | null | undefined, config));
    }
  }, [visible, initialData, mode, reset, config]);

  const { isSubmitting, onSubmit: handleFormSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      const payload: BaseMember & MemberFormValues = {
        role: typeof values.role === "string" ? values.role : "",
        ...buildMemberFormData(values),
      };
      await Promise.resolve(onSubmit(payload as BaseMember as T));
      form.reset(emptyMemberFormValues(config));
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: serverFieldMap,
        fallbackMessage: t("teams.editMembership.errors.submitFailed"),
      });
    }
  });

  const getRoleLabel = (value: string) => config.roleOptions.find((option) => option.value === value)?.label || value;

  const orderedRoleOptions =
    mode === "edit" && initialData
      ? [
          ...config.roleOptions.filter((option) => option.value === initialData.role),
          ...config.roleOptions.filter((option) => option.value !== initialData.role),
        ]
      : config.roleOptions;

  const dialogTitle =
    config.title || (mode === "add" ? t("teams.editMembership.addTitle") : t("teams.editMembership.editTitle"));
  const submitLabel =
    mode === "add" ? t("teams.editMembership.submit.add") : t("teams.editMembership.submit.save");
  const submittingLabel =
    mode === "add" ? t("teams.editMembership.submit.adding") : t("teams.editMembership.submit.saving");

  type FieldControlProps = {
    ref: RefCallBack;
    id: string;
    value: MemberFormValues[string];
    onChange: (next: MemberFormValues[string]) => void;
    onBlur: () => void;
    "aria-invalid"?: true;
    "aria-describedby"?: string;
    "aria-required"?: true;
  };

  const renderPickerField = (field: MemberAdditionalField, control: FieldControlProps) => {
    const { ref, id, value, onChange, onBlur, ...rest } = control;
    if (field.type === "budget-duration") {
      return (
        <BudgetDurationDropdown
          id={id}
          ref={ref}
          value={typeof value === "string" ? value : null}
          onChange={(next) => onChange(mode === "add" ? next ?? undefined : next)}
          onBlur={onBlur}
          disabled={isSubmitting}
          aria-invalid={rest["aria-invalid"]}
          aria-describedby={rest["aria-describedby"]}
          aria-required={rest["aria-required"]}
        />
      );
    }
    if (field.type === "model-max-budget") {
      return (
        <ModelMaxBudgetEditor
          key={`${visible}-${initialData?.user_id ?? initialData?.user_email ?? ""}`}
          value={isModelMaxBudget(value) ? value : {}}
          onChange={onChange}
          availableModels={field.availableModels ?? []}
          premiumUser={field.premiumUser ?? false}
        />
      );
    }
    if (field.type === "utc-datetime") {
      return (
        <UtcDateTimeInput
          {...rest}
          id={id}
          ref={ref}
          value={typeof value === "string" && value !== "" ? dayjs.utc(value) : null}
          onChange={(next) => onChange(next === null ? null : next.toISOString())}
          onBlur={onBlur}
          disabled={isSubmitting}
        />
      );
    }
    return null;
  };

  const renderSelectOrPicker = (field: MemberAdditionalField, control: FieldControlProps) => {
    const { ref, id, value, onChange, onBlur, ...rest } = control;
    if (field.type === "select") {
      return (
        <Select
          items={Object.fromEntries((field.options ?? []).map((option) => [option.value, option.label]))}
          value={typeof value === "string" && value !== "" ? value : null}
          onValueChange={(selected: string | null) => onChange(selected ?? undefined)}
          disabled={isSubmitting}
        >
          <SelectTrigger ref={ref} id={id} onBlur={onBlur} {...rest} className="w-full">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {field.options?.map((option) => (
              <SelectItem key={option.value} value={option.value}>
                {option.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      );
    }
    if (field.type === "multi-select") {
      return (
        <MultiSelect
          id={id}
          aria-describedby={rest["aria-describedby"]}
          options={field.options ?? []}
          value={Array.isArray(value) ? value : []}
          onValueChange={onChange}
          placeholder={field.placeholder || t("teams.editMembership.multiSelectPlaceholder")}
        />
      );
    }
    return renderPickerField(field, control);
  };

  const renderField = (field: MemberAdditionalField, name: string) => (
    <FormField key={name} control={form.control} name={name} label={field.label} description={field.description}>
      {(control) => {
        const { ref, id, value, onChange, onBlur, ...rest } = control;
        if (field.type === "input") {
          return (
            <Input
              {...rest}
              id={id}
              ref={ref}
              placeholder={field.placeholder}
              value={typeof value === "string" ? value : ""}
              onChange={(event) => onChange(event.target.value)}
              onBlur={onBlur}
              disabled={isSubmitting}
            />
          );
        }
        if (field.type === "numerical") {
          return (
            <NumericalInput
              {...rest}
              id={id}
              ref={ref}
              step={field.step || 1}
              min={field.min || 0}
              style={{ width: "100%" }}
              placeholder={field.placeholder || t("teams.editMembership.numericalPlaceholder")}
              value={value ?? ""}
              onChange={(event: React.ChangeEvent<HTMLInputElement>) => onChange(event.target.value)}
              onBlur={onBlur}
              disabled={isSubmitting}
            />
          );
        }
        return renderSelectOrPicker(field, control);
      }}
    </FormField>
  );

  return (
    <FormDialog
      open={visible}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={() => form.reset(emptyMemberFormValues(config))}
      isSubmitting={isSubmitting}
      title={dialogTitle}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[1000px]"
    >
      <form onSubmit={handleFormSubmit} noValidate>
        <FieldGroup>
          {config.showEmail && (
            <FormField control={form.control} name="user_email" label={t("teams.editMembership.fields.email")}>
              {({ ref, value, onChange, onBlur, ...rest }) => (
                <Input
                  {...rest}
                  ref={ref}
                  readOnly={mode === "edit"}
                  placeholder={codeSamples.teams.memberEmail}
                  value={typeof value === "string" ? value : ""}
                  onChange={(event) => onChange(event.target.value)}
                  onBlur={onBlur}
                  disabled={isSubmitting}
                />
              )}
            </FormField>
          )}

          {config.showEmail && config.showUserId && (
            <div className="text-center text-sm text-muted-foreground">{t("teams.editMembership.fields.or")}</div>
          )}

          {config.showUserId && (
            <FormField control={form.control} name="user_id" label={t("teams.editMembership.fields.userId")}>
              {({ ref, value, onChange, onBlur, ...rest }) => (
                <Input
                  {...rest}
                  ref={ref}
                  readOnly={mode === "edit"}
                  placeholder="user_123"
                  value={typeof value === "string" ? value : ""}
                  onChange={(event) => onChange(event.target.value)}
                  onBlur={onBlur}
                  disabled={isSubmitting}
                />
              )}
            </FormField>
          )}

          <FormField
            control={form.control}
            name="role"
            required
            label={
              <span className="flex items-center gap-2">
                <span>{t("teams.editMembership.fields.role")}</span>
                {mode === "edit" && initialData && (
                  <span className="text-sm text-muted-foreground">
                    {t("teams.editMembership.fields.currentRole", { role: getRoleLabel(initialData.role) })}
                  </span>
                )}
              </span>
            }
          >
            {({ ref, id, value, onChange, onBlur, ...rest }) => (
              <Select
                items={Object.fromEntries(orderedRoleOptions.map((option) => [option.value, option.label]))}
                value={typeof value === "string" && value !== "" ? value : null}
                onValueChange={(selected: string | null) => onChange(selected ?? undefined)}
                disabled={isSubmitting}
              >
                <SelectTrigger ref={ref} id={id} onBlur={onBlur} {...rest} className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {orderedRoleOptions.map((option) => (
                    <SelectItem key={option.value} value={option.value}>
                      {option.label}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
          </FormField>

          {config.additionalFields?.map((field) => renderField(field, field.name))}
        </FieldGroup>

        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("teams.editMembership.cancel")}
          onCancel={onCancel}
          submitLabel={submitLabel}
          submittingLabel={submittingLabel}
          className="mt-6"
        />
      </form>
    </FormDialog>
  );
};

export default MemberModal;
