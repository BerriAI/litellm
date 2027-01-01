"use client";

import { useMemo } from "react";
import { useTranslation } from "react-i18next";

import BudgetDurationDropdown from "@/components/common_components/budget_duration_dropdown";
import TeamDropdown from "@/components/common_components/team_dropdown";
import UserDropdown from "@/components/common_components/UserDropdown";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { FieldSet } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { mapBulkKeyEdit } from "./bulk-edit-form/mapper";
import { buildBulkKeyEditSchema, bulkKeyBudgetSchema } from "./bulk-edit-form/schema";

export type BulkKeyEditAction = "team" | "user" | "budget";
export type BulkKeyEditValues =
  | { team_id: string }
  | { user_id: string }
  | { max_budget: number; budget_duration: string };

const BULK_EDIT_DEFAULT_VALUES = {
  teamId: null as string | null,
  userId: null as string | null,
  budgetInput: "",
  duration: "30d" as string | null,
};

const BULK_EDIT_SERVER_FIELD_MAP: Record<string, keyof typeof BULK_EDIT_DEFAULT_VALUES> = {
  team_id: "teamId",
  user_id: "userId",
  max_budget: "budgetInput",
  budget_duration: "duration",
};

interface VirtualKeysBulkEditDialogProps {
  action: BulkKeyEditAction;
  targets: readonly { token: string; key_alias?: string | null }[];
  pending: boolean;
  disabled: boolean;
  errorMessage?: string | null;
  failures?: readonly { key: string; failed_reason: string }[];
  onCancel: () => void;
  onConfirm: (values: BulkKeyEditValues) => void | Promise<void>;
}

export function VirtualKeysBulkEditDialog({
  action,
  targets,
  pending,
  disabled,
  errorMessage,
  failures = [],
  onCancel,
  onConfirm,
}: VirtualKeysBulkEditDialogProps) {
  const { t } = useTranslation();
  const schema = useMemo(() => buildBulkKeyEditSchema(action, t), [action, t]);
  const form = useZodForm(schema, {
    defaultValues: BULK_EDIT_DEFAULT_VALUES,
    mode: "onTouched",
  });

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    if (disabled || pending || targets.length === 0) return;
    form.clearErrors("root.serverError");
    const parsedBudget = bulkKeyBudgetSchema.safeParse(values.budgetInput);
    const budget = parsedBudget.success ? parsedBudget.data : null;
    const mapped = mapBulkKeyEdit(
      action,
      { teamId: values.teamId, userId: values.userId, duration: values.duration },
      budget,
    );
    if (!mapped) return;
    try {
      await Promise.resolve(onConfirm(mapped));
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: BULK_EDIT_SERVER_FIELD_MAP,
        fallbackMessage: parseErrorMessage(error),
      });
    }
  });

  const submitting = isSubmitting || pending;
  const locked = submitting || disabled;

  const cancel = () => {
    if (!submitting) onCancel();
  };

  return (
    <FormDialog
      open
      onOpenChange={(open) => {
        if (!open) cancel();
      }}
      onReset={() => form.reset(BULK_EDIT_DEFAULT_VALUES)}
      isSubmitting={submitting}
      title={t(`apiKeys.virtualKeysTable.bulkEdit.${action}`)}
      description={t(`apiKeys.virtualKeysTable.bulkEdit.descriptions.${action}`)}
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto"
    >
      <div className="space-y-2 rounded-lg border border-border bg-muted/30 p-3">
        <p className="font-medium">{t("apiKeys.virtualKeysTable.bulkEdit.selected", { count: targets.length })}</p>
        <ul className="max-h-28 space-y-1 overflow-y-auto text-sm text-muted-foreground">
          {targets.map((target) => (
            <li key={target.token} className="break-all">
              {target.key_alias || target.token}
            </li>
          ))}
        </ul>
      </div>
      <form onSubmit={onSubmit} noValidate className="space-y-6" aria-busy={submitting}>
        <FieldSet disabled={locked} inert={locked}>
          {action === "team" && (
            <FormField
              control={form.control}
              name="teamId"
              label={t("apiKeys.virtualKeysTable.bulkEdit.fields.team")}
              required
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <TeamDropdown
                  id={id}
                  ref={ref}
                  value={value}
                  onChange={(next) => !locked && onChange(next)}
                  onBlur={onBlur}
                  disabled={locked}
                  aria-required={rest["aria-required"]}
                  aria-invalid={rest["aria-invalid"]}
                  aria-describedby={rest["aria-describedby"]}
                />
              )}
            </FormField>
          )}
          {action === "user" && (
            <FormField
              control={form.control}
              name="userId"
              label={t("apiKeys.virtualKeysTable.bulkEdit.fields.user")}
              required
            >
              {({ ref, value, onChange, onBlur, id, ...rest }) => (
                <UserDropdown
                  id={id}
                  ref={ref}
                  value={value}
                  onChange={(next) => !locked && onChange(next)}
                  onBlur={onBlur}
                  disabled={locked}
                  aria-required={rest["aria-required"]}
                  aria-invalid={rest["aria-invalid"]}
                  aria-describedby={rest["aria-describedby"]}
                />
              )}
            </FormField>
          )}
          {action === "budget" && (
            <>
              <FormField
                control={form.control}
                name="budgetInput"
                label={t("apiKeys.virtualKeysTable.bulkEdit.fields.budget")}
                required
              >
                {({ ref, value, onChange, onBlur, id, ...rest }) => (
                  <Input
                    ref={ref}
                    id={id}
                    {...rest}
                    type="number"
                    min={0}
                    step="any"
                    value={value}
                    onChange={(event) => !locked && onChange(event.target.value)}
                    onBlur={onBlur}
                    disabled={locked}
                  />
                )}
              </FormField>
              <FormField
                control={form.control}
                name="duration"
                label={t("apiKeys.virtualKeysTable.bulkEdit.fields.resetPeriod")}
                required
              >
                {({ ref, value, onChange, onBlur, id, ...rest }) => (
                  <BudgetDurationDropdown
                    key={locked ? "locked" : "editable"}
                    id={id}
                    ref={ref}
                    value={value}
                    onChange={(next) => !locked && onChange(next)}
                    onBlur={onBlur}
                    disabled={locked}
                    placeholder={t("apiKeys.virtualKeysTable.bulkEdit.resetPeriodPlaceholder")}
                    aria-required={rest["aria-required"]}
                    aria-invalid={rest["aria-invalid"]}
                    aria-describedby={rest["aria-describedby"]}
                  />
                )}
              </FormField>
            </>
          )}
        </FieldSet>
        <FormErrorAlert message={form.formState.errors.root?.serverError?.message ?? errorMessage} />
        {failures.length > 0 && (
          <div role="alert" className="space-y-2 text-sm text-destructive">
            <p>{t("apiKeys.virtualKeysTable.bulkEdit.partialFailure", { count: failures.length })}</p>
            <ul className="max-h-40 space-y-3 overflow-y-auto">
              {failures.map((failure) => (
                <li key={failure.key} className="space-y-1 break-words">
                  <p className="font-medium">
                    {targets.find((target) => target.token === failure.key)?.key_alias || failure.key}
                  </p>
                  <p className="whitespace-pre-wrap">{failure.failed_reason}</p>
                </li>
              ))}
            </ul>
          </div>
        )}
        <FormFooter
          isSubmitting={submitting}
          submitDisabled={disabled || targets.length === 0}
          cancelLabel={t("apiKeys.virtualKeysTable.bulkEdit.cancel")}
          onCancel={cancel}
          submitLabel={t("apiKeys.virtualKeysTable.bulkEdit.apply", { count: targets.length })}
          submittingLabel={t("apiKeys.virtualKeysTable.bulkEdit.pending")}
        />
      </form>
    </FormDialog>
  );
}
