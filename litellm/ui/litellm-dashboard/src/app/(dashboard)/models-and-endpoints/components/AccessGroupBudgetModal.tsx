"use client";

import React, { useMemo } from "react";
import { Trans, useTranslation } from "react-i18next";
import { z } from "zod";
import i18n from "@/i18n/i18n";
import BudgetDurationDropdown from "@/components/common_components/budget_duration_dropdown";
import { FieldGroup } from "@/components/ui/field";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { labelWithHint } from "@/components/shared/form/LabelWithHint";
import { TooltipProvider } from "@/components/ui/tooltip";
import NumericalInput from "@/components/shared/numerical_input";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { ModelAccessGroup } from "@/app/(dashboard)/hooks/modelAccessGroups/useModelAccessGroups";
import { SetModelAccessGroupBudgetParams } from "@/app/(dashboard)/hooks/modelAccessGroups/useSetModelAccessGroupBudget";
import {
  accessGroupBudgetFormValues,
  buildAccessGroupBudgetBody,
  hasAnyBudgetValue,
  type AccessGroupBudgetFormValues,
} from "./accessGroupBudgetPayload";

const optionalNonNegativeBudget = z
  .string()
  .optional()
  .refine(
    (value) => {
      if (value === undefined || value.trim() === "") return true;
      const parsed = Number(value);
      return Number.isFinite(parsed) && parsed >= 0;
    },
    { error: () => i18n.t("modelsAndEndpoints.accessGroupBudgetModal.validation.nonNegative") },
  );

const budgetSchema = z
  .object({
    max_budget: optionalNonNegativeBudget,
    soft_budget: optionalNonNegativeBudget,
    budget_duration: z.string().optional(),
  })
  .refine(hasAnyBudgetValue, {
    error: () => i18n.t("modelsAndEndpoints.accessGroupBudgetModal.validation.atLeastOne"),
    path: ["max_budget"],
  });

const BUDGET_SERVER_FIELD_MAP: Record<string, keyof AccessGroupBudgetFormValues> = {
  max_budget: "max_budget",
  soft_budget: "soft_budget",
  budget_duration: "budget_duration",
};

interface AccessGroupBudgetModalProps {
  accessGroup: ModelAccessGroup | null;
  isSaving: boolean;
  onCancel: () => void;
  onSubmit: (params: SetModelAccessGroupBudgetParams) => void | Promise<void>;
}

const AccessGroupBudgetModal: React.FC<AccessGroupBudgetModalProps> = ({
  accessGroup,
  isSaving,
  onCancel,
  onSubmit,
}) => {
  const { t } = useTranslation();
  const budget = accessGroup?.budget ?? null;
  const initialValues = useMemo(() => accessGroupBudgetFormValues(budget), [budget]);
  const form = useZodForm(budgetSchema, {
    defaultValues: initialValues,
    values: initialValues,
    mode: "onTouched",
  });

  const resetForm = () => {
    form.reset(initialValues);
  };

  const { isSubmitting, onSubmit: handleFormSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      await onSubmit(buildAccessGroupBudgetBody(values));
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: BUDGET_SERVER_FIELD_MAP,
        fallbackMessage: t("modelsAndEndpoints.accessGroupBudgetModal.saveFailed"),
      });
    }
  });

  const submitting = isSubmitting || isSaving;

  const handleCancel = () => {
    if (submitting) return;
    resetForm();
    onCancel();
  };

  return (
    <FormDialog
      open={accessGroup !== null}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
      onReset={resetForm}
      isSubmitting={submitting}
      title={t("modelsAndEndpoints.accessGroupBudgetModal.title", {
        action: budget
          ? t("modelsAndEndpoints.accessGroupBudgetModal.edit")
          : t("modelsAndEndpoints.accessGroupBudgetModal.set"),
        accessGroup: accessGroup?.access_group,
      })}
      description={
        <Trans
          i18nKey="modelsAndEndpoints.accessGroupBudgetModal.description"
          components={{ allProxyModels: <code>all-proxy-models</code> }}
        />
      }
      contentClassName="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-[560px]"
    >
      <form onSubmit={handleFormSubmit} noValidate>
        <TooltipProvider>
          <FieldGroup className="mt-4">
            <FormField
              control={form.control}
              name="max_budget"
              label={labelWithHint(
                t("modelsAndEndpoints.accessGroupBudgetModal.maxBudget.label"),
                t("modelsAndEndpoints.accessGroupBudgetModal.maxBudget.hint"),
              )}
            >
              {({ ref, value, ...field }) => <NumericalInput {...field} ref={ref} value={value ?? ""} step={0.01} />}
            </FormField>

            <FormField
              control={form.control}
              name="soft_budget"
              label={labelWithHint(
                t("modelsAndEndpoints.accessGroupBudgetModal.softBudget.label"),
                t("modelsAndEndpoints.accessGroupBudgetModal.softBudget.hint"),
              )}
            >
              {({ ref, value, ...field }) => <NumericalInput {...field} ref={ref} value={value ?? ""} step={0.01} />}
            </FormField>

            <FormField
              control={form.control}
              name="budget_duration"
              label={labelWithHint(
                t("modelsAndEndpoints.accessGroupBudgetModal.resetBudget.label"),
                t("modelsAndEndpoints.accessGroupBudgetModal.resetBudget.hint"),
              )}
            >
              {({
                id,
                ref,
                value,
                onChange,
                onBlur,
                "aria-invalid": ariaInvalid,
                "aria-describedby": ariaDescribedBy,
              }) => (
                <BudgetDurationDropdown
                  id={id}
                  ref={ref}
                  value={value || null}
                  onChange={(next) => onChange(next ?? undefined)}
                  onBlur={onBlur}
                  aria-invalid={ariaInvalid}
                  aria-describedby={ariaDescribedBy}
                  placeholder={t("modelsAndEndpoints.accessGroupBudgetModal.resetBudget.keepCurrent")}
                />
              )}
            </FormField>
          </FieldGroup>

          <p className="mt-3 text-xs text-muted-foreground">
            {t("modelsAndEndpoints.accessGroupBudgetModal.blankFieldNote")}
          </p>

          <FormErrorAlert message={form.formState.errors.root?.serverError?.message} className="mt-4" />

          <FormFooter
            isSubmitting={submitting}
            cancelLabel={t("modelsAndEndpoints.accessGroupBudgetModal.cancel")}
            onCancel={handleCancel}
            submitLabel={t("modelsAndEndpoints.accessGroupBudgetModal.save")}
            submittingLabel={t("modelsAndEndpoints.accessGroupBudgetModal.saving")}
          />
        </TooltipProvider>
      </form>
    </FormDialog>
  );
};

export default AccessGroupBudgetModal;
