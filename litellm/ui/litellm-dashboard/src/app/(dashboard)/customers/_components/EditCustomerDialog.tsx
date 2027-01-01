"use client";

import { useMemo } from "react";
import type { FieldPath } from "react-hook-form";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { $api } from "@/lib/http/api";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import type { EndUser } from "@/app/(dashboard)/hooks/customers/useCustomers";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { Input } from "@/components/ui/input";
import { decimalOnly } from "./customerForms";
import { customerToForm, toUpdateCustomerBody } from "./editCustomerMapper";
import { createEditCustomerSchema, type EditCustomerFormValues } from "./editCustomerSchema";

interface Props {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  customer: EndUser;
  onSaved: () => void;
}

const EDIT_CUSTOMER_SERVER_FIELD_MAP: Record<string, FieldPath<EditCustomerFormValues>> = {
  alias: "alias",
  max_budget: "budget",
};

function EditCustomerForm({ open, onOpenChange, customer, onSaved }: Props) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const schema = useMemo(() => createEditCustomerSchema(t), [t]);
  const form = useZodForm(schema, {
    defaultValues: customerToForm(customer),
    mode: "onTouched",
  });
  const budgetId = customer.litellm_budget_table?.budget_id ?? null;
  const update = $api.useMutation("post", "/customer/update", {
    onSettled: () =>
      Promise.all([
        queryClient.invalidateQueries({ queryKey: ["get", "/customer/list"] }),
        queryClient.invalidateQueries({ queryKey: ["get", "/customer/info"] }),
      ]),
  });

  const resetForm = () => {
    form.reset(customerToForm(customer));
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (values) => {
    form.clearErrors("root.serverError");
    try {
      await update.mutateAsync({ body: toUpdateCustomerBody(customer, values) });
      toast.success(t("customerPortal.toasts.updated"));
      onSaved();
      resetForm();
      onOpenChange(false);
    } catch (error) {
      applyServerErrors(error, form, { fieldMap: EDIT_CUSTOMER_SERVER_FIELD_MAP });
    }
  });

  const handleCancel = () => {
    if (isSubmitting) return;
    resetForm();
    onOpenChange(false);
  };

  return (
    <FormDialog
      open={open}
      onOpenChange={onOpenChange}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={t("customerPortal.editDialog.title")}
      description={<span className="font-mono text-xs">{customer.user_id}</span>}
      contentClassName="sm:max-w-md"
    >
      <form onSubmit={onSubmit} noValidate className="space-y-4">
        <fieldset disabled={isSubmitting} className="min-w-0 space-y-4">
          <FormField control={form.control} name="alias" label={t("customerPortal.editDialog.alias")}>
            {(field) => <Input {...field} autoFocus />}
          </FormField>
          <FormField control={form.control} name="budget" label={t("customerPortal.editDialog.maxBudget")}>
            {(field) => (
              <Input
                {...field}
                inputMode="decimal"
                onChange={(e) => field.onChange(decimalOnly(e.target.value))}
                placeholder={t("customerPortal.editDialog.maxBudgetPlaceholder")}
              />
            )}
          </FormField>
          {budgetId && (
            <p className="text-xs text-muted-foreground">
              {t("customerPortal.editDialog.sharedBudgetWarning", { budgetId })}
            </p>
          )}
        </fieldset>
        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("customerPortal.common.cancel")}
          onCancel={handleCancel}
          submitLabel={t("customerPortal.common.save")}
          submittingLabel={t("customerPortal.hierarchy.saving")}
        />
      </form>
    </FormDialog>
  );
}

export default function EditCustomerDialog(props: Props) {
  return props.open ? <EditCustomerForm key={props.customer.user_id} {...props} /> : null;
}
