"use client";

import { useMemo } from "react";
import { Controller, type FieldPath } from "react-hook-form";
import { useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { $api } from "@/lib/http/api";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { FieldError } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { ErrorState } from "@/components/shared/ErrorState";
import { customerCreateDefaults } from "./customer-create/mapper";
import { createCustomerCreateSchema, type CustomerCreateFormValues } from "./customer-create/schema";
import CustomerLimitsFields from "./CustomerLimitsFields";
import CustomerBudgetGroupsEditor from "./CustomerBudgetGroupsEditor";

interface Props {
  open: boolean;
  onOpenChange: (o: boolean) => void;
  onCreated: (customerOrgId: string) => void;
}

const limitsIdPrefix = "cc";

const CREATE_CUSTOMER_SERVER_FIELD_MAP: Record<string, FieldPath<CustomerCreateFormValues>> = {
  alias: "name",
  customer_org_id: "customerOrgId",
  budget_id: "limits",
  budget: "limits",
  default_budgets: "budgetGroups",
  default_budget_template: "budgetGroups",
};

export default function CreateCustomerDialog({ open, onOpenChange, onCreated }: Props) {
  const queryClient = useQueryClient();
  const { t } = useTranslation();
  const schema = useMemo(() => createCustomerCreateSchema(t), [t]);
  const form = useZodForm(schema, {
    defaultValues: customerCreateDefaults(),
    mode: "onTouched",
  });
  const groups = $api.useQuery("get", "/management/v1/customer_organization_budget_groups", {}, { enabled: open });
  const defaultBudgetId = groups.data?.default_budget_template_id;
  const defaultBudgetMode = defaultBudgetId ? ("profile" as const) : ("custom" as const);
  const create = $api.useMutation("post", "/management/v1/customer_organizations", {
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["get", "/management/v1/customer_portal/limits"] }),
  });

  const resetForm = () => {
    form.reset(customerCreateDefaults());
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (body) => {
    if (groups.isPending) return;
    form.clearErrors("root.serverError");
    try {
      const customer = await create.mutateAsync({ body });
      toast.success(t("customerPortal.toasts.created", { name: customer.alias || body.alias }));
      onCreated(customer.customer_org_id);
      resetForm();
      onOpenChange(false);
    } catch (error) {
      applyServerErrors(error, form, { fieldMap: CREATE_CUSTOMER_SERVER_FIELD_MAP });
    }
  });

  const clearLimitsErrors = () => {
    form.clearErrors("limits");
    form.clearErrors("root.serverError");
  };

  const clearBudgetGroupsErrors = () => {
    form.clearErrors("budgetGroups");
    form.clearErrors("root.serverError");
  };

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
      title={t("customerPortal.createDialog.title")}
      titleClassName="text-xl"
      contentClassName="max-h-[90dvh] w-[calc(100%-2rem)] overflow-y-auto sm:max-w-5xl"
    >
      <form onSubmit={onSubmit} noValidate className="space-y-5">
        <fieldset disabled={isSubmitting} className="min-w-0 space-y-5">
          <div className="grid gap-4 sm:grid-cols-2">
            <FormField control={form.control} name="name" label={t("customerPortal.createDialog.name")} required>
              {(field) => <Input {...field} placeholder={t("customerPortal.createDialog.namePlaceholder")} autoFocus />}
            </FormField>
            <FormField
              control={form.control}
              name="customerOrgId"
              label={t("customerPortal.createDialog.customerIdOptional")}
            >
              {(field) => <Input {...field} placeholder={t("customerPortal.createDialog.customerIdPlaceholder")} />}
            </FormField>
          </div>
          <Controller
            control={form.control}
            name="limits"
            render={({ field, fieldState }) => {
              const effectiveFields =
                field.value.budgetMode === "inherit" && groups.isSuccess
                  ? {
                      ...field.value,
                      budgetMode: defaultBudgetMode,
                      budgetId: defaultBudgetId ?? "",
                    }
                  : field.value;
              return (
                <div className="space-y-2">
                  <CustomerLimitsFields
                    fields={effectiveFields}
                    profiles={groups.data?.default_budgets ?? []}
                    title={t("customerPortal.createDialog.organizationLimits")}
                    description={t("customerPortal.createDialog.organizationLimitsHelp")}
                    idPrefix={limitsIdPrefix}
                    loading={groups.isPending}
                    inheritedOption={{
                      label: t("customerPortal.budgetGroups.organizationDefault"),
                      summary: t("customerPortal.budgetGroups.organizationDefaultHelp"),
                    }}
                    disabled={isSubmitting}
                    invalid={Boolean(fieldState.error)}
                    errorId="create-customer-limits-error"
                    onChange={(patch) => {
                      field.onChange({ ...effectiveFields, ...patch });
                      clearLimitsErrors();
                    }}
                  />
                  <FieldError id="create-customer-limits-error" errors={[fieldState.error]} />
                </div>
              );
            }}
          />
          {groups.isError && <ErrorState onRetry={() => void groups.refetch()} />}
          <Controller
            control={form.control}
            name="budgetGroups"
            render={({ field, fieldState }) => (
              <div className="space-y-2">
                <CustomerBudgetGroupsEditor
                  groups={field.value.groups}
                  defaultGroupId={field.value.defaultGroupId}
                  disabled={isSubmitting}
                  onChange={(nextGroups, defaultGroupId) => {
                    field.onChange({ groups: nextGroups, defaultGroupId });
                    clearBudgetGroupsErrors();
                  }}
                />
                <FieldError errors={[fieldState.error]} />
              </div>
            )}
          />
        </fieldset>
        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("customerPortal.common.cancel")}
          onCancel={handleCancel}
          submitLabel={t("customerPortal.createDialog.submit")}
          submittingLabel={t("customerPortal.createDialog.creating")}
          submitDisabled={groups.isPending}
          bordered
        />
      </form>
    </FormDialog>
  );
}
