"use client";

import { useMemo } from "react";
import { Controller, type FieldPath } from "react-hook-form";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { FieldError } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { createCustomerHierarchyEntity } from "./createCustomerHierarchyEntity";
import CustomerLimitsFields from "./CustomerLimitsFields";
import { hierarchyCreateDefaults } from "./customer-hierarchy-create/mapper";
import { createHierarchyCreateSchema, type HierarchyCreateFormValues } from "./customer-hierarchy-create/schema";
import type { CreatedCustomerHierarchyEntity, CustomerHierarchyCreateTarget } from "./customerHierarchyForms";

type Props = CustomerHierarchyCreateTarget & {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onCreated: (entity: CreatedCustomerHierarchyEntity) => void;
};

const HIERARCHY_SERVER_FIELD_MAP: Record<string, FieldPath<HierarchyCreateFormValues>> = {
  alias: "alias",
  customer_team_id: "identifier",
  customer_member_id: "identifier",
  budget: "budget",
  budget_id: "budget",
};

function CreateForm(props: Props) {
  const queryClient = useQueryClient();
  const { t } = useTranslation();
  const schema = useMemo(() => createHierarchyCreateSchema(props, t), [props, t]);
  const form = useZodForm(schema, {
    defaultValues: hierarchyCreateDefaults(props),
    mode: "onTouched",
  });
  const createMutation = useMutation({
    mutationFn: createCustomerHierarchyEntity,
    onSettled: () => queryClient.invalidateQueries({ queryKey: ["get", "/management/v1/customer_portal/limits"] }),
  });

  const resetForm = () => {
    form.reset(hierarchyCreateDefaults(props));
  };

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (create) => {
    form.clearErrors("root.serverError");
    try {
      const created = await createMutation.mutateAsync(create);
      if (!created) {
        form.setError("root.serverError", {
          type: "server",
          message: t("customerPortal.hierarchy.createFailed"),
        });
        return;
      }
      toast.success(
        t("customerPortal.hierarchy.created", {
          kind: t(props.kind === "team" ? "customerPortal.hierarchy.team" : "customerPortal.hierarchy.member"),
        }),
      );
      resetForm();
      props.onOpenChange(false);
      props.onCreated(created);
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: HIERARCHY_SERVER_FIELD_MAP,
        fallbackMessage: t("customerPortal.hierarchy.createFailed"),
      });
    }
  });

  const handleCancel = () => {
    if (isSubmitting) return;
    resetForm();
    props.onOpenChange(false);
  };

  const title = t(
    props.kind === "team" ? "customerPortal.hierarchy.createTeam" : "customerPortal.hierarchy.createMember",
  );
  const team = props.kind === "member" ? props.team : undefined;
  const hint = team
    ? t("customerPortal.hierarchy.createMemberHint", { team: team.alias || team.customer_team_id })
    : t(
        props.kind === "team"
          ? "customerPortal.hierarchy.createTeamHint"
          : "customerPortal.hierarchy.createOrganizationMemberHint",
        {
          organization: props.organization.alias || props.organization.customer_org_id,
        },
      );

  const handleLimitsChange = (
    patch: Parameters<Parameters<typeof CustomerLimitsFields>[0]["onChange"]>[0],
    onChange: (value: HierarchyCreateFormValues["budget"]) => void,
  ) => {
    const limits = {
      ...form.getValues("budget"),
      ...(props.kind === "team" ? { budgetEnabled: true } : {}),
      ...(patch.budgetMode ? { budgetEnabled: patch.budgetMode === "custom" } : {}),
      ...(patch.budgetId !== undefined ? { templateId: patch.budgetId } : {}),
      ...(patch.budgetAmount !== undefined ? { maxBudget: patch.budgetAmount } : {}),
      ...(patch.budgetDuration !== undefined ? { budgetDuration: patch.budgetDuration } : {}),
      ...(patch.tpm !== undefined ? { tpm: patch.tpm } : {}),
      ...(patch.rpm !== undefined ? { rpm: patch.rpm } : {}),
      ...(patch.softBudget !== undefined ? { softBudget: patch.softBudget } : {}),
      ...(patch.allowedModels !== undefined ? { allowedModels: patch.allowedModels } : {}),
    };
    onChange(limits);
    form.clearErrors("budget");
    form.clearErrors("root.serverError");
  };

  return (
    <FormDialog
      open={props.open}
      onOpenChange={props.onOpenChange}
      onReset={resetForm}
      isSubmitting={isSubmitting}
      title={title}
      description={hint}
      titleClassName="text-xl"
      contentClassName="max-h-[90dvh] overflow-y-auto sm:max-w-2xl"
    >
      <form onSubmit={onSubmit} noValidate className="space-y-5">
        <fieldset disabled={isSubmitting} className="min-w-0 space-y-5">
          <div className="grid gap-4 sm:grid-cols-2">
            <FormField control={form.control} name="alias" label={t("customerPortal.hierarchy.alias")}>
              {(field) => <Input {...field} autoFocus />}
            </FormField>
            <FormField
              control={form.control}
              name="identifier"
              label={t("customerPortal.hierarchy.customIdentifier")}
              description={t("customerPortal.hierarchy.identifierAutoGenerated")}
            >
              {(field) => <Input {...field} maxLength={256} />}
            </FormField>
          </div>
          <Controller
            control={form.control}
            name="budget"
            render={({ field, fieldState }) => {
              const fields = field.value;
              return (
                <div className="space-y-2">
                  <CustomerLimitsFields
                    fields={{
                      budgetMode: fields.budgetEnabled ? "custom" : "profile",
                      budgetId: fields.templateId,
                      budgetAmount: fields.maxBudget,
                      budgetDuration: fields.budgetDuration,
                      tpm: fields.tpm,
                      rpm: fields.rpm,
                      softBudget: fields.softBudget,
                      allowedModels: fields.allowedModels,
                    }}
                    profiles={props.kind === "member" ? props.organization.default_budgets : undefined}
                    disabled={isSubmitting}
                    idPrefix="create-member"
                    title={t(
                      props.kind === "member"
                        ? "customerPortal.hierarchy.memberLimits"
                        : "customerPortal.hierarchy.budgetTitle",
                    )}
                    description={t(
                      props.kind === "member"
                        ? "customerPortal.hierarchy.memberLimitsHelp"
                        : "customerPortal.hierarchy.teamLimitsHelp",
                    )}
                    invalid={Boolean(fieldState.error)}
                    errorId="hierarchy-budget-error"
                    onChange={(patch) => handleLimitsChange(patch, field.onChange)}
                  />
                  <FieldError id="hierarchy-budget-error" errors={[fieldState.error]} />
                </div>
              );
            }}
          />
        </fieldset>
        <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
        <FormFooter
          isSubmitting={isSubmitting}
          cancelLabel={t("customerPortal.common.cancel")}
          onCancel={handleCancel}
          submitLabel={t("customerPortal.hierarchy.create")}
          submittingLabel={t("customerPortal.hierarchy.creating")}
          bordered
        />
      </form>
    </FormDialog>
  );
}

export default function CreateCustomerHierarchyDialog(props: Props) {
  const parent =
    props.kind === "team"
      ? props.organization.customer_org_id
      : props.team?.customer_team_id ?? props.organization.customer_org_id;
  return props.open ? <CreateForm key={`${props.kind}:${parent}`} {...props} /> : null;
}
