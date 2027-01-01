"use client";

import { useEffect, useMemo, useState } from "react";
import { useWatch, type FieldPath } from "react-hook-form";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { uiHref } from "@/utils/uiHref";
import { Input } from "@/components/ui/input";
import { FieldError } from "@/components/ui/field";
import { MultiSelect } from "@/components/shared/MultiSelect";
import { SearchSelect } from "@/components/shared/SearchSelect";
import { ErrorState } from "@/components/shared/ErrorState";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormField } from "@/components/shared/form/FormField";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { fetchClient } from "@/lib/http/api";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { CustomerBudgetEditor } from "../../customers/_components/CustomerLimitsFields";
import { changeBudgetSelection } from "../../customers/_components/customerBudgetForm";
import type { BudgetGroups } from "../../customers/_components/customerBudgetGroupsPlan";
import { customerOrganizationsCall } from "../../customers/_components/customerOrganizations";
import useAuthorized from "../../hooks/useAuthorized";
import { useAppGroupBudgetGroups, useAppBudgetGroups } from "./useAppBudgetGroups";
import { useManagedApps } from "./useManagedApps";
import { invalidateAppBudgets } from "./appApi";
import type { App, AppResource } from "./appForms";
import type { AppGroup, AppGroupOrganization } from "./appGroupApi";
import { appGroupBudgetDraft } from "./appGroupBudgetMapper";
import { createAppGroupBudgetSchema, type AppGroupBudgetFormValues } from "./appGroupBudgetSchema";

export type GroupBudgetTarget =
  | { kind: "group"; group?: AppGroup }
  | { kind: "organization"; group: AppGroup; organization?: AppGroupOrganization };

const APP_GROUP_SERVER_FIELD_MAP: Record<string, FieldPath<AppGroupBudgetFormValues>> = {
  name: "name",
  description: "description",
  apps: "appResources",
  customer_org_id: "organization",
  budget: "budget",
  budget_id: "budget",
};

export default function AppGroupBudgetDialog({ target, onClose }: { target: GroupBudgetTarget; onClose: () => void }) {
  const { t } = useTranslation();
  const [pending, setPending] = useState(false);
  const overall = useAppGroupBudgetGroups(target.kind === "group");
  const organization = useAppBudgetGroups([], target.kind === "organization");
  const catalog = target.kind === "group" ? overall : organization;
  const managed = useManagedApps(target.kind === "group");
  const membershipQueries =
    target.kind === "group"
      ? [managed.definition, ...(managed.resourceType ? [managed.resources, managed.apps] : [])]
      : [];
  const queries = [catalog, ...membershipQueries];
  const loading = queries.some((query) => query.isPending);
  const failed = queries.find((query) => query.isError);
  const ready = Boolean(catalog.data && !loading && !failed);
  const groupTitle = target.group ? "apps.groups.edit" : "apps.groups.create";
  return (
    <FormDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      isSubmitting={pending}
      title={t(target.kind === "organization" ? "apps.groups.customerBudget" : groupTitle)}
      description={t("apps.groups.capHint")}
      titleClassName="text-xl"
      contentClassName="max-h-[85vh] overflow-y-auto sm:max-w-4xl"
    >
      {loading && (
        <p role="status" className="py-4">
          {t("apps.loading")}
        </p>
      )}
      {failed && (
        <div className="py-4">
          <ErrorState message={extractProxyErrorMessage(failed.error)} onRetry={() => void failed.refetch()} />
        </div>
      )}
      {ready && catalog.data && (
        <GroupBudgetForm
          target={target}
          resources={managed.resources.data ?? []}
          apps={managed.apps.data ?? []}
          profiles={catalog.data.default_budgets}
          defaultBudgetId={target.kind === "group" ? catalog.data.default_budget_template_id : null}
          onClose={onClose}
          onPendingChange={setPending}
        />
      )}
    </FormDialog>
  );
}

function GroupBudgetForm({
  target,
  resources,
  apps,
  profiles,
  defaultBudgetId,
  onClose,
  onPendingChange,
}: {
  target: GroupBudgetTarget;
  resources: readonly AppResource[];
  apps: readonly App[];
  profiles: BudgetGroups["default_budgets"];
  defaultBudgetId?: string | null;
  onClose: () => void;
  onPendingChange: (pending: boolean) => void;
}) {
  const { t } = useTranslation();
  const { accessToken, userId } = useAuthorized();
  const queryClient = useQueryClient();
  const organizations = useQuery({
    queryKey: ["customer-organizations", userId],
    queryFn: ({ signal }) => customerOrganizationsCall(accessToken!, signal),
    enabled: target.kind === "organization" && Boolean(accessToken),
  });
  const schema = useMemo(() => createAppGroupBudgetSchema(target, resources, t), [target, resources, t]);
  const form = useZodForm(schema, {
    defaultValues: appGroupBudgetDraft(target, apps, profiles, defaultBudgetId),
    mode: "onTouched",
  });
  const budget = useWatch({ control: form.control, name: "budget" });
  const budgetSource = useWatch({ control: form.control, name: "budgetSource" });

  const saveMutation = useMutation({
    mutationFn: async (parsed: ReturnType<typeof schema.parse>) => {
      const { name, description, organization, selection, selectedApps } = parsed;
      if (target.kind === "organization") {
        await fetchClient.PUT("/management/v1/app_groups/{app_group_id}/customer_organizations/{customer_org_id}", {
          params: { path: { app_group_id: target.group.app_group_id, customer_org_id: organization } },
          body: selection,
        });
      } else if (target.group) {
        await fetchClient.PATCH("/management/v1/app_groups/{app_group_id}", {
          params: { path: { app_group_id: target.group.app_group_id } },
          body: { name, description, apps: selectedApps, ...selection },
        });
      } else {
        await fetchClient.POST("/management/v1/app_groups", {
          body: { name, description, apps: selectedApps, ...selection },
        });
      }
      await invalidateAppBudgets(queryClient);
    },
  });

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (parsed) => {
    form.clearErrors("root.serverError");
    try {
      await saveMutation.mutateAsync(parsed);
      toast.success(t("apps.saved"));
      onClose();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: APP_GROUP_SERVER_FIELD_MAP,
        fallbackMessage: t("apps.saveFailed"),
      });
    }
  });

  useEffect(() => {
    onPendingChange(isSubmitting);
    return () => onPendingChange(false);
  }, [isSubmitting, onPendingChange]);

  const handleCancel = () => {
    if (isSubmitting) return;
    onClose();
  };

  const handleBudgetChange = (value: typeof budget) => {
    form.setValue("budget", value);
    form.clearErrors("budget");
    form.clearErrors("root.serverError");
  };

  const changeSource = (source: string | null) => {
    if (!source) return;
    const current = form.getValues();
    const next = changeBudgetSelection(current, source, profiles);
    form.setValue("budgetSource", next.budgetSource);
    if ("budget" in next && next.budget !== undefined) {
      form.setValue("budget", next.budget);
    }
    if ("policy" in next && next.policy !== undefined) {
      form.setValue("policy", next.policy);
    }
    form.clearErrors("budget");
    form.clearErrors("root.serverError");
  };

  return (
    <form onSubmit={onSubmit} noValidate aria-label={t("apps.groups.budgetSettings")} className="space-y-5">
      <fieldset disabled={isSubmitting} className="min-w-0 space-y-5">
        {target.kind === "group" ? (
          <>
            <FormField control={form.control} name="name" label={t("apps.groups.name")} required>
              {(field) => <Input {...field} maxLength={255} />}
            </FormField>
            <FormField
              control={form.control}
              name="appResources"
              label={t("apps.groups.apps")}
              description={t("apps.groups.selectionHint")}
            >
              {(field) => (
                <MultiSelect
                  id={field.id}
                  aria-describedby={field["aria-describedby"]}
                  placeholder={t("apps.groups.selectApps")}
                  value={field.value}
                  onValueChange={field.onChange}
                  disabled={isSubmitting}
                  options={resources.map((resource) => ({
                    value: resource.resource_id,
                    label: resource.alias,
                    description: resource.resource_id,
                  }))}
                />
              )}
            </FormField>
            <FormField control={form.control} name="description" label={t("apps.groups.description")}>
              {(field) => <Input {...field} />}
            </FormField>
          </>
        ) : (
          <div className="space-y-2">
            <FormField control={form.control} name="organization" label={t("apps.groups.customer")} required>
              {(field) => (
                <SearchSelect
                  id={field.id}
                  ref={field.ref}
                  onBlur={field.onBlur}
                  aria-invalid={field["aria-invalid"]}
                  aria-describedby={field["aria-describedby"]}
                  aria-required={field["aria-required"]}
                  className="w-full"
                  value={field.value || undefined}
                  onValueChange={(value) => field.onChange(value ?? "")}
                  disabled={Boolean(target.organization) || organizations.isPending || isSubmitting}
                  options={(organizations.data ?? []).map((org) => ({
                    value: org.customer_org_id,
                    label: org.alias || org.customer_org_id,
                  }))}
                />
              )}
            </FormField>
            {organizations.isError && (
              <ErrorState
                message={extractProxyErrorMessage(organizations.error)}
                onRetry={() => void organizations.refetch()}
              />
            )}
          </div>
        )}
        <div className="space-y-2">
          <CustomerBudgetEditor
            id="app-group-budget"
            title={t("apps.groups.sharedBudget")}
            description={t("apps.groups.capHint")}
            budget={{
              fields: budget,
              onChange: handleBudgetChange,
              disabled: isSubmitting,
              invalid: Boolean(form.formState.errors.budget),
              errorId: "app-group-budget-error",
            }}
            source={{
              profiles,
              value: budgetSource,
              onChange: changeSource,
              title: t("apps.source"),
              disabled: isSubmitting,
              inheritedOption: {
                label: t("customerPortal.createDialog.noLimit"),
                summary: t("apps.noAdditionalLimits"),
              },
            }}
          />
          <FieldError id="app-group-budget-error" errors={[form.formState.errors.budget]} />
        </div>
        {target.kind === "group" && (
          <a className="text-sm text-primary hover:underline" href={`${uiHref("customers/settings")}?tab=app-group`}>
            {t("apps.groups.manageBudgetGroups")}
          </a>
        )}
      </fieldset>
      <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
      <FormFooter
        isSubmitting={isSubmitting}
        cancelLabel={t("customerPortal.common.cancel")}
        onCancel={handleCancel}
        submitLabel={t("customerPortal.hierarchy.save")}
        submittingLabel={t("customerPortal.hierarchy.saving")}
        bordered
      />
    </form>
  );
}
