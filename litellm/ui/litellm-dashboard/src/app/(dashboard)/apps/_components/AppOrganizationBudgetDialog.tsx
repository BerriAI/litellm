"use client";

import { useEffect, useMemo, useState } from "react";
import { useWatch, type FieldPath } from "react-hook-form";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { toast } from "sonner";
import { Input } from "@/components/ui/input";
import { FieldError } from "@/components/ui/field";
import { ErrorState } from "@/components/shared/ErrorState";
import { FormDialog } from "@/components/shared/form/FormDialog";
import { FormErrorAlert } from "@/components/shared/form/FormErrorAlert";
import { FormFooter } from "@/components/shared/form/FormFooter";
import { fetchClient } from "@/lib/http/api";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { applyServerErrors } from "@/lib/forms/applyServerErrors";
import { useFormSubmitLock } from "@/lib/forms/useFormSubmitLock";
import { useZodForm } from "@/lib/forms/useZodForm";
import { CustomerBudgetEditor } from "../../customers/_components/CustomerLimitsFields";
import { compactBudgetEditorFields, hasLegacyCustomerBudget } from "../../customers/_components/customerBudgetForm";
import { appBaseBudget, appOrganizationPresetId, type App, type AppResource, type AppOrganization } from "./appForms";
import { organizationAppKey, loadOrganizationApp } from "./appApi";
import { useAppBudgetGroups } from "./useAppBudgetGroups";
import { appResourceBody } from "./appSettingsMapper";
import { organizationAppDraft, organizationBudgetSource } from "./organizationAppMapper";
import { createOrganizationAppSchema, type OrganizationAppFormValues } from "./organizationAppSchema";

const ORG_APP_SERVER_FIELD_MAP: Record<string, FieldPath<OrganizationAppFormValues>> = {
  budget: "budget",
  budget_id: "budget",
};

export function AppOrganizationBudgetDialog({
  app,
  organizationId,
  organizationAlias,
  onClose,
}: {
  app: App;
  organizationId: string;
  organizationAlias: string;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const [pending, setPending] = useState(false);
  return (
    <FormDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      isSubmitting={pending}
      title={t("apps.customerAppBudget", { customer: organizationAlias || organizationId })}
      description={t("apps.customerAppBudgetDescription")}
      titleClassName="text-xl"
      contentClassName="max-h-[85vh] overflow-y-auto sm:max-w-2xl"
    >
      <div className="space-y-2">
        <label htmlFor="app-budget-resource" className="block text-sm text-muted-foreground">
          {t("apps.alias")}
        </label>
        <Input id="app-budget-resource" value={app.alias} readOnly />
      </div>
      <OrganizationApp
        key={`${app.app_id}:${organizationId}`}
        resource={app}
        organizationId={organizationId}
        organizationAlias={organizationAlias}
        pending={pending}
        onPendingChange={setPending}
        onClose={onClose}
      />
    </FormDialog>
  );
}

export function appOrganizationSourceLabel(
  app: App,
  row: AppOrganization | null,
  groups: readonly { budget_id: string; name: string }[],
  t: TFunction,
) {
  const profileId = appOrganizationPresetId(row, app);
  const profileName = groups.find((group) => group.budget_id === profileId)?.name;
  const labels = {
    inherit: t("apps.appDefault"),
    profile: profileName ?? t("apps.profile"),
    custom: t("customerPortal.organizationGroups.customBadge"),
  };
  const sourceLabel = labels[organizationBudgetSource(row)];
  const inheritedProfile = !row?.budget_id && !row?.tier_budget_id && !hasLegacyCustomerBudget(row);
  return inheritedProfile && profileName ? `${profileName} · ${sourceLabel}` : sourceLabel;
}

export function OrganizationApp({
  resource,
  organizationId,
  organizationAlias,
  pending,
  onPendingChange,
  onClose,
}: {
  resource: AppResource;
  organizationId: string;
  organizationAlias?: string | null;
  pending: boolean;
  onPendingChange: (pending: boolean) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const associationOptions = {
    queryKey: organizationAppKey(resource.app_id ?? null, organizationId),
    queryFn: () => loadOrganizationApp(resource.app_id!, organizationId),
    enabled: Boolean(resource.app_id),
    retry: false,
  };
  const association = useQuery(associationOptions);
  const row = association.data ?? null;
  const app = useQuery({
    queryKey: ["app", resource.app_id],
    queryFn: async () =>
      (
        await fetchClient.GET("/management/v1/apps/{app_id}", {
          params: { path: { app_id: resource.app_id! } },
        })
      ).data,
    enabled: Boolean(resource.app_id),
  });
  const presetId = appOrganizationPresetId(association.data, app.data);
  const groups = useAppBudgetGroups(association.data?.budget ? [] : [presetId]);
  const catalog = groups.data ?? { default_budgets: [], legacy_budgets: [] };
  const legacyGroup = catalog.legacy_budgets.find((group) => group.budget_id === presetId);
  const ownsPolicy = organizationBudgetSource(row) === "custom";
  const catalogError = (groups.isError || app.isError) && (
    <ErrorState
      message={extractProxyErrorMessage(groups.error ?? app.error)}
      onRetry={() => void Promise.all([groups.refetch(), ...(resource.app_id ? [app.refetch()] : [])])}
    />
  );
  if (!ownsPolicy) {
    if (groups.isPending || (resource.app_id && app.isPending)) return <p role="status">{t("apps.loading")}</p>;
    if (catalogError) return catalogError;
  }
  if (resource.app_id && association.isPending) return <p role="status">{t("apps.loading")}</p>;
  if (association.isError)
    return (
      <ErrorState message={extractProxyErrorMessage(association.error)} onRetry={() => void association.refetch()} />
    );
  return (
    <>
      {catalogError}
      <OrganizationAppForm
        resource={resource}
        organizationId={organizationId}
        organizationAlias={organizationAlias}
        row={row}
        groups={catalog.default_budgets}
        inherited={groups.displayBudgets.find((group) => group.budget_id === presetId) ?? null}
        legacyGroup={legacyGroup}
        pending={pending}
        onPendingChange={onPendingChange}
        onClose={onClose}
      />
    </>
  );
}

function OrganizationAppForm({
  resource,
  organizationId,
  organizationAlias,
  row,
  groups,
  inherited,
  legacyGroup,
  pending,
  onPendingChange,
  onClose,
}: {
  resource: AppResource;
  organizationId: string;
  organizationAlias?: string | null;
  row: AppOrganization | null;
  groups: NonNullable<ReturnType<typeof useAppBudgetGroups>["data"]>["default_budgets"];
  inherited: import("../../customers/_components/customerBudgetForm").Budget | null;
  legacyGroup?: NonNullable<ReturnType<typeof useAppBudgetGroups>["data"]>["legacy_budgets"][number];
  pending: boolean;
  onPendingChange: (pending: boolean) => void;
  onClose: () => void;
}) {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const [original] = useState(() => appBaseBudget(row, inherited));
  const schema = useMemo(() => createOrganizationAppSchema(original, row, t), [original, row, t]);
  const form = useZodForm(schema, {
    defaultValues: organizationAppDraft(row, original),
    mode: "onTouched",
  });
  const source = useWatch({ control: form.control, name: "source" });
  const budget = useWatch({ control: form.control, name: "budget" });

  const saveMutation = useMutation({
    mutationFn: async (body: ReturnType<typeof schema.parse>) => {
      const appId =
        resource.app_id ??
        (await fetchClient.POST("/management/v1/apps", { body: appResourceBody(resource) })).data?.app_id;
      if (!appId) throw new Error(t("apps.saveFailed"));
      await fetchClient.PUT("/management/v1/apps/{app_id}/customer_organizations/{customer_org_id}", {
        params: { path: { app_id: appId, customer_org_id: organizationId } },
        body,
      });
      await Promise.all(
        ["apps", "app-resources", "app-organization", "app-member"].map((key) =>
          queryClient.invalidateQueries({ queryKey: [key] }),
        ),
      );
    },
  });

  const { isSubmitting, onSubmit } = useFormSubmitLock(form, async (body) => {
    form.clearErrors("root.serverError");
    try {
      await saveMutation.mutateAsync(body);
      toast.success(t("apps.saved"));
      onClose();
    } catch (error) {
      applyServerErrors(error, form, {
        fieldMap: ORG_APP_SERVER_FIELD_MAP,
        fallbackMessage: t("apps.saveFailed"),
      });
    }
  });

  useEffect(() => {
    onPendingChange(isSubmitting);
    return () => onPendingChange(false);
  }, [isSubmitting, onPendingChange]);

  const busy = isSubmitting || pending;

  const handleCancel = () => {
    if (busy) return;
    onClose();
  };

  const changeSource = (nextSource: string | null) => {
    if (!nextSource) return;
    const selected = groups.find((group) => `profile:${group.budget_id}` === source);
    const policy = selected ?? original;
    if (nextSource === "custom") {
      form.setValue("policy", policy);
      form.setValue("budget", compactBudgetEditorFields(policy));
    }
    form.setValue("source", nextSource);
    form.clearErrors("budget");
    form.clearErrors("root.serverError");
  };

  const changeBudget = (nextBudget: typeof budget) => {
    form.setValue("budget", nextBudget);
    form.clearErrors("budget");
    form.clearErrors("root.serverError");
  };

  return (
    <form onSubmit={onSubmit} noValidate aria-label={t("apps.organizationSettings")} className="space-y-5">
      <fieldset disabled={busy} className="min-w-0 space-y-5">
        <div className="space-y-2">
          <CustomerBudgetEditor
            id="app-budget-source"
            title={t("apps.source")}
            description={t("apps.customerAppLimitHint")}
            budget={{
              modelScope: resource,
              fields: budget,
              onChange: changeBudget,
              disabled: busy,
              id: "org-app-override",
              invalid: Boolean(form.formState.errors.budget),
              errorId: "org-app-budget-error",
            }}
            source={{
              profiles: groups,
              value: source,
              onChange: changeSource,
              title: t("apps.source"),
              disabled: busy,
              inheritedOption: { label: t("apps.appDefault"), summary: t("apps.appDefaultHint") },
              unavailableSelection: legacyGroup && {
                value: `profile:${legacyGroup.budget_id}`,
                label: t("apps.legacyOrganizationGroup", { name: legacyGroup.name }),
                summary: t("apps.legacyOrganizationGroupHint"),
              },
            }}
          />
          <FieldError id="org-app-budget-error" errors={[form.formState.errors.budget]} />
        </div>
        <p className="text-xs text-muted-foreground">
          {t("apps.onlyThisPair", { customer: organizationAlias || organizationId, alias: resource.alias })}
        </p>
      </fieldset>
      <FormErrorAlert message={form.formState.errors.root?.serverError?.message} />
      <FormFooter
        isSubmitting={busy}
        cancelLabel={t("customerPortal.common.cancel")}
        onCancel={handleCancel}
        submitLabel={t("apps.saveBudget")}
        submittingLabel={t("customerPortal.hierarchy.saving")}
        bordered
      />
    </form>
  );
}
