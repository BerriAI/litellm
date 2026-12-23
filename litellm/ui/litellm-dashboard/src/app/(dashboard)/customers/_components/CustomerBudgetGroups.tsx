"use client";

import type { BudgetGroupCatalogScope } from "./CustomerBudgetCatalog";

import { useState, type FormEvent } from "react";
import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";
import { toast } from "sonner";
import { fetchClient } from "@/lib/http/api";
import { useZodForm } from "@/lib/forms/useZodForm";
import { useCustomerBudgetSave } from "./useCustomerBudgetSave";
import { Button } from "@/components/ui/button";
import type { Organization } from "./customerHierarchyForms";
import CustomerBudgetGroupsEditor from "./CustomerBudgetGroupsEditor";
import type { BudgetGroups } from "./customerBudgetGroupsPlan";
import type { CustomerBudgetGroupFields } from "./customerOrganizationForm";
import { customerBudgetGroupsDefaults, toCustomerBudgetGroupsPlan } from "./customer-budget-groups/mapper";
import { customerBudgetGroupsSchema } from "./customer-budget-groups/schema";

type Props =
  | { organization: Organization; onSaved: (organization: Organization) => void | Promise<void>; global?: false }
  | {
      organization: BudgetGroups;
      onSaved: (groups: BudgetGroups) => void | Promise<void>;
      global: true;
      scope?: BudgetGroupCatalogScope;
    };

export default function CustomerBudgetGroups(props: Props) {
  const { organization } = props;
  const endpoints = {
    "overall-app": "/management/v1/app_budget_groups",
    "app-group": "/management/v1/app_group_budget_groups",
    app: "/management/v1/app_customer_organization_budget_groups",
    "app-member": "/management/v1/app_customer_member_budget_groups",
    organization: "/management/v1/customer_organization_budget_groups",
  } as const;
  const globalEndpoint = endpoints[(props.global && props.scope) || "organization"];
  const onSaved = async (data: BudgetGroups | Organization | undefined) => {
    if (!data) {
      setError(t("customerPortal.hierarchy.error"));
      return false;
    }
    if (props.global) await props.onSaved(data);
    else if ("customer_org_id" in data) await props.onSaved(data);
    return true;
  };
  const { t } = useTranslation();
  const [draftBase, setDraftBase] = useState<BudgetGroups | null>(null);
  const { pending, error, setError, run } = useCustomerBudgetSave();
  const base = draftBase ?? organization;
  const schema = customerBudgetGroupsSchema(base, !props.global);
  const form = useZodForm(schema, { defaultValues: customerBudgetGroupsDefaults(base) });
  const [watchedGroups, watchedDefaultGroupId] = useWatch({
    control: form.control,
    name: ["groups", "defaultGroupId"],
  });
  const defaults = customerBudgetGroupsDefaults(base);
  const groups = draftBase ? watchedGroups : defaults.groups;
  const defaultGroupId = draftBase ? watchedDefaultGroupId : defaults.defaultGroupId;
  const plan = toCustomerBudgetGroupsPlan(base, { groups, defaultGroupId }, !props.global);
  const unchanged = plan.ok && !plan.changed;
  const changeGroups = (nextGroups: CustomerBudgetGroupFields[], nextDefaultGroupId: string) => {
    if (!draftBase) setDraftBase(organization);
    form.setValue("groups", nextGroups);
    form.setValue("defaultGroupId", nextDefaultGroupId);
    setError(null);
  };
  const save = async (event: FormEvent) => {
    event.preventDefault();
    if (pending) return;
    const values = { groups, defaultGroupId };
    const parsed = schema.safeParse(values);
    const result = parsed.success ? parsed.data : toCustomerBudgetGroupsPlan(base, values, !props.global);
    if (!result.ok) {
      setError(t(`customerPortal.createDialog.errors.${result.error}`));
      return;
    }
    await run(async () => {
      const response = props.global
        ? await fetchClient.PATCH(globalEndpoint, { body: result.body })
        : await fetchClient.PATCH("/management/v1/customer_organizations/{customer_org_id}/default_budgets", {
            params: { path: { customer_org_id: props.global ? "" : props.organization.customer_org_id } },
            body: result.body,
          });
      if (!(await onSaved(response.data))) return;
      setDraftBase(null);
      if (response.data) form.reset(customerBudgetGroupsDefaults(response.data));
      toast.success(t("customerPortal.hierarchy.saved"));
    });
  };
  const reload = async () => {
    await run(async () => {
      const response = props.global
        ? await fetchClient.GET(globalEndpoint)
        : await fetchClient.GET("/management/v1/customer_organizations/{customer_org_id}", {
            params: { path: { customer_org_id: props.global ? "" : props.organization.customer_org_id } },
          });
      if (!(await onSaved(response.data))) return;
      setDraftBase(null);
      if (response.data) form.reset(customerBudgetGroupsDefaults(response.data));
      setError(null);
    });
  };
  return (
    <form onSubmit={save} aria-label={t("customerPortal.budgetGroups.title")} className="w-full space-y-5">
      <fieldset disabled={pending} className="min-w-0">
        <CustomerBudgetGroupsEditor
          memberGroups={!props.global}
          scope={props.global ? props.scope : undefined}
          groups={groups}
          defaultGroupId={defaultGroupId}
          disabled={pending}
          onChange={changeGroups}
        />
      </fieldset>
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      <div className="flex justify-end gap-2 border-t pt-4">
        {draftBase && (
          <Button type="button" variant="outline" disabled={pending} onClick={() => void reload()}>
            {t("customerPortal.budgetGroups.discard")}
          </Button>
        )}
        <Button type="submit" disabled={pending || !draftBase || unchanged}>
          {t("customerPortal.hierarchy.save")}
        </Button>
      </div>
    </form>
  );
}
