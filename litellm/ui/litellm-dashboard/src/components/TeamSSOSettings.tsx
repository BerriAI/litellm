import { Edit, Save } from "lucide-react";
import React, { useEffect, useState } from "react";
import { useController } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { useAccessGroups } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { useOrganizations } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Combobox,
  ComboboxChip,
  ComboboxChips,
  ComboboxChipsInput,
  ComboboxContent,
  ComboboxItem,
  ComboboxList,
  ComboboxValue,
  useComboboxAnchor,
} from "@/components/ui/combobox";
import { InputGroup, InputGroupAddon, InputGroupInput } from "@/components/ui/input-group";
import { Input } from "@/components/ui/input";
import { UiLoadingSpinner } from "@/components/ui/ui-loading-spinner";
import { useZodForm } from "@/lib/forms/useZodForm";

import { getDefaultTeamSettings, updateDefaultTeamSettings, Organization } from "./networking";
import BudgetDurationDropdown, { getBudgetDurationLabel } from "./common_components/budget_duration_dropdown";
import { getModelDisplayName } from "./key_team_helpers/fetch_available_models_team_key";
import { toast } from "@/lib/toast";
import { ModelSelect } from "./ModelSelect/ModelSelect";
import AccessGroupSelector from "./common_components/AccessGroupSelector";
import OrganizationDropdown from "./common_components/OrganizationDropdown";
import { emptyTeamDefaultSettings, teamDefaultSettingsToFields } from "./team_sso_settings_form/mapper";
import { teamDefaultSettingsSchema, type TeamDefaultSettingsFields } from "./team_sso_settings_form/schema";

interface TeamSSOSettingsProps {
  accessToken: string | null;
  userID: string;
  userRole: string;
}

const FALLBACK_PERMISSION_OPTIONS = [
  "/key/generate",
  "/key/update",
  "/key/delete",
  "/key/regenerate",
  "/key/service-account/generate",
  "/key/{key_id}/regenerate",
  "/key/block",
  "/key/unblock",
  "/key/bulk_update",
  "/key/{key_id}/reset_spend",
  "/key/info",
  "/key/list",
  "/key/aliases",
  "/team/daily/activity",
];

interface SettingRowProps {
  label: string;
  description: string;
  isEditing: boolean;
  viewContent: React.ReactNode;
  editContent: React.ReactNode;
}

const SettingRow: React.FC<SettingRowProps> = ({ label, description, isEditing, viewContent, editContent }) => (
  <div className="grid grid-cols-1 gap-3 border-b border-border py-5 last:border-b-0 md:grid-cols-3">
    <div className="pr-6">
      <p className="text-sm font-semibold text-foreground">{label}</p>
      <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{description}</p>
    </div>
    <div className="flex items-center md:col-span-2">
      <div className="w-full">{isEditing ? editContent : viewContent}</div>
    </div>
  </div>
);

const NotSet = () => {
  const { t } = useTranslation();
  return <span className="italic text-muted-foreground">{t("teams.ssoSettings.notSet")}</span>;
};

const renderTags = (values: string[], displayFn?: (v: string) => string) => {
  if (!values || values.length === 0) return <NotSet />;
  return (
    <div className="flex flex-wrap gap-2">
      {values.map((v) => (
        <Badge key={v} variant="secondary">
          {displayFn ? displayFn(v) : v}
        </Badge>
      ))}
    </div>
  );
};

const getOrganizationLabel = (organizationId: string, organizations: Organization[] | undefined): string => {
  const organization = organizations?.find((org) => org.organization_id === organizationId);
  return organization?.organization_alias ? `${organization.organization_alias} (${organizationId})` : organizationId;
};

const TeamSSOSettings: React.FC<TeamSSOSettingsProps> = ({ accessToken }) => {
  const { t } = useTranslation();
  const anchor = useComboboxAnchor();
  const [loading, setLoading] = useState<boolean>(true);
  const [values, setValues] = useState<TeamDefaultSettingsFields>(emptyTeamDefaultSettings);
  const [permissionOptions, setPermissionOptions] = useState<string[]>(FALLBACK_PERMISSION_OPTIONS);
  const [isEditing, setIsEditing] = useState<boolean>(false);
  const form = useZodForm(teamDefaultSettingsSchema, { defaultValues: emptyTeamDefaultSettings });
  const { control } = form;
  const { field: maxBudget } = useController({ control, name: "max_budget" });
  const { field: budgetDuration } = useController({ control, name: "budget_duration" });
  const { field: tpmLimit } = useController({ control, name: "tpm_limit" });
  const { field: rpmLimit } = useController({ control, name: "rpm_limit" });
  const { field: organizationId } = useController({ control, name: "organization_id" });
  const { field: accessGroupIds } = useController({ control, name: "access_group_ids" });
  const { field: models } = useController({ control, name: "models" });
  const { field: teamMemberPermissions } = useController({ control, name: "team_member_permissions" });
  const [saving, setSaving] = useState<boolean>(false);
  const [fetchError, setFetchError] = useState<boolean>(false);
  const { data: organizations, isLoading: isOrganizationsLoading } = useOrganizations();
  const { data: accessGroups } = useAccessGroups();
  const getAccessGroupLabel = (accessGroupId: string): string =>
    accessGroups?.find((group) => group.access_group_id === accessGroupId)?.access_group_name ?? accessGroupId;

  useEffect(() => {
    const fetchSettings = async () => {
      if (!accessToken) {
        setLoading(false);
        return;
      }

      try {
        const data = await getDefaultTeamSettings(accessToken);
        const fetched = teamDefaultSettingsToFields(data.values);
        setValues(fetched);
        const acceptedPermissions = data.field_schema?.properties?.team_member_permissions?.items?.enum;
        setPermissionOptions(acceptedPermissions?.length ? acceptedPermissions : FALLBACK_PERMISSION_OPTIONS);
        form.reset(fetched);
      } catch (error) {
        console.error("Error fetching team SSO settings:", error);
        setFetchError(true);
        toast.fromError(t("teams.ssoSettings.toasts.fetchFailed"));
      } finally {
        setLoading(false);
      }
    };

    fetchSettings();
  }, [accessToken, t, form]);

  const handleSave = async () => {
    if (!accessToken) return;

    setSaving(true);
    try {
      const updatedSettings = await updateDefaultTeamSettings(accessToken, form.getValues());
      const newValues = teamDefaultSettingsToFields(updatedSettings.settings);
      setValues(newValues);
      form.reset(newValues);
      setIsEditing(false);
      toast.success(t("teams.ssoSettings.toasts.updated"));
    } catch (error) {
      console.error("Error updating team settings:", error);
      toast.fromError(t("teams.ssoSettings.toasts.updateFailed"));
    } finally {
      setSaving(false);
    }
  };

  const handleCancel = () => {
    setIsEditing(false);
    form.reset(values);
  };

  if (loading) {
    return (
      <div className="flex h-64 items-center justify-center" aria-busy="true">
        <UiLoadingSpinner aria-label={t("teams.ssoSettings.loading")} />
      </div>
    );
  }

  if (fetchError) {
    return (
      <Card>
        <CardContent>
          <p>{t("teams.ssoSettings.noAccess")}</p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="gap-0">
      <CardHeader className="gap-4 border-b border-border pb-6">
        <div>
          <CardTitle>
            <h3 className="text-lg font-semibold text-foreground">{t("teams.ssoSettings.title")}</h3>
          </CardTitle>
          <CardDescription className="mt-1">{t("teams.ssoSettings.description")}</CardDescription>
        </div>
        <CardAction>
          {isEditing ? (
            <div className="flex gap-3">
              <Button type="button" variant="outline" onClick={handleCancel} disabled={saving}>
                {t("teams.ssoSettings.actions.cancel")}
              </Button>
              <Button type="button" onClick={handleSave} disabled={saving}>
                {saving ? (
                  <UiLoadingSpinner className="size-4" aria-hidden="true" />
                ) : (
                  <Save data-icon="inline-start" />
                )}
                {t("teams.ssoSettings.actions.save")}
              </Button>
            </div>
          ) : (
            <Button type="button" variant="outline" onClick={() => setIsEditing(true)}>
              <Edit data-icon="inline-start" />
              {t("teams.ssoSettings.actions.edit")}
            </Button>
          )}
        </CardAction>
      </CardHeader>

      <CardContent className="pt-8">
        <section className="mb-8">
          <h4 className="mb-2 text-xs font-bold tracking-wider text-muted-foreground uppercase">
            {t("teams.ssoSettings.sections.budget")}
          </h4>
          <div className="border-t border-border">
            <SettingRow
              label={t("teams.ssoSettings.fields.maxBudget.label")}
              description={t("teams.ssoSettings.fields.maxBudget.description")}
              isEditing={isEditing}
              viewContent={
                values.max_budget != null ? <span>${Number(values.max_budget).toLocaleString()}</span> : <NotSet />
              }
              editContent={
                <InputGroup className="max-w-80">
                  <InputGroupAddon>$</InputGroupAddon>
                  <InputGroupInput
                    type="number"
                    step="any"
                    min={0}
                    value={maxBudget.value ?? ""}
                    onChange={(event) =>
                      maxBudget.onChange(event.target.value === "" ? null : Number(event.target.value))
                    }
                    placeholder={t("teams.ssoSettings.notSet")}
                    aria-label={t("teams.ssoSettings.fields.maxBudget.label")}
                  />
                </InputGroup>
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.budgetDuration.label")}
              description={t("teams.ssoSettings.fields.budgetDuration.description")}
              isEditing={isEditing}
              viewContent={
                values.budget_duration ? <span>{getBudgetDurationLabel(values.budget_duration)}</span> : <NotSet />
              }
              editContent={
                <BudgetDurationDropdown
                  value={budgetDuration.value || null}
                  onChange={(v) => budgetDuration.onChange(v ?? null)}
                  className="max-w-80"
                />
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.tpmLimit.label")}
              description={t("teams.ssoSettings.fields.tpmLimit.description")}
              isEditing={isEditing}
              viewContent={values.tpm_limit != null ? <span>{values.tpm_limit.toLocaleString()}</span> : <NotSet />}
              editContent={
                <Input
                  className="max-w-80"
                  type="number"
                  step={1}
                  value={tpmLimit.value ?? ""}
                  onChange={(event) => tpmLimit.onChange(event.target.value === "" ? null : Number(event.target.value))}
                  placeholder={t("teams.ssoSettings.notSet")}
                  min={0}
                  aria-label={t("teams.ssoSettings.fields.tpmLimit.label")}
                />
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.rpmLimit.label")}
              description={t("teams.ssoSettings.fields.rpmLimit.description")}
              isEditing={isEditing}
              viewContent={values.rpm_limit != null ? <span>{values.rpm_limit.toLocaleString()}</span> : <NotSet />}
              editContent={
                <Input
                  className="max-w-80"
                  type="number"
                  step={1}
                  value={rpmLimit.value ?? ""}
                  onChange={(event) => rpmLimit.onChange(event.target.value === "" ? null : Number(event.target.value))}
                  placeholder={t("teams.ssoSettings.notSet")}
                  min={0}
                  aria-label={t("teams.ssoSettings.fields.rpmLimit.label")}
                />
              }
            />
          </div>
        </section>

        <section>
          <h4 className="mb-2 text-xs font-bold tracking-wider text-muted-foreground uppercase">
            {t("teams.ssoSettings.sections.access")}
          </h4>
          <div className="border-t border-border">
            <SettingRow
              label={t("teams.ssoSettings.fields.organization.label")}
              description={t("teams.ssoSettings.fields.organization.description")}
              isEditing={isEditing}
              viewContent={
                values.organization_id ? (
                  <span>{getOrganizationLabel(values.organization_id, organizations)}</span>
                ) : (
                  <NotSet />
                )
              }
              editContent={
                <div className="max-w-80 *:w-full">
                  <OrganizationDropdown
                    organizations={organizations}
                    loading={isOrganizationsLoading}
                    value={organizationId.value ?? undefined}
                    onChange={(id) => organizationId.onChange(id || null)}
                    placeholder={t("teams.ssoSettings.fields.organization.placeholder")}
                  />
                </div>
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.accessGroups.label")}
              description={t("teams.ssoSettings.fields.accessGroups.description")}
              isEditing={isEditing}
              viewContent={renderTags(values.access_group_ids, getAccessGroupLabel)}
              editContent={
                <div className="*:w-full">
                  <AccessGroupSelector
                    value={accessGroupIds.value || []}
                    onChange={accessGroupIds.onChange}
                    placeholder={t("teams.ssoSettings.fields.accessGroups.placeholder")}
                  />
                </div>
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.models.label")}
              description={t("teams.ssoSettings.fields.models.description")}
              isEditing={isEditing}
              viewContent={renderTags(values.models, getModelDisplayName)}
              editContent={
                <div className="*:w-full">
                  <ModelSelect
                    value={models.value || []}
                    onChange={models.onChange}
                    context="global"
                    options={{ includeSpecialOptions: true }}
                  />
                </div>
              }
            />

            <SettingRow
              label={t("teams.ssoSettings.fields.permissions.label")}
              description={t("teams.ssoSettings.fields.permissions.description")}
              isEditing={isEditing}
              viewContent={renderTags(values.team_member_permissions)}
              editContent={
                <Combobox
                  multiple
                  items={permissionOptions}
                  value={teamMemberPermissions.value || []}
                  onValueChange={(permissions: string[]) => teamMemberPermissions.onChange(permissions)}
                >
                  <ComboboxChips render={<div ref={anchor} />}>
                    <ComboboxValue>
                      {(permissions: string[]) =>
                        permissions.map((permission) => (
                          <ComboboxChip key={permission} aria-label={permission}>
                            {permission}
                          </ComboboxChip>
                        ))
                      }
                    </ComboboxValue>
                    <ComboboxChipsInput
                      placeholder={t("teams.ssoSettings.fields.permissions.placeholder")}
                      aria-label={t("teams.ssoSettings.fields.permissions.label")}
                    />
                  </ComboboxChips>
                  <ComboboxContent anchor={anchor}>
                    <ComboboxList>
                      {(permission: string) => (
                        <ComboboxItem key={permission} value={permission}>
                          {permission}
                        </ComboboxItem>
                      )}
                    </ComboboxList>
                  </ComboboxContent>
                </Combobox>
              }
            />
          </div>
        </section>
      </CardContent>
    </Card>
  );
};

export default TeamSSOSettings;
