import { useTranslation } from "react-i18next";
import { useState, type FormEvent } from "react";
import { useController, type UseFormReturn } from "react-hook-form";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { DataplanesQuery } from "@/contexts/ControlPlaneContext";
import { codeSamples } from "@/i18n/untranslated/codeSamples";
import { useZodForm } from "@/lib/forms/useZodForm";
import {
  hasDataplane,
  hasScope,
  type ControlPlaneApi,
  type ControlPlaneDataplane,
  type ControlPlanePrincipal,
} from "@/lib/http/controlPlane";
import { mapControlPlaneDataplaneInput } from "./control-plane-dataplane-form/mapper";
import {
  controlPlaneDataplaneSchema,
  defaultDataplaneFormValues,
  type ControlPlaneDataplaneFormValues,
} from "./control-plane-dataplane-form/schema";
import { mapControlPlaneRoleInput } from "./control-plane-role-form/mapper";
import {
  controlPlaneRoleSchema,
  defaultRoleFormValues,
  type ControlPlaneRoleFormValues,
} from "./control-plane-role-form/schema";
import { ControlPlaneSectionHeader, ErrorNotice, ResultsTable, ScopedButton } from "./ControlPlaneShared";

type Role = Awaited<ReturnType<ControlPlaneApi["roles"]>>["items"][number];
type Section = "dataplanes" | "roles" | "audit";
type Editor = { action: "create" } | { action: "edit" | "delete"; resource: ControlPlaneDataplane | Role };

function DataplaneFields({
  plane,
  form,
}: {
  plane?: ControlPlaneDataplane;
  form: UseFormReturn<ControlPlaneDataplaneFormValues>;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const { field: serviceTokenField } = useController({ control: form.control, name: "useServiceToken" });
  const { field: oidcField } = useController({ control: form.control, name: "useOidc" });
  const serviceToken = serviceTokenField.value;
  const oidc = oidcField.value;
  const handleServiceTokenChange = (checked: boolean) => {
    serviceTokenField.onChange(checked);
    if (!checked) form.setValue("serviceToken", "");
  };
  const handleOidcChange = (checked: boolean) => {
    oidcField.onChange(checked);
    if (!checked) {
      form.setValue("tokenEndpoint", "");
      form.setValue("clientId", "");
      form.setValue("clientSecret", "");
      form.setValue("audience", "");
      form.setValue("scope", "");
      form.setValue("profile", "rfc8693");
    }
  };
  return (
    <>
      <label>
        {t("dataplaneId")}
        <Input {...form.register("id")} defaultValue={plane?.id} readOnly={!!plane} required />
      </label>
      <label>
        {t("name")}
        <Input {...form.register("name")} defaultValue={plane?.name ?? undefined} />
      </label>
      <label>
        {codeSamples.controlPlane.url}
        <Input {...form.register("url")} defaultValue={plane?.url} type="url" required />
      </label>
      <label className="flex gap-2">
        <input type="checkbox" {...form.register("http")} /> {t("allowInsecureHttp")}
      </label>
      {plane && <p>{t("savingReplacesAllCredentialSettingsReenterCredentialsYouWantToRetain")}</p>}
      <label className="flex gap-2">
        <input
          type="checkbox"
          checked={serviceToken}
          onChange={(event) => handleServiceTokenChange(event.target.checked)}
        />{" "}
        {t("serviceToken")}
      </label>
      {serviceToken && (
        <label>
          {t("serviceTokenValue")}
          <Input {...form.register("serviceToken")} type="password" autoComplete="new-password" required />
        </label>
      )}
      <label className="flex gap-2">
        <input type="checkbox" checked={oidc} onChange={(event) => handleOidcChange(event.target.checked)} />{" "}
        {t("oidcTokenExchange")}
      </label>
      {oidc && (
        <>
          <label>
            {t("tokenEndpoint")}
            <Input {...form.register("tokenEndpoint")} type="url" required />
          </label>
          <label>
            {t("clientId")}
            <Input {...form.register("clientId")} required />
          </label>
          <label>
            {t("clientSecret")}
            <Input {...form.register("clientSecret")} type="password" autoComplete="new-password" required />
          </label>
          <label>
            {t("audience")}
            <Input {...form.register("audience")} />
          </label>
          <label>
            {t("scope")}
            <Input {...form.register("scope")} />
          </label>
          <label className="grid gap-1">
            {t("profile")}
            <select className="rounded border bg-background px-3 py-2" {...form.register("profile")}>
              <option value="rfc8693">{codeSamples.controlPlane.rfc8693}</option>
              <option value="jwt_bearer_obo">{codeSamples.controlPlane.jwtBearerObo}</option>
            </select>
          </label>
        </>
      )}
    </>
  );
}

function RoleFields({ role, id, form }: { role?: Role; id?: string; form: UseFormReturn<ControlPlaneRoleFormValues> }) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const { field: confirmReplace } = useController({ control: form.control, name: "confirmReplace" });
  const inherited = Boolean(role?.inherits.length);
  return (
    <>
      <label>
        {t("roleName")}
        <Input {...form.register("id")} defaultValue={id} readOnly={!!id} required />
      </label>
      {inherited && <p>{t("replaceInheritedRole", { scopes: role?.scopes.join(", ") || t("none") })}</p>}
      <label>
        {t("directScopesCommaSeparated")}
        <Input {...form.register("scopes")} defaultValue={inherited ? "" : role?.scopes.join(", ")} />
      </label>
      <label>
        {t("inheritedRolesCommaSeparated")}
        <Input {...form.register("inherits")} defaultValue={role?.inherits.join(", ")} />
      </label>
      {inherited && (
        <label className="flex gap-2">
          <input
            required
            type="checkbox"
            checked={confirmReplace.value}
            onChange={(event) => confirmReplace.onChange(event.target.checked)}
          />{" "}
          {t("replaceTheExistingDirectScopesWithTheValuesEnteredAbove")}
        </label>
      )}
    </>
  );
}

function RegistryEditorForm({
  editor,
  section,
  id,
  label,
  pending,
  writeBlocked,
  onCancel,
  onSubmitDataplane,
  onSubmitRole,
  onSubmitDelete,
}: {
  editor: Editor;
  section: Exclude<Section, "audit">;
  id?: string;
  label: string;
  pending: boolean;
  writeBlocked?: string;
  onCancel: () => void;
  onSubmitDataplane: (values: ControlPlaneDataplaneFormValues) => void;
  onSubmitRole: (values: ControlPlaneRoleFormValues) => void;
  onSubmitDelete: () => void;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const resource = "resource" in editor ? editor.resource : undefined;
  const plane = resource && "id" in resource ? resource : undefined;
  const role = resource && "scopes" in resource ? resource : undefined;
  const dataplaneForm = useZodForm(controlPlaneDataplaneSchema, {
    defaultValues: defaultDataplaneFormValues(plane),
  });
  const roleForm = useZodForm(controlPlaneRoleSchema, {
    defaultValues: defaultRoleFormValues(role, id),
  });

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (editor.action === "delete") {
      onSubmitDelete();
    } else if (section === "dataplanes") {
      onSubmitDataplane(dataplaneForm.getValues());
    } else {
      onSubmitRole(roleForm.getValues());
    }
  };

  const renderFields = () => {
    if (editor.action === "delete") return <p>{t("confirmDeleteResource", { id })}</p>;
    if (section === "dataplanes") return <DataplaneFields plane={plane} form={dataplaneForm} />;
    return <RoleFields role={role} id={id} form={roleForm} />;
  };

  return (
    <form className="grid max-w-lg gap-3 rounded border p-4" onSubmit={handleSubmit}>
      <h3 className="font-semibold">{t(`${editor.action}Resource`, { label })}</h3>
      <fieldset disabled={pending} className="grid gap-3">
        {renderFields()}
      </fieldset>
      <div className="flex gap-2">
        <ScopedButton reason={writeBlocked} type="submit" disabled={pending}>
          {editor.action === "delete" ? t("confirmDelete") : t("save")}
        </ScopedButton>
        <Button type="button" onClick={onCancel} variant="outline" disabled={pending}>
          {t("cancel")}
        </Button>
      </div>
    </form>
  );
}

function RegistryTable({
  items,
  section,
  actions,
  onRefresh,
  isFetching,
}: {
  items: readonly (ControlPlaneDataplane | Role)[];
  section: Exclude<Section, "audit">;
  actions: (item: ControlPlaneDataplane | Role) => React.ReactNode;
  onRefresh: () => void;
  isFetching: boolean;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const columns =
    section === "dataplanes"
      ? [codeSamples.controlPlane.id, t("name"), codeSamples.controlPlane.url, t("credentials")]
      : [t("name"), t("effectiveScopes"), t("inheritedRoles")];
  const rows = items.map((item) => {
    const values =
      "id" in item
        ? [item.id, item.name, item.url, item.credentials.join(", ")]
        : [item.name, item.scopes.join(", "), item.inherits.join(", ")];
    return [...values, item.source === "config" ? t("configReadonly") : t("runtime"), actions(item)];
  });
  const rowKeys = items.map((item) => ("id" in item ? item.id : item.name));
  return (
    <ResultsTable
      columns={[...columns, t("source"), t("actions")]}
      rows={rows}
      rowKeys={rowKeys}
      onRefresh={onRefresh}
      isFetching={isFetching}
    />
  );
}

function Registry({
  api,
  planes,
  principal,
  section,
}: {
  api: ControlPlaneApi;
  planes: DataplanesQuery;
  principal: ControlPlanePrincipal;
  section: Exclude<Section, "audit">;
}) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const client = useQueryClient();
  const [editor, setEditor] = useState<Editor>();
  const [error, setError] = useState<unknown>();
  const [pending, setPending] = useState(false);
  const roles = useQuery({ queryKey: ["control-plane", "roles"], queryFn: api.roles, enabled: section === "roles" });
  const scope = section === "dataplanes" ? "dataplanes:write" : "roles:write";
  const reason = hasScope(principal, scope) ? undefined : t("requiresScope", { scope });
  const writeBlocked = reason ?? (principal.dataplanes !== null ? t("requiresFleetWide") : undefined);
  const resource = editor && "resource" in editor ? editor.resource : undefined;
  const label = section === "dataplanes" ? t("dataplaneResource") : t("roleResource");
  const result = section === "dataplanes" ? planes : roles;
  const items = result.data?.items.filter((item) => !("id" in item) || hasDataplane(principal, item.id));
  const id = resource && ("id" in resource ? resource.id : resource.name);
  const open = (value: Editor) => {
    setError(undefined);
    setEditor(value);
  };
  async function runSubmit(identifier: string, actionFn: () => Promise<unknown>) {
    if (writeBlocked || pending || !editor) return;
    setPending(true);
    setError(undefined);
    try {
      if (editor.action === "create" && items?.some((item) => ("id" in item ? item.id : item.name) === identifier)) {
        throw new Error(t("idExists"));
      }
      await actionFn();
      setEditor(undefined);
      await Promise.all([client.invalidateQueries(), section === "dataplanes" ? planes.refetch() : undefined]);
    } catch (error) {
      setError(error);
    } finally {
      setPending(false);
    }
  }
  function actions(item: ControlPlaneDataplane | Role) {
    const disabled = item.source === "config" ? t("managedByConfig") : writeBlocked;
    return (
      <div className="flex gap-2">
        <ScopedButton
          variant="outline"
          reason={disabled}
          disabled={pending}
          onClick={() => open({ action: "edit", resource: item })}
        >
          {t("edit")}
        </ScopedButton>
        <ScopedButton
          variant="outline"
          reason={disabled}
          disabled={pending}
          onClick={() => open({ action: "delete", resource: item })}
        >
          {t("delete")}
        </ScopedButton>
      </div>
    );
  }
  return (
    <>
      <ControlPlaneSectionHeader
        section={section}
        action={
          <ScopedButton
            reason={writeBlocked ?? (!result.data ? t("loadTheRegistryBeforeCreatingAnEntry") : undefined)}
            disabled={pending}
            onClick={() => open({ action: "create" })}
          >
            <Plus /> {t("createResource", { label })}
          </ScopedButton>
        }
      />
      <ErrorNotice error={result.error} />
      <ErrorNotice error={error} />
      {result.isPending && <p role="status">{t("loadingRegistry", { label })}</p>}
      {editor && (
        <RegistryEditorForm
          key={`${editor.action}:${id ?? ""}`}
          editor={editor}
          section={section}
          id={id}
          label={label}
          pending={pending}
          writeBlocked={writeBlocked}
          onCancel={() => setEditor(undefined)}
          onSubmitDataplane={(values) => {
            const identifier = id ?? values.id.trim();
            void runSubmit(identifier, () => api.saveDataplane(identifier, mapControlPlaneDataplaneInput(values)));
          }}
          onSubmitRole={(values) => {
            const identifier = id ?? values.id.trim();
            void runSubmit(identifier, () => api.saveRole(identifier, mapControlPlaneRoleInput(values)));
          }}
          onSubmitDelete={() => {
            const identifier = id ?? "";
            void runSubmit(identifier, () =>
              section === "dataplanes" ? api.deleteDataplane(identifier) : api.deleteRole(identifier),
            );
          }}
        />
      )}
      {items && (
        <RegistryTable
          items={items}
          section={section}
          actions={actions}
          onRefresh={() => void result.refetch()}
          isFetching={result.isFetching}
        />
      )}
    </>
  );
}

function Audit({ api }: { api: ControlPlaneApi }) {
  const { t } = useTranslation("translation", { keyPrefix: "controlPlane" });
  const result = useQuery({ queryKey: ["control-plane", "audit"], queryFn: () => api.audit() });
  return (
    <>
      <ControlPlaneSectionHeader section="audit" />
      <ErrorNotice error={result.error} />
      {result.isPending && <p role="status">{t("loadingAuditLog")}</p>}
      {result.data && (
        <ResultsTable
          onRefresh={() => void result.refetch()}
          isFetching={result.isFetching}
          columns={[t("time"), t("actor"), t("dataplane"), t("action"), t("decision"), t("status"), t("detail")]}
          rows={result.data.items.map((event) => [
            event.at,
            event.actor,
            event.dataplane_id,
            `${event.method} ${event.path}`,
            event.decision,
            event.status,
            event.detail,
          ])}
        />
      )}
    </>
  );
}

export function ControlPlaneAdmin({
  api,
  planes,
  principal,
  section,
}: {
  api: ControlPlaneApi;
  planes: DataplanesQuery;
  principal: ControlPlanePrincipal;
  section: Section;
}) {
  if (section === "audit") return <Audit api={api} />;
  return <Registry api={api} principal={principal} planes={planes} section={section} />;
}
