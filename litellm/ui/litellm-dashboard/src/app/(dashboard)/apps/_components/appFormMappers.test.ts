import { describe, expect, it } from "vitest";
import {
  defaultPatch,
  defaultValue,
  memberDefaultBody,
  memberDefaultDraft,
  pruneSavedDefaultDrafts,
  sameDefault,
} from "./appBudgetDefaultsMapper";
import { appDefinitionTypeBody, appDefinitionWithoutAppBody } from "./appDefinitionMapper";
import type { App, AppMember, AppOrganization } from "./appForms";
import { appGroupBudgetBody, appGroupBudgetDraft } from "./appGroupBudgetMapper";
import { appResourceBody, appSettingsBody, appSettingsDraft, createAppSettingsBody } from "./appSettingsMapper";
import { granteeAppsWrite } from "./internalAccessMapper";
import { memberAppBody, memberAppDraft } from "./memberAppMapper";
import { organizationAppBody, organizationAppDraft } from "./organizationAppMapper";

const resource = { resource_id: "team-chat", resource_type: "team" } as const;

describe("app form request payloads", () => {
  it.each([
    ["team", { team_id: "grantee" }],
    ["user", { user_id: "grantee" }],
    ["organization", { organization_id: "grantee" }],
  ] as const)("sends an empty app list to clear grants for a %s", (kind, grantee) => {
    expect(granteeAppsWrite(kind, "grantee", []).body).toStrictEqual({
      ...grantee,
      object_permission: { apps: [] },
    });
  });

  it("keeps the stored app definition when changing only customer creation", () => {
    expect(appDefinitionWithoutAppBody(false, undefined)).toStrictEqual({
      resource_type: null,
      auto_create_customers_without_app: false,
    });
    expect(
      appDefinitionTypeBody("project", { resource_type: "team", auto_create_customers_without_app: false }),
    ).toStrictEqual({ resource_type: "project", auto_create_customers_without_app: false });
  });

  it("registers an app with its resource and the entered settings", () => {
    const draft = { ...appSettingsDraft(undefined, []), surcharge: "12.5", autoCreate: false };
    const parsed = appSettingsBody(draft);
    if (!parsed.ok) throw new Error(parsed.error);

    const expected = {
      budget_id: null,
      auto_create_customers: false,
      customer_margin: 0.125,
      resource_id: "team-chat",
      resource_type: "team",
    };
    expect(createAppSettingsBody(parsed.value, resource)).toStrictEqual(expected);
  });

  it("omits unchanged app group membership but sends null to clear it", () => {
    const app: App = {
      ...resource,
      app_id: "app-chat",
      alias: "Chat",
      app_group_id: "group-chat",
      auto_create_customers: true,
      created_at: "2026-01-01T00:00:00Z",
      created_by: "admin",
      spend: 0,
      updated_at: "2026-01-01T00:00:00Z",
      updated_by: "admin",
    };
    const draft = appSettingsDraft(app, []);
    const retained = { budget_id: null, auto_create_customers: true, customer_margin: null };

    expect(appSettingsBody(draft, app)).toStrictEqual({ ok: true, value: retained });
    expect(appSettingsBody({ ...draft, appGroupId: null }, app)).toStrictEqual({
      ok: true,
      value: { ...retained, app_group_id: null },
    });
    expect(appSettingsBody({ ...draft, surcharge: "-1" }, app)).toStrictEqual({
      ok: false,
      error: "apps.surchargeInvalid",
    });
  });

  it("registers only the resource before assigning its organization budget", () => {
    expect(appResourceBody(resource)).toStrictEqual({ resource_id: "team-chat", resource_type: "team" });
    const draft = { ...organizationAppDraft(null, null), source: "profile:standard" };
    expect(organizationAppBody(draft, null, null)).toStrictEqual({
      ok: true,
      value: { budget_id: "standard" },
    });
  });

  it("clears a legacy organization override but omits a temporary override when restoring inheritance", () => {
    const row: AppOrganization = {
      app_id: "app-chat",
      customer_org_id: "org-chat",
      budget_override: { max_budget: 10 },
      spend: 0,
    };
    const draft = organizationAppDraft(null, null);
    expect(organizationAppBody(draft, null, row)).toStrictEqual({
      ok: true,
      value: { budget_id: null, budget_override: null },
    });
    expect(
      organizationAppBody(draft, null, { ...row, budget_override_expires_at: "2027-01-01T00:00:00Z" }),
    ).toStrictEqual({ ok: true, value: { budget_id: null } });
  });

  it("clears a member's permanent budget without changing their temporary override", () => {
    const row: AppMember = {
      app_id: "app-chat",
      customer_member_id: "member-chat",
      budget: { max_budget: 10 },
      budget_override: { max_budget: 20 },
      budget_override_expires_at: "2027-01-01T00:00:00Z",
      budget_source: "member_override",
      spend: 0,
    };
    const draft = { ...memberAppDraft(row, row.budget ?? null), budgetEnabled: false };
    expect(memberAppBody(draft, row.budget ?? null, row)).toStrictEqual({ ok: true, value: { budget: null } });
  });

  it("maps app budget default patches for organization profiles, member profiles, and custom member budgets", () => {
    const app: App = {
      ...resource,
      app_id: "app-chat",
      alias: "Chat",
      auto_create_customers: true,
      default_tier_budget_id: "tier-std",
      default_customer_member_budget: { max_budget: 25, budget_duration: "30d" },
      created_at: "2026-01-01T00:00:00Z",
      created_by: "admin",
      spend: 0,
      updated_at: "2026-01-01T00:00:00Z",
      updated_by: "admin",
    };
    const orgVal = defaultValue(app, "organization", [{ budget_id: "tier-std" }]);
    expect(orgVal).toStrictEqual({ source: "profile:tier-std", budget: null });
    expect(
      defaultPatch({ appId: app.app_id, value: { source: "inherit", budget: null }, saved: orgVal }, "organization"),
    ).toStrictEqual({ default_tier_budget_id: null });

    const memberVal = defaultValue(app, "member", [{ budget_id: "mem-std" }]);
    expect(memberVal).toStrictEqual({ source: "custom", budget: { max_budget: 25, budget_duration: "30d" } });
    expect(sameDefault(memberVal, { source: "custom", budget: { max_budget: 25, budget_duration: "30d" } })).toBe(true);
    expect(
      defaultPatch(
        {
          appId: app.app_id,
          value: { source: "custom", budget: { max_budget: 50, budget_duration: "30d" } },
          saved: memberVal,
        },
        "member",
      ),
    ).toStrictEqual({ default_customer_member_budget: { max_budget: 50, budget_duration: "30d" } });
    expect(
      defaultPatch(
        { appId: app.app_id, value: { source: "profile:mem-std", budget: null }, saved: memberVal },
        "member",
      ),
    ).toStrictEqual({ default_customer_member_budget_id: "mem-std" });

    const memberDraft = { ...memberDefaultDraft(app.default_customer_member_budget ?? null), maxBudget: "-5" };
    expect(memberDefaultBody(memberDraft, app.default_customer_member_budget ?? null)).toMatchObject({ ok: false });

    const cleanDraft = { appId: app.app_id, value: orgVal, saved: orgVal };
    const rows = [{ resource: { ...resource, alias: "Chat", app_id: app.app_id }, app }];
    expect(
      pruneSavedDefaultDrafts({ [resource.resource_id]: cleanDraft }, rows, (a) =>
        defaultValue(a, "organization", [{ budget_id: "tier-std" }]),
      ),
    ).toStrictEqual({});
  });

  it("validates and maps app group and customer organization budget payloads", () => {
    const appResource = { ...resource, alias: "Chat", app_id: "app-chat" };
    const groupDraft = appGroupBudgetDraft({ kind: "group" }, [], []);
    expect(appGroupBudgetBody(groupDraft, { kind: "group" }, [appResource])).toStrictEqual({
      ok: false,
      error: "apps.groups.nameRequired",
    });
    const filledGroupDraft = { ...groupDraft, name: "  Core Suite  ", description: "", appResources: ["team-chat"] };
    expect(appGroupBudgetBody(filledGroupDraft, { kind: "group" }, [appResource])).toStrictEqual({
      ok: true,
      value: {
        name: "Core Suite",
        description: null,
        organization: "",
        selectedApps: [resource],
        selection: { budget_id: null },
      },
    });

    const orgTarget = {
      kind: "organization" as const,
      group: {
        app_group_id: "grp-1",
        name: "Core Suite",
        spend: 0,
        budget_usage: [],
        created_at: "2026-01-01T00:00:00Z",
        created_by: "admin",
        updated_at: "2026-01-01T00:00:00Z",
        updated_by: "admin",
      },
    };
    const orgDraft = appGroupBudgetDraft(orgTarget, [], []);
    expect(appGroupBudgetBody(orgDraft, orgTarget, [])).toStrictEqual({
      ok: false,
      error: "apps.groups.customerRequired",
    });
    expect(
      appGroupBudgetBody({ ...orgDraft, organization: "org-1", budgetSource: "profile:tier-std" }, orgTarget, []),
    ).toStrictEqual({
      ok: true,
      value: {
        name: "Core Suite",
        description: null,
        organization: "org-1",
        selectedApps: [],
        selection: { budget_id: "tier-std" },
      },
    });
  });
});
