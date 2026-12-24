import { describe, expect, it } from "vitest";

import type { Organization } from "@/components/networking";

import { buildOrgPatch, orgToForm } from "./mapper";

const org: Organization = {
  organization_id: "org-1",
  organization_alias: "acme",
  budget_id: "budget-1",
  metadata: { cost_center: "eng" },
  models: ["gpt-5.2"],
  spend: 0,
  model_spend: {},
  created_at: "2026-01-01T00:00:00Z",
  created_by: "admin",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "admin",
  litellm_budget_table: { max_budget: 100.5, budget_duration: "30d", tpm_limit: 1000, rpm_limit: 50 },
  teams: null,
  users: null,
  members: null,
  object_permission: {
    object_permission_id: "op-1",
    mcp_servers: ["srv-1"],
    mcp_access_groups: ["group-1"],
    mcp_toolsets: ["ts-1"],
    vector_stores: ["vs-1"],
  },
};

describe("orgToForm", () => {
  it("maps the server row onto widget-space strings and arrays", () => {
    expect(orgToForm(org)).toEqual({
      organization_alias: "acme",
      models: ["gpt-5.2"],
      max_budget: "100.5",
      budget_duration: "30d",
      tpm_limit: "1000",
      rpm_limit: "50",
      vector_stores: ["vs-1"],
      mcp: { servers: ["srv-1"], accessGroups: ["group-1"], toolsets: ["ts-1"] },
      metadata: JSON.stringify({ cost_center: "eng" }, null, 2),
    });
  });

  it("maps missing budget values and permissions to empty widget state", () => {
    const bare: Organization = {
      ...org,
      metadata: {},
      litellm_budget_table: { max_budget: null, budget_duration: null, tpm_limit: null, rpm_limit: null },
      object_permission: undefined,
    };

    expect(orgToForm(bare)).toEqual({
      organization_alias: "acme",
      models: ["gpt-5.2"],
      max_budget: "",
      budget_duration: "",
      tpm_limit: "",
      rpm_limit: "",
      vector_stores: [],
      mcp: { servers: [], accessGroups: [], toolsets: [] },
      metadata: "",
    });
  });
});

describe("buildOrgPatch", () => {
  it("returns an empty patch when nothing is dirty", () => {
    expect(buildOrgPatch({})).toEqual({});
  });

  it("sends only the dirty scalar and converts it to a number", () => {
    expect(buildOrgPatch({ tpm_limit: "2000" })).toEqual({ tpm_limit: 2000 });
  });

  it("clears scalars with null when the widget is emptied", () => {
    expect(buildOrgPatch({ max_budget: "", tpm_limit: "", budget_duration: "" })).toEqual({
      max_budget: null,
      tpm_limit: null,
      budget_duration: null,
    });
  });

  it("keeps an empty models list as [] rather than dropping or nulling it", () => {
    expect(buildOrgPatch({ models: [] })).toEqual({ models: [] });
  });

  it("clears metadata with null and parses non-empty metadata JSON", () => {
    expect(buildOrgPatch({ metadata: "" })).toEqual({ metadata: null });
    expect(buildOrgPatch({ metadata: '{"a": 1}' })).toEqual({ metadata: { a: 1 } });
  });

  it("builds object_permission from vector stores alone without touching mcp keys", () => {
    expect(buildOrgPatch({ vector_stores: [] })).toEqual({ object_permission: { vector_stores: [] } });
  });

  it("builds object_permission from mcp alone, keeping empty arrays as clears", () => {
    expect(buildOrgPatch({ mcp: { servers: [], accessGroups: [], toolsets: ["ts-2"] } })).toEqual({
      object_permission: { mcp_servers: [], mcp_access_groups: [], mcp_toolsets: ["ts-2"] },
    });
  });

  it("omits object_permission entirely when neither permission field is dirty", () => {
    expect(buildOrgPatch({ organization_alias: "acme-2" })).toEqual({ organization_alias: "acme-2" });
  });

  describe("with logging stored on the organization", () => {
    const s3 = { callback_name: "s3_v2", callback_type: "success", callback_vars: { s3_bucket_name: "org-logs" } };

    it("leaves logging out of the metadata box and keeps it when the box is edited or emptied", () => {
      const stored = { cost_center: "eng", logging: [s3] };

      expect(JSON.parse(orgToForm({ ...org, metadata: stored }).metadata)).toEqual({ cost_center: "eng" });
      expect(orgToForm({ ...org, metadata: { logging: [s3] } }).metadata).toBe("");
      expect(buildOrgPatch({ metadata: '{"cost_center": "ops"}' }, stored)).toEqual({
        metadata: { cost_center: "ops", logging: [s3] },
      });
      expect(buildOrgPatch({ metadata: "" }, stored)).toEqual({ metadata: { logging: [s3] } });
    });

    it.each([
      ["another integration", [{ callback_name: "langfuse", callback_type: null, callback_vars: { n: 1 } }]],
      ["an object", { retention: "30d" }],
      ["text", "kept elsewhere"],
      ["an empty list", []],
      ["null", null],
    ])("sends stored logging that is not an S3 bucket back exactly as it was: %s", (_name, logging) => {
      expect(buildOrgPatch({ metadata: '{"cost_center": "ops"}' }, { cost_center: "eng", logging })).toStrictEqual({
        metadata: { cost_center: "ops", logging },
      });
    });

    it("leaves metadata out of a patch that does not edit it", () => {
      expect(buildOrgPatch({ tpm_limit: "5" }, { logging: [s3] })).toEqual({ tpm_limit: 5 });
    });
  });
});
