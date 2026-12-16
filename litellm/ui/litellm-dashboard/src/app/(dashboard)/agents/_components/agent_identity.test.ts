import { describe, expect, it } from "vitest";
import {
  buildIdentityParams,
  entraTenantFromIssuer,
  parseIdentityForForm,
  readAgentIdentity,
  withAgentIdentity,
} from "./agent_identity";

const identity = {
  provider: "microsoft_entra",
  tenant_id: "11111111-1111-4111-8111-111111111111",
  client_id: "22222222-2222-4222-8222-222222222222",
  service_principal_id: "33333333-3333-4333-8333-333333333333",
  required_roles: ["Agent.Invoke"],
  required_scopes: ["user_impersonation"],
} satisfies import("./agent_identity").EntraAgentIdentity;

describe("agent identity configuration", () => {
  it("round trips an existing binding independently of the agent name and runtime", () => {
    const values = {
      ...parseIdentityForForm({
        identity: { ...identity, agent_id: "stable", active: true, revision: "rev", issuer: "https://issuer.example" },
      }),
      agent_name: "Renamed",
      url: "https://new-runtime.example",
    };
    expect(buildIdentityParams(values)).toEqual({ identity });
  });
  it("preserves untouched bindings and explicitly clears a removed binding", () => {
    expect(buildIdentityParams({ agent_name: "legacy" })).toEqual({});
    expect(buildIdentityParams({ identity_provider: "none" }, identity)).toEqual({ identity: null });
    expect(parseIdentityForForm({}).identity_provider).toBe("none");
  });
  it.each([
    null,
    {},
    "invalid",
    { ...identity, client_id: "bad" },
    { ...identity, tenant_id: 3 },
    { ...identity, provider: "other" },
  ])("rejects malformed bindings: %j", (value) => {
    expect(readAgentIdentity(value)).toBeNull();
  });
  it("rejects incomplete submissions", () => {
    expect(() => buildIdentityParams({ identity_provider: "microsoft_entra" })).toThrow("Enter valid Entra");
  });
  it("submits identity as top-level settings without changing runtime parameters", () => {
    const formValues = {
      identity_provider: "microsoft_entra",
      identity_tenant_id: identity.tenant_id,
      identity_client_id: identity.client_id,
      identity_service_principal_id: identity.service_principal_id,
      execution_mode: "both",
      enabled: false,
    };
    const payload = withAgentIdentity({ litellm_params: { model: "runtime" } }, formValues);
    const expected = {
      litellm_params: { model: "runtime" },
      identity: { client_id: identity.client_id, service_principal_id: identity.service_principal_id },
      execution_mode: "both",
      enabled: false,
    };
    expect(payload).toMatchObject(expected);
  });
  it("requires a service principal for autonomous execution", () => {
    const values = {
      identity_provider: "microsoft_entra",
      identity_tenant_id: identity.tenant_id,
      identity_client_id: identity.client_id,
      execution_mode: "autonomous",
    };
    expect(() => buildIdentityParams(values)).toThrow("Enterprise application Object ID");
  });

  it("only offers tenant-specific Microsoft issuers", () => {
    expect(entraTenantFromIssuer(`https://login.microsoftonline.com/${identity.tenant_id}/v2.0`)).toBe(
      identity.tenant_id,
    );
    expect(entraTenantFromIssuer("https://attacker.example/tenant/v2.0")).toBeNull();
    expect(entraTenantFromIssuer("https://login.microsoftonline.com/common/v2.0")).toBeNull();
  });

  describe("okta", () => {
    const okta = {
      provider: "okta",
      issuer: "https://example.okta.com/oauth2/aus1agents",
      client_id: "0oa1AgentClient",
      required_scopes: ["agents:invoke"],
    } satisfies import("./agent_identity").OktaAgentIdentity;
    const stored = {
      ...okta,
      agent_id: "stable",
      active: true,
      revision: "rev",
      tenant_id: okta.issuer,
      service_principal_id: null,
      required_roles: [],
    };

    it("round trips an existing Okta binding", () => {
      expect(buildIdentityParams(parseIdentityForForm({ identity: stored }))).toEqual({ identity: okta });
    });
    it("keeps the client ID's case and trims what the admin typed", () => {
      const values = {
        identity_provider: "okta",
        identity_okta_issuer: ` ${okta.issuer} `,
        identity_okta_client_id: " 0oa1AgentClient ",
        identity_okta_required_scopes: " agents:invoke  agents:read,write ",
      };
      expect(buildIdentityParams(values)).toEqual({
        identity: { ...okta, required_scopes: ["agents:invoke", "agents:read,write"] },
      });
    });
    it("allows an empty scope list", () => {
      const values = {
        identity_provider: "okta",
        identity_okta_issuer: okta.issuer,
        identity_okta_client_id: okta.client_id,
      };
      expect(buildIdentityParams(values)).toEqual({ identity: { ...okta, required_scopes: [] } });
      const commaScopes = { ...okta, required_scopes: ["agents:invoke", "agents:read,write"] };
      expect(buildIdentityParams(parseIdentityForForm({ identity: commaScopes }))).toEqual({ identity: commaScopes });
    });
    it("accepts an org authorization server issuer", () => {
      const values = {
        identity_provider: "okta",
        identity_okta_issuer: "https://example.okta.com",
        identity_okta_client_id: okta.client_id,
      };
      expect(buildIdentityParams(values)).toMatchObject({ identity: { issuer: "https://example.okta.com" } });
    });
    it.each(["https://example.okta.com/other", "http://example.okta.com/oauth2/aus1agents", ""])(
      "rejects an issuer that is not an Okta authorization server: %j",
      (issuer) => {
        const values = { identity_provider: "okta", identity_okta_issuer: issuer, identity_okta_client_id: "0oa1" };
        expect(withAgentIdentity({}, values)).toBe("agents.identityFields.errors.invalidOktaBinding");
      },
    );
    it("rejects a missing client ID", () => {
      const values = { identity_provider: "okta", identity_okta_issuer: okta.issuer, identity_okta_client_id: " " };
      expect(withAgentIdentity({}, values)).toBe("agents.identityFields.errors.invalidOktaBinding");
    });
    it.each(["autonomous", "delegated", "both"])("submits the %s mode the admin picked for an Okta agent", (mode) => {
      const values = {
        identity_provider: "okta",
        identity_okta_issuer: okta.issuer,
        identity_okta_client_id: okta.client_id,
        execution_mode: mode,
        enabled: true,
      };
      const payload = withAgentIdentity({ agent_name: "okta-agent" }, values);
      const expected = {
        agent_name: "okta-agent",
        identity: { ...okta, required_scopes: [] },
        execution_mode: mode,
        enabled: true,
      };
      expect(payload).toEqual(expected);
    });
    it("clears an Okta binding when the admin picks no provider", () => {
      expect(buildIdentityParams({ identity_provider: "none" }, stored)).toEqual({ identity: null });
    });
    it("preserves an existing workload_principal_id across dashboard edits", () => {
      const boundWithWlp = { ...stored, workload_principal_id: "wlp1realagentid" };
      const formValues = parseIdentityForForm({ identity: boundWithWlp, execution_mode: "delegated", enabled: true });
      const payload = withAgentIdentity({ agent_name: "okta-agent" }, formValues, { identity: boundWithWlp });
      expect(payload).toMatchObject({
        identity: {
          provider: "okta",
          issuer: okta.issuer,
          client_id: okta.client_id,
          workload_principal_id: "wlp1realagentid",
        },
      });
    });
  });

  describe("spiffe", () => {
    const spiffe = {
      provider: "spiffe",
      issuer: "http://spire.example",
      spiffe_id: "spiffe://poc.example/agents/research-bot",
    } satisfies import("./agent_identity").SpiffeAgentIdentity;
    const stored = {
      provider: "spiffe",
      issuer: spiffe.issuer,
      tenant_id: "poc.example",
      client_id: spiffe.spiffe_id,
      agent_id: "stable",
      active: true,
      revision: "rev",
      service_principal_id: null,
      required_roles: [],
      required_scopes: [],
    };
    const values = { identity_provider: "spiffe", identity_spiffe_issuer: spiffe.issuer };

    it("reads a stored binding back as the SPIFFE ID it was bound to", () => {
      expect(readAgentIdentity(stored)).toEqual(spiffe);
      expect(buildIdentityParams(parseIdentityForForm({ identity: stored }))).toEqual({ identity: spiffe });
    });
    it("trims what the admin typed", () => {
      const typed = {
        ...values,
        identity_spiffe_issuer: ` ${spiffe.issuer} `,
        identity_spiffe_id: ` ${spiffe.spiffe_id} `,
      };
      expect(buildIdentityParams(typed)).toEqual({ identity: spiffe });
    });
    it.each([
      "spiffe://Poc.example/agents/research-bot",
      "spiffe://poc.example",
      "spiffe://poc.example/",
      "spiffe://poc.example/agents/../research-bot",
      "spiffe://poc.example/agents//research-bot",
      "spiffe://poc.example:8443/agents/research-bot",
      "https://poc.example/agents/research-bot",
      `spiffe://poc.example/${"a".repeat(2048)}`,
      "",
    ])("rejects a value that is not a SPIFFE workload ID: %j", (spiffeId) => {
      expect(withAgentIdentity({}, { ...values, identity_spiffe_id: spiffeId })).toBe(
        "agents.identityFields.errors.invalidSpiffeBinding",
      );
    });
    it("rejects a binding without an issuer", () => {
      const missingIssuer = { identity_provider: "spiffe", identity_spiffe_id: spiffe.spiffe_id };
      expect(withAgentIdentity({}, missingIssuer)).toBe("agents.identityFields.errors.invalidSpiffeBinding");
    });
    it.each(["autonomous", "delegated", "both"])(
      "submits a SPIFFE agent as autonomous when the form holds %s",
      (mode) => {
        const form = { ...values, identity_spiffe_id: spiffe.spiffe_id, execution_mode: mode, enabled: false };
        const expected = { agent_name: "workload", identity: spiffe, execution_mode: "autonomous", enabled: false };
        expect(withAgentIdentity({ agent_name: "workload" }, form)).toEqual(expected);
      },
    );
    it("clears a SPIFFE binding when the admin picks no provider", () => {
      expect(buildIdentityParams({ identity_provider: "none" }, stored)).toEqual({ identity: null });
    });
  });
});
