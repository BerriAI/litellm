import { describe, expect, it } from "vitest";
import type { Agent } from "@/components/agents/types";
import { mapAgentCreate, mapAgentEdit } from "./mapper";

const createContext = {
  agentType: "custom",
  selectedAgentTypeInfo: undefined,
  appliedDiscoveredSelection: null,
};
const createOptions = {
  requireTraceIdInbound: false,
  requireTraceIdOutbound: false,
  maxIterations: null,
  maxBudgetPerSession: null,
};
const existing: Agent = {
  agent_id: "test-agent",
  agent_name: "Test agent",
  agent_card_params: {},
  litellm_params: null,
  object_permission: null,
};
const editOptions = {
  dynamicInfo: undefined,
  mountedPanels: [],
  appliedDiscoveredSelection: null,
  isDirty: () => false,
};
const values = {
  agent_name: "Test agent",
  identity_provider: "okta",
  identity_okta_issuer: "https://example.okta.test/oauth2/default",
  identity_okta_client_id: "test-client",
  execution_mode: "autonomous",
  enabled: false,
};

describe("agent request identity validation", () => {
  it("returns the translated error key instead of a create request for an invalid binding", () => {
    const result = mapAgentCreate({ ...values, identity_okta_client_id: "" }, createContext, createOptions);

    expect(result).toBe("agents.identityFields.errors.invalidOktaBinding");
  });

  it("returns the translated error key instead of an edit request for an invalid binding", () => {
    const result = mapAgentEdit({ ...values, identity_okta_client_id: "" }, existing, editOptions);

    expect(result).toBe("agents.identityFields.errors.invalidOktaBinding");
  });

  it("preserves a valid binding and its disabled setting in create and edit requests", () => {
    const expected = {
      identity: {
        provider: "okta",
        issuer: values.identity_okta_issuer,
        client_id: values.identity_okta_client_id,
        required_scopes: [],
      },
      execution_mode: "autonomous",
      enabled: false,
    };

    expect(mapAgentCreate(values, createContext, createOptions)).toMatchObject({ agentData: expected });
    expect(mapAgentEdit(values, existing, editOptions)).toMatchObject(expected);
  });

  it("creates a managed Okta agent without an upstream card", () => {
    const result = mapAgentCreate(values, createContext, createOptions);

    expect(result).toMatchObject({ agentData: { agent_name: "Test agent", identity: { provider: "okta" } } });
    expect(result).not.toHaveProperty("agentData.agent_card_params");
  });
});
