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

it("preserves managed agent controls and resets only prices and projects cleared on edit", () => {
  const provider = "bedrock_claude_managed_agents";
  const controls = {
    guardrails: ["sensitive-data"],
    cost_per_query: 0.1,
    input_cost_per_token: 0,
    require_trace_id_on_calls_to_agent: true,
    require_trace_id_on_calls_by_agent: true,
    max_iterations: 5,
    max_budget_per_session: 0.5,
  };
  const dynamicInfo = {
    agent_type: provider,
    agent_type_display_name: "Bedrock Claude Managed Agents",
    credential_fields: [],
    litellm_params_template: { custom_llm_provider: provider },
  };
  const card = { protocolVersion: "0.3", name: "Visible", skills: [{ id: "research" }] };
  const agent = {
    ...existing,
    agent_card_params: { ...card, url: "https://gateway.example.org/a2a/research" },
    litellm_params: { custom_llm_provider: provider, ...controls },
  };
  const changes = { agent_name: agent.agent_name, description: "New description" };
  const options = { ...editOptions, dynamicInfo, isDirty: (name: string) => name === "description" };
  const patch = mapAgentEdit(changes, agent, options);
  if (typeof patch === "string") throw new Error(patch);
  expect({ ...controls, ...patch.litellm_params }).toMatchObject(controls);
  expect(patch.agent_card_params).toMatchObject({ ...card, description: changes.description, url: "" });
  const edits = { ...changes, cost_per_query: "", aws_project_id: "", input_cost_per_token: 0 };
  const dirty = ["cost_per_query", "aws_project_id", "input_cost_per_token"];
  const resets = { ...options, mountedPanels: ["cost"], isDirty: (name: string) => dirty.includes(name) };
  expect(mapAgentEdit(edits, agent, resets)).toMatchObject({
    litellm_params: { cost_per_query: null, aws_project_id: "default", input_cost_per_token: 0 },
  });
});
