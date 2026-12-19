import { describe, it, expect } from "vitest";
import { detectAgentType, extractModelTemplateValues, parseDynamicAgentForForm } from "./agent_type_utils";
import type { AgentCreateInfo } from "@/components/networking";
import { toAgent, type Agent } from "@/components/agents/types";

const FULL_RUNTIME_ARN = "arn:aws:bedrock-agentcore:eu-central-1:123456789012:runtime/hosted_agent_4vm3i-BaTdfOELAs";

const bedrockAgentcoreInfo: AgentCreateInfo = {
  agent_type: "bedrock_agentcore",
  agent_type_display_name: "Bedrock AgentCore",
  model_template: "bedrock/agentcore/{agent_runtime_arn}",
  credential_fields: [
    {
      key: "agent_runtime_arn",
      label: "Agent Runtime ARN",
      required: true,
      include_in_litellm_params: false,
    },
  ],
};

describe("extractModelTemplateValues", () => {
  it("recovers a placeholder value that itself contains '/' (an AWS ARN resource path)", () => {
    const values = extractModelTemplateValues(
      "bedrock/agentcore/{agent_runtime_arn}",
      `bedrock/agentcore/${FULL_RUNTIME_ARN}`,
    );

    expect(values.agent_runtime_arn).toBe(FULL_RUNTIME_ARN);
  });

  it("recovers a placeholder value with no '/' (single path segment)", () => {
    const values = extractModelTemplateValues("langgraph/{assistant_id}", "langgraph/asst_1");

    expect(values.assistant_id).toBe("asst_1");
  });

  it("returns no match when the model does not fit the template", () => {
    const values = extractModelTemplateValues("langgraph/{assistant_id}", "azure_ai/agents/asst_1");

    expect(values).toEqual({});
  });
});

describe("parseDynamicAgentForForm", () => {
  it("preserves the full runtime ARN, including the resource id after 'runtime/', when populating the edit form", () => {
    const agent = {
      agent_id: "agent-1",
      agent_name: "bedrock-agent",
      agent_card_params: { description: "" },
      litellm_params: {
        custom_llm_provider: "bedrock",
        model: `bedrock/agentcore/${FULL_RUNTIME_ARN}`,
      },
    } as unknown as Agent;

    const values = parseDynamicAgentForForm(agent, bedrockAgentcoreInfo);

    expect(values.agent_runtime_arn).toBe(FULL_RUNTIME_ARN);
  });

  it("loads the stored kill switch into the edit form for non-A2A agents", () => {
    const agent = {
      agent_id: "agent-1",
      agent_name: "bedrock-agent",
      agent_card_params: { description: "" },
      litellm_params: { model: `bedrock/agentcore/${FULL_RUNTIME_ARN}` },
      kill_switch: {
        url: "https://ops.example.com/kill",
        method: "DELETE",
        headers: { "X-Env": "prod" },
        auth: { type: "bearer", token: "REDACTED_BY_LITELM" },
      },
    } as unknown as Agent;

    const values = parseDynamicAgentForForm(agent, bedrockAgentcoreInfo);

    const expectedForm = {
      url: "https://ops.example.com/kill",
      method: "DELETE",
      headers: [{ key: "X-Env", value: "prod" }],
      auth_type: "bearer",
      auth_token: "REDACTED_BY_LITELM",
    };
    expect(values.kill_switch).toMatchObject(expectedForm);
  });
});

describe("detectAgentType", () => {
  it("loads the managed agent IDs, credential and configured rate limits on edit", () => {
    const provider = "bedrock_claude_managed_agents";
    const fields = {
      agent_id: "agent_research",
      environment_id: FULL_RUNTIME_ARN,
      aws_region_name: "eu-central-1",
      litellm_credential_name: "research-role",
      aws_project_id: "research",
    };
    const limits = { tpm_limit: 8000, rpm_limit: 120, session_tpm_limit: 2000, session_rpm_limit: 15 };
    const registration = {
      ...limits,
      agent_name: "research",
      agent_card_params: {},
      enabled: true,
      execution_mode: "autonomous",
      identity_managed: false,
      jwt_auth_configured: false,
      agent_id: "gateway-id",
      litellm_params: { custom_llm_provider: provider, ...fields },
    } satisfies Parameters<typeof toAgent>[0];
    const agent = toAgent(registration);
    expect(detectAgentType(agent)).toBe(provider);
    const values = parseDynamicAgentForForm(agent, {
      agent_type: provider,
      agent_type_display_name: "Bedrock Claude Managed Agents",
      credential_fields: Object.keys(fields).map((key) => ({ key, label: key, required: true })),
    });
    expect(values).toMatchObject({ ...fields, ...limits });
  });

  it("detects bedrock_agentcore agents from the model prefix", () => {
    const agent = {
      agent_id: "agent-1",
      agent_name: "bedrock-agent",
      litellm_params: { model: `bedrock/agentcore/${FULL_RUNTIME_ARN}` },
    } as unknown as Agent;

    expect(detectAgentType(agent)).toBe("bedrock_agentcore");
  });

  it("detects databricks_agent agents from custom_llm_provider so the edit form shows the Databricks fields", () => {
    const agent = {
      agent_id: "agent-2",
      agent_name: "dbx-agent",
      agent_card_params: { url: "https://adb-1.azuredatabricks.net" },
      litellm_params: {
        custom_llm_provider: "databricks_agent",
        model: "my-agent-endpoint",
        api_base: "https://adb-1.azuredatabricks.net",
      },
    } as unknown as Agent;

    expect(detectAgentType(agent)).toBe("databricks_agent");
  });
});

describe("API agent metadata validation", () => {
  const apiAgent = {
    agent_id: "agent-1",
    agent_name: "agent",
    agent_card_params: {},
    enabled: true,
    execution_mode: "autonomous",
    identity_managed: false,
    jwt_auth_configured: false,
  } satisfies Parameters<typeof toAgent>[0];

  it("supports null parameters and metadata without inventing a model", () => {
    const agent = toAgent({ ...apiAgent, litellm_params: null, spend: null, created_at: null });
    expect(detectAgentType(agent)).toBe("a2a");
    expect(parseDynamicAgentForForm(agent, bedrockAgentcoreInfo).agent_runtime_arn).toBeUndefined();
    expect(agent.spend).toBeNull();
    expect(agent.created_at).toBeNull();
  });

  it("rejects invalid known fields before components use them", () => {
    expect(() => toAgent({ ...apiAgent, litellm_params: { model: { name: "model" } } })).toThrow();
    expect(() => toAgent({ ...apiAgent, object_permission: { mcp_servers: "server" } })).toThrow();
  });

  it("preserves provider-specific parameters and permissions after validation", () => {
    const agent = toAgent({
      ...apiAgent,
      litellm_params: { model: "langgraph/assistant", api_base: "https://agent.example.com" },
      object_permission: { mcp_servers: ["server"], mcp_tool_permissions: { server: ["search"] } },
    });
    expect(detectAgentType(agent)).toBe("langgraph");
    expect(agent.litellm_params?.api_base).toBe("https://agent.example.com");
    expect(agent.object_permission?.mcp_tool_permissions).toEqual({ server: ["search"] });
  });

  it("preserves an existing Okta identity binding when parsing a dynamic agent for edit", () => {
    const oktaIdentity = {
      provider: "okta" as const,
      issuer: "https://acme.okta.com/oauth2/aus1",
      tenant_id: "acme",
      client_id: "0oa1234",
      required_scopes: ["litellm:llm"],
      active: true,
      revision: "r1",
    };
    const oktaApiAgent = {
      ...apiAgent,
      execution_mode: "delegated" as const,
      enabled: false,
      identity_managed: true,
      identity: oktaIdentity,
    };
    const agent = toAgent(oktaApiAgent);

    const formValues = parseDynamicAgentForForm(agent, bedrockAgentcoreInfo);

    expect(formValues.identity_provider).toBe("okta");
    expect(formValues.identity_okta_issuer).toBe("https://acme.okta.com/oauth2/aus1");
    expect(formValues.identity_okta_client_id).toBe("0oa1234");
    expect(formValues.identity_okta_required_scopes).toBe("litellm:llm");
    expect(formValues.execution_mode).toBe("delegated");
    expect(formValues.enabled).toBe(false);
  });
});
