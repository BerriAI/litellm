import { describe, expect, it } from "vitest";
import type { AgentCreateInfo } from "@/components/networking";
import type { DiscoveredAgent, Source } from "../discoveryTypes";
import { buildDiscoveredAgentPrefill, mapDiscoveredAgentCreateBody } from "./mapper";
import { addDiscoveredAgentSchema, defaultAddDiscoveredAgentValues } from "./schema";

const awsSource: Source = {
  source_id: "src-1",
  name: "prod-aws",
  provider: "aws_agentcore",
  credential_name: "scan-cred",
  region: "us-east-1",
  account: "123456789012",
  project: null,
  revision: 1,
  scope: "us-east-1",
  state: "active",
  inventory_revision: 1,
  due: "2026-01-01T00:00:00Z",
  attempted: "2026-01-01T00:00:00Z",
  eligible: null,
  result: "succeeded",
  successful_finish: "2026-01-01T00:00:00Z",
  retry_after: null,
  scanning: false,
  stale: null,
  error: null,
};

const discoveredAgent: DiscoveredAgent = {
  source_id: "src-1",
  external_id: "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/rt-1",
  name: "support-bot",
  version: null,
  first_seen: "2026-01-01T00:00:00Z",
  last_seen: "2026-01-01T00:00:00Z",
  missing_since: null,
  registration: { status: "not_registered", reason: null, agents: [] },
};

const bedrockAgentTypeInfo: AgentCreateInfo = {
  agent_type: "bedrock_agentcore",
  agent_type_display_name: "Bedrock AgentCore",
  description: "Bedrock AgentCore runtime",
  credential_fields: [
    {
      key: "agent_runtime_arn",
      label: "Agent Runtime ARN",
      placeholder: "",
      tooltip: "",
      required: true,
      field_type: "text",
      options: null,
      default_value: null,
      include_in_litellm_params: true,
    },
  ],
};

describe("addDiscoveredAgentSchema", () => {
  it("builds default values from the discovered agent name", () => {
    expect(defaultAddDiscoveredAgentValues("support-bot")).toEqual({
      name: "support-bot",
      credential: null,
    });
  });

  it("accepts nullable credential values", () => {
    expect(addDiscoveredAgentSchema.parse({ name: "support-bot", credential: null })).toEqual({
      name: "support-bot",
      credential: null,
    });
    expect(addDiscoveredAgentSchema.parse({ name: "support-bot", credential: "call-cred" })).toEqual({
      name: "support-bot",
      credential: "call-cred",
    });
  });
});

describe("addDiscoveredAgent mapper", () => {
  it("builds prefill with the edited agent name", () => {
    const prefill = buildDiscoveredAgentPrefill(discoveredAgent, awsSource, { name: "renamed-bot" });

    expect(prefill).toEqual({
      agentType: "bedrock_agentcore",
      values: {
        agent_name: "renamed-bot",
        agent_runtime_arn: discoveredAgent.external_id,
      },
    });
  });

  it("maps create body without litellm_credential_name when credential is null", () => {
    const prefill = buildDiscoveredAgentPrefill(discoveredAgent, awsSource, { name: "support-bot" });
    const body = mapDiscoveredAgentCreateBody(prefill.agentType, prefill.values, bedrockAgentTypeInfo, null);

    expect(body.agent_name).toBe("support-bot");
    expect(body.litellm_params).toEqual({
      agent_runtime_arn: discoveredAgent.external_id,
    });
  });

  it("attaches litellm_credential_name when a call credential is selected", () => {
    const prefill = buildDiscoveredAgentPrefill(discoveredAgent, awsSource, { name: "support-bot" });
    const body = mapDiscoveredAgentCreateBody(prefill.agentType, prefill.values, bedrockAgentTypeInfo, "call-cred");

    expect(body.litellm_params).toEqual({
      agent_runtime_arn: discoveredAgent.external_id,
      litellm_credential_name: "call-cred",
    });
  });
});
