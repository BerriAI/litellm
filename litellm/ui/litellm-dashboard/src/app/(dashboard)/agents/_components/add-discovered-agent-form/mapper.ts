import type { AgentCreateInfo } from "@/components/networking";
import type { AgentFormValues, AgentRequestPayload } from "../AgentFormKit";
import { addAgentPrefill } from "../discoveryPrefill";
import type { DiscoveredAgent, Source } from "../discoveryTypes";
import { buildDynamicAgentData } from "../dynamic_agent_form_fields";
import { buildInitialValues } from "../mapper";
import type { AddDiscoveredAgentFormValues } from "./schema";

export function buildDiscoveredAgentPrefill(
  agent: DiscoveredAgent,
  source: Source,
  values: Pick<AddDiscoveredAgentFormValues, "name">,
): ReturnType<typeof addAgentPrefill> {
  return addAgentPrefill({ ...agent, name: values.name }, source);
}

export function mapDiscoveredAgentCreateBody(
  agentType: string,
  prefillValues: AgentFormValues,
  typeInfo: AgentCreateInfo,
  credential: string | null,
): AgentRequestPayload {
  const body = buildDynamicAgentData({ ...buildInitialValues(agentType), ...prefillValues }, typeInfo);
  if (credential) {
    body.litellm_params = { ...body.litellm_params, litellm_credential_name: credential };
  }
  return body;
}
