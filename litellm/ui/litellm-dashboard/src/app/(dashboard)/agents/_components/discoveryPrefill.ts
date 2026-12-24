import type { AgentFormValues } from "./AgentFormKit";
import { CLOUDS } from "./discoveryRows";
import type { DiscoveredAgent, Source } from "./discoveryTypes";

export function addAgentPrefill(
  agent: DiscoveredAgent,
  source: Source,
): { agentType: string; values: AgentFormValues } {
  const { agentType } = CLOUDS[source.provider];
  const values = (fields: AgentFormValues) => ({ agentType, values: { agent_name: agent.name, ...fields } });
  if (source.provider === "aws_agentcore") return values({ agent_runtime_arn: agent.external_id });
  if (source.provider === "vertex_ai") {
    const { project: vertex_project, region: vertex_location } = source;
    return values({ reasoning_engine_id: agent.external_id, vertex_project, vertex_location });
  }
  return values({
    agent_id: agent.external_id.slice(source.scope.length + 1),
    api_base: `https://${source.account}.services.ai.azure.com/api/projects/${source.project}`,
  });
}
