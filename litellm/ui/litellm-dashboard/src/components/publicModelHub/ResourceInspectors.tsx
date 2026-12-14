"use client";

import { useTranslation } from "react-i18next";

import type { AgentCard, MCPServerData } from "@/components/PublicModelHubTableColumns";

import { agentCapabilities, mcpAuthLabel } from "./hubFormat";
import { Badges, CodeBlock, Facts, PaneSection } from "./HubParts";
import { mcpEndpoint, mcpSnippet } from "./hubSnippets";
import { InspectorHeader } from "./InspectorHeader";

export function AgentInspector({ agent }: { agent: AgentCard }) {
  const { t } = useTranslation();
  const capabilities = agentCapabilities(agent);
  const input = agent.defaultInputModes?.join(", ");
  const output = agent.defaultOutputModes?.join(", ");
  return (
    <div className="flex flex-col gap-6 p-6">
      <InspectorHeader
        title={agent.name}
        copyLabel={t("publicModelHub.agentInspector.copyName")}
        description={agent.description}
      />
      <Facts
        groups={[
          [
            { label: t("publicModelHub.agentInspector.facts.version"), value: agent.version },
            { label: t("publicModelHub.agentInspector.facts.owner"), value: agent.provider?.organization },
            {
              label: t("publicModelHub.agentInspector.facts.protocol"),
              value: agent.protocolVersion && `A2A ${agent.protocolVersion}`,
            },
          ],
          [
            {
              label: t("publicModelHub.agentInspector.facts.inputOutput"),
              wide: true,
              value: input || output ? `${input || "-"} / ${output || "-"}` : null,
            },
            {
              label: t("publicModelHub.agentInspector.facts.capabilities"),
              wide: true,
              value: capabilities.length > 0 && <Badges items={capabilities} />,
            },
          ],
        ]}
      />
      {agent.url && (
        <PaneSection title={t("publicModelHub.endpointField.label")}>
          <CodeBlock code={agent.url} label={t("publicModelHub.endpointField.copy")} />
        </PaneSection>
      )}
      {agent.skills?.length > 0 && (
        <PaneSection title={t("publicModelHub.agentInspector.skills")}>
          {agent.skills.map((skill) => (
            <div key={skill.id} className="space-y-1.5 rounded-lg border p-3 text-sm">
              <h4 className="font-medium">{skill.name}</h4>
              {skill.description && <p className="text-muted-foreground">{skill.description}</p>}
              <Badges items={skill.tags ?? []} />
            </div>
          ))}
        </PaneSection>
      )}
    </div>
  );
}

export function serverDescription(server: MCPServerData) {
  const description = server.mcp_info?.description;
  return typeof description === "string" ? description : undefined;
}

export function McpInspector({ server }: { server: MCPServerData }) {
  const { t } = useTranslation();
  return (
    <div className="flex flex-col gap-6 p-6">
      <InspectorHeader
        title={server.name}
        copyLabel={t("publicModelHub.mcpInspector.copyName")}
        description={serverDescription(server)}
      />
      <Facts
        groups={[
          [
            { label: t("publicModelHub.mcpInspector.facts.transport"), value: server.transport },
            { label: t("publicModelHub.mcpInspector.facts.signIn"), value: mcpAuthLabel(server.auth_type) },
            { label: t("publicModelHub.mcpInspector.facts.alias"), value: server.alias },
          ],
        ]}
      />
      <PaneSection title={t("publicModelHub.endpointField.label")}>
        <CodeBlock code={mcpEndpoint(server)} label={t("publicModelHub.endpointField.copy")} />
      </PaneSection>
      <PaneSection title={t("publicModelHub.mcpInspector.connect")}>
        <CodeBlock code={mcpSnippet(server)} />
      </PaneSection>
    </div>
  );
}
