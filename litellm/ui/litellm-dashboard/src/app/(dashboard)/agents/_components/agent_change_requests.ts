import type { ChangeRequest } from "@/components/networking";

export type ProposalKind = "create" | "update" | "delete";

export const proposalKind = (proposal: ChangeRequest, liveAgentIds: ReadonlySet<string>): ProposalKind => {
  if (proposal.config === null) return "delete";
  return liveAgentIds.has(proposal.resource_id) ? "update" : "create";
};

export const proposalAgentName = (
  proposal: ChangeRequest,
  live: { agent_name?: string | null } | undefined,
): string => {
  const proposed = proposal.config?.agent_name;
  const proposedName = typeof proposed === "string" ? proposed : "";
  return proposedName || live?.agent_name || proposal.resource_id;
};
