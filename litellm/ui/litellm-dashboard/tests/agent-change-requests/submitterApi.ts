import type { AgentChangePage, AgentChangeSummary } from "./reviewerApi";

export type AgentProposal =
  | { kind: "create"; agentName: string; teamId: string; cardUrl: string; description: string }
  | { kind: "update"; agentId: string; cardUrl?: string; description?: string }
  | { kind: "retire"; agentId: string };

export interface MyAgentChange extends AgentChangeSummary {
  proposal: AgentProposal;
  rejectionNote: string | null;
}

export type AuthorAction = { kind: "revise"; proposal: AgentProposal } | { kind: "withdraw" } | { kind: "rebase" };

export type AuthorCommand = AuthorAction & { id: string; expectedRevision: number };

export interface AgentChangeSubmitterApi {
  listMine(cursor: string | null, signal: AbortSignal): Promise<AgentChangePage>;
  readMine(id: string, signal: AbortSignal): Promise<MyAgentChange>;
  submit(command: {
    proposal: AgentProposal;
    idempotencyKey: string;
  }): Promise<{ status: "submitted"; id: string } | { status: "invalid" }>;
  change(command: AuthorCommand): Promise<"recorded" | "conflict">;
}
