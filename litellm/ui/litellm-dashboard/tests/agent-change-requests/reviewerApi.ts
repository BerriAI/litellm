export type AgentChangeStatus = "Pending" | "Applied" | "Rejected" | "Withdrawn" | "Stale";

export interface AgentChangeSummary {
  id: string;
  agentName: string;
  operation: "Create" | "Update" | "Retire";
  revision: number;
  status: AgentChangeStatus;
}

export interface AgentChangePage {
  requests: readonly AgentChangeSummary[];
  nextCursor: string | null;
}

type ReviewDecision = "approve" | "reject";

export interface ReviewedAgentChange extends AgentChangeSummary {
  spec: readonly { field: string; value: string }[];
  diff: readonly { field: string; before: string | null; after: string | null }[];
  checks: readonly { name: string; result: string; checkedAt: string | null }[];
  policyReason: string;
  canDecide: boolean;
  decisionNote: string | null;
}

export interface AgentChangeReviewerApi {
  listPending(cursor: string | null, signal: AbortSignal): Promise<AgentChangePage>;
  readForReview(id: string, signal: AbortSignal): Promise<ReviewedAgentChange>;
  decide(command: {
    id: string;
    expectedRevision: number;
    decision: ReviewDecision;
    note: string;
  }): Promise<"recorded" | "conflict">;
}
