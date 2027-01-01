import { describe, expect, it } from "vitest";
import { toAgentPublicationRequest } from "./makeAgentPublicMapper";
import { makeAgentPublicSchema } from "./makeAgentPublicSchema";

describe("Agent publication", () => {
  it("keeps the selected identifiers in selection order in the request", () => {
    const agentIds = ["agent-z", "agent-a"];
    expect(toAgentPublicationRequest(makeAgentPublicSchema.parse({ agentIds }))).toEqual({
      agent_ids: agentIds,
    });
  });

  it("sends an empty list when nothing is selected", () => {
    expect(toAgentPublicationRequest(makeAgentPublicSchema.parse({ agentIds: [] }))).toEqual({ agent_ids: [] });
  });

  it("rejects a missing selection", () => {
    expect(makeAgentPublicSchema.safeParse({}).success).toBe(false);
  });
});
