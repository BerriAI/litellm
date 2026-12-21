import { describe, expect, it } from "vitest";
import { aiToolBudgetTag, tagWriteFor, toToolBudgets, type ToolBudget } from "./aiToolBudgetTags";

const budget = (fields: Partial<ToolBudget> = {}): ToolBudget => ({
  tool_id: "cursor",
  spend: 1,
  max_budget: 2,
  budget_duration: "30d",
  budget_reset_at: null,
  tag_exists: true,
  ...fields,
});

describe("aiToolBudgetTag", () => {
  it("names the team tag and the member tag the way the proxy tags a request", () => {
    expect(aiToolBudgetTag("claude-code", "demo")).toBe("LITELLM_AI_TOOL:claude-code:team:demo");
    expect(aiToolBudgetTag("claude-code", "demo", "alice")).toBe("LITELLM_AI_TOOL:claude-code:team:demo:user:alice");
  });

  it("escapes a percent sign and a colon in the team and user ids", () => {
    expect(aiToolBudgetTag("cursor", "a:b", "50%:c")).toBe("LITELLM_AI_TOOL:cursor:team:a%3Ab:user:50%25%3Ac");
  });
});

describe("toToolBudgets", () => {
  const tags = [
    {
      name: "LITELLM_AI_TOOL:cursor:team:demo",
      models: [],
      spend: 1.5,
      litellm_budget_table: { max_budget: 2, budget_duration: "7d", budget_reset_at: "2026-12-07T00:00:00Z" },
    },
    {
      name: "LITELLM_AI_TOOL:cursor:team:demo:user:alice",
      models: [],
      spend: 0.5,
      litellm_budget_table: { max_budget: 1 },
    },
    { name: "LITELLM_AI_TOOL:user-agent:my-cli:team:demo", models: [], spend: 0.25 },
    { name: "LITELLM_AI_TOOL:cursor:team:demo-2", spend: 9 },
    { name: "LITELLM_AI_TOOL:cursor:team:other:user:alice", spend: 9 },
    { name: "cursor:team:demo", spend: 9 },
    { name: "LITELLM_AI_TOOL:not a tool:team:demo", spend: 9 },
  ];

  it("keeps only the team's own tags for the team view", () => {
    expect(toToolBudgets(tags, "demo")).toEqual([
      {
        tool_id: "cursor",
        spend: 1.5,
        max_budget: 2,
        budget_duration: "7d",
        budget_reset_at: "2026-12-07T00:00:00Z",
        tag_exists: true,
      },
      {
        tool_id: "user-agent:my-cli",
        spend: 0.25,
        max_budget: null,
        budget_duration: null,
        budget_reset_at: null,
        tag_exists: true,
      },
    ]);
  });

  it("keeps only that member's tags on that team for the member view", () => {
    expect(toToolBudgets(tags, "demo", "alice")).toEqual([
      {
        tool_id: "cursor",
        spend: 0.5,
        max_budget: 1,
        budget_duration: null,
        budget_reset_at: null,
        tag_exists: true,
      },
    ]);
  });

  it("marks a tag that only has usage history as not stored, so saving a limit creates it again", () => {
    const [deleted] = toToolBudgets([{ name: "LITELLM_AI_TOOL:cursor:team:demo", models: null }], "demo");
    expect(deleted.tag_exists).toBe(false);
    expect(
      tagWriteFor(deleted, "demo", undefined, { tool_id: "cursor", max_budget: 4, budget_duration: null }),
    ).toEqual({
      path: "/tag/new",
      body: {
        name: "LITELLM_AI_TOOL:cursor:team:demo",
        description: "AI tool budget for cursor, team demo",
        max_budget: 4,
      },
    });
  });
});

describe("tagWriteFor", () => {
  it("creates the tag with its budget when the tool has no tag yet", () => {
    expect(tagWriteFor(undefined, "demo", "alice", { tool_id: "codex", max_budget: 5, budget_duration: "7d" })).toEqual(
      {
        path: "/tag/new",
        body: {
          name: "LITELLM_AI_TOOL:codex:team:demo:user:alice",
          description: "AI tool budget for codex, user alice on team demo",
          max_budget: 5,
          budget_duration: "7d",
        },
      },
    );
  });

  it("creates a tag that never resets without a budget duration", () => {
    expect(
      tagWriteFor(undefined, "demo", undefined, { tool_id: "codex", max_budget: 5, budget_duration: null }),
    ).toEqual({
      path: "/tag/new",
      body: {
        name: "LITELLM_AI_TOOL:codex:team:demo",
        description: "AI tool budget for codex, team demo",
        max_budget: 5,
      },
    });
  });

  it("writes nothing when a tool with no tag is saved with no limit", () => {
    expect(
      tagWriteFor(undefined, "demo", undefined, { tool_id: "codex", max_budget: null, budget_duration: "30d" }),
    ).toBeNull();
  });

  it("clears the limit on the existing tag, so its spend keeps being tracked", () => {
    expect(
      tagWriteFor(budget(), "demo", undefined, { tool_id: "cursor", max_budget: null, budget_duration: null }),
    ).toEqual({
      path: "/tag/update",
      body: { name: "LITELLM_AI_TOOL:cursor:team:demo", max_budget: null, budget_duration: null },
    });
  });
});
