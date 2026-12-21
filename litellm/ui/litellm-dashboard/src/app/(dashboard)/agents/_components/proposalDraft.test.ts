import { describe, expect, it } from "vitest";
import { type ChangeDetail, managed, type ManagedAgent } from "./changeRequests";
import { buildProposal, proposalDraft } from "./proposalDraft";

const agent: ManagedAgent = {
  agent_name: "catalog",
  agent_id: "agent-a",
  agent_card_params: { description: "before", url: "https://proxy.example/a2a/a", skills: [] },
  litellm_params: { model: "original", cost_per_query: 1, extra_body: { keep: true } },
  object_permission: null,
  identity_managed: false,
  jwt_auth_configured: false,
  enabled: true,
  execution_mode: "both",
  version: 3,
};

describe("proposal drafts", () => {
  it("distinguishes managed legacy agents from config-only agents", () => {
    expect(managed({ ...agent, version: null })).toBe(false);
    expect(managed({ ...agent, version: 0 })).toBe(true);
  });

  it("does not send unchanged fields, the proxy URL, or protected placeholders on edit", () => {
    const draft = proposalDraft(agent);
    expect(draft.headers).toBe("");
    expect(buildProposal(draft, "team", agent)).toEqual({ invalid: "empty" });
    expect(buildProposal({ ...draft, description: "new" }, "team", agent)).toEqual({
      body: {
        resource_type: "agent",
        resource_id: "agent-a",
        team_id: "team",
        made_from: 3,
        change: { agent_card_params: { description: "new" } },
      },
    });
  });

  it.each(["0", "1.25", "2"])("submits %s as a number and preserves nested patches", (cost) => {
    const draft = {
      ...proposalDraft(agent),
      cost,
      options: '{"extra_body":{"enabled":false}}',
      headers: '{"X-Old":null}',
      forward: "[]",
    };
    expect(buildProposal(draft, "team", agent)).toEqual({
      body: {
        resource_type: "agent",
        resource_id: "agent-a",
        team_id: "team",
        made_from: 3,
        change: {
          litellm_params: { cost_per_query: Number(cost), extra_body: { enabled: false } },
          static_headers: { "X-Old": null },
          extra_headers: [],
        },
      },
    });
  });

  it("creates a complete card without assigning the new agent an ID or base", () => {
    const draft = { ...proposalDraft(), name: "catalog", url: "https://catalog.example", description: "find items" };
    expect(buildProposal(draft, "team")).toEqual({
      body: {
        resource_type: "agent",
        team_id: "team",
        change: {
          agent_name: "catalog",
          agent_card_params: {
            name: "catalog",
            description: "find items",
            url: "https://catalog.example",
            version: "1.0.0",
            capabilities: {},
            skills: [],
            defaultInputModes: ["text"],
            defaultOutputModes: ["text"],
          },
        },
      },
    });
  });

  it.each([
    ["cost", "Infinity"],
    ["cost", "-0.2"],
    ["cost", "1e999"],
    ["cost", "false"],
    ["cost", "-2.0"],
    ["cost", '{"rawJSON":"0"}'],
    ["options", "[]"],
    ["options", "1.0"],
    ["options", '{"timeout":1e999}'],
    ["options", '{"extra_body":{"items":[9007199254740993]}}'],
    ["options", '{"identity":true}'],
    ["headers", '{"bad":12}'],
    ["forward", '["ok",null]'],
    ["skills", "{bad json"],
  ])("reports the specific invalid field %s", (field, input) => {
    expect(buildProposal({ ...proposalDraft(agent), [field]: input }, "team", agent)).toEqual({ invalid: field });
  });

  it("reopens only the author's edit on the new base, not the old configuration", () => {
    const earlier = {
      made_from: 3,
      config: { litellm_params: { model: "obsolete" } },
      suggested_change: { agent_card_params: { description: "new", capabilities: { streaming: true } } },
    } as unknown as ChangeDetail;
    const latest = { ...agent, version: 4 };
    const draft = proposalDraft(latest, earlier);
    expect(draft.model).toBe("original");
    expect(buildProposal(draft, "team", latest, earlier)).toEqual({
      body: {
        resource_type: "agent",
        resource_id: "agent-a",
        team_id: "team",
        made_from: 4,
        change: { agent_card_params: { description: "new" } },
      },
    });
  });

  it("rejects a revision after the author restores every live value", () => {
    const earlier = {
      suggested_change: { agent_card_params: { description: "new" }, litellm_params: { cost_per_query: 7 } },
    } as unknown as ChangeDetail;
    expect(buildProposal(proposalDraft(agent), "team", agent, earlier)).toEqual({ invalid: "empty" });
  });

  it("renames a revised new agent everywhere, and keeps its other suggested values", () => {
    const card = {
      name: "old name",
      description: "find items",
      url: "https://catalog.example",
      version: "2.0.0",
      capabilities: { streaming: true },
    };
    const suggested_change = { agent_name: "old name", agent_card_params: card };
    const earlier = { made_from: null, suggested_change } as unknown as ChangeDetail;
    const draft = { ...proposalDraft(undefined, earlier), name: "new name" };
    expect(buildProposal(draft, "team", undefined, earlier)).toMatchObject({
      body: { change: { agent_name: "new name", agent_card_params: { ...card, name: "new name" } } },
    });
  });

  it("asks where a new agent lives unless its provider settings say so", () => {
    const named = { ...proposalDraft(), name: "new agent" };
    expect(buildProposal(named, "team")).toEqual({ invalid: "url" });
    expect(buildProposal({ ...named, headers: '{"X-Project":"a"}' }, "team")).toEqual({ invalid: "url" });
    expect(buildProposal({ ...named, model: "gpt-5" }, "team")).toEqual({ invalid: "url" });
    expect(
      buildProposal(
        { ...named, model: "bedrock/agentcore/example", options: '{"custom_llm_provider":"bedrock"}' },
        "team",
      ),
    ).toHaveProperty("body");
  });

  it("requires a card URL instead of discarding a provider agent's streaming capability", () => {
    const options = '{"custom_llm_provider":"bedrock"}';
    const draft = { ...proposalDraft(), name: "new agent", options, streaming: "true" };
    expect(buildProposal(draft, "team")).toEqual({ invalid: "url" });
  });

  it.each(["before", "after"])("rejects unsupported streaming edits with description %s", (description) => {
    const draft = { ...proposalDraft(agent), streaming: "true", description };
    expect(buildProposal(draft, "team", agent)).toEqual({ invalid: "streaming" });
  });

  it("drops the skills a revised new agent no longer lists", () => {
    const card = { name: "new agent", description: "", url: "https://catalog.example", skills: [{ id: "search" }] };
    const suggested_change = { agent_name: "new agent", agent_card_params: card };
    const earlier = { made_from: null, suggested_change } as unknown as ChangeDetail;
    const draft = { ...proposalDraft(undefined, earlier), skills: "" };
    expect(buildProposal(draft, "team", undefined, earlier)).toMatchObject({
      body: { change: { agent_card_params: { ...card, skills: [] } } },
    });
  });

  it("keeps the existing skills when the field is left blank", () => {
    expect(buildProposal({ ...proposalDraft(agent), skills: " " }, "team", agent)).toEqual({ invalid: "empty" });
  });

  it("keeps explicit clears when revising a rejected or stale edit", () => {
    const clears = { model: null, cost_per_query: null };
    const earlier = { made_from: 2, suggested_change: { litellm_params: clears } } as unknown as ChangeDetail;
    const draft = proposalDraft(agent, earlier);
    expect(draft.model).toBe("");
    expect(draft.cost).toBe("");
    expect(buildProposal(draft, "team", agent, earlier)).toMatchObject({
      body: { made_from: 3, change: { litellm_params: clears } },
    });
  });
});
