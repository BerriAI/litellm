import { describe, expect, it } from "vitest";
import { buildProposal, managed, type ManagedAgent, proposalDraft } from "./proposalDraft";
import type { ChangeDetail } from "./changeRequests";
import { stringifyChangeJson } from "./changeJson";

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
    ["options", '{"identity":true}'],
    ["headers", '{"bad":12}'],
    ["forward", '["ok",null]'],
    ["skills", "{bad json"],
  ])("reports the specific invalid field %s", (field, input) => {
    expect(buildProposal({ ...proposalDraft(agent), [field]: input }, "team", agent)).toEqual({ invalid: field });
  });

  it("serializes nested numbers without interpreting numbers inside strings or user keys", () => {
    const values = '[1.0,1,1e5,-0.0,9007199254740993,false,null,"1.0",{"rawJSON":"2.0"}]';
    const options = `{"extra_body":{"items":${values}}}`;
    const result = buildProposal({ ...proposalDraft(agent), options, cost: "0.0" }, "team", agent);
    expect(stringifyChangeJson(result)).toContain(`"items":${values}`);
    expect(stringifyChangeJson(result)).toContain('"cost_per_query":0.0');
  });

  it("reopens only the author's edit on the new base, not the old configuration", () => {
    const earlier = {
      made_from: 3,
      config: { litellm_params: { model: "obsolete" } },
      suggested_change: { agent_card_params: { description: "new" } },
    } as ChangeDetail;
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

  it("keeps explicit clears when revising a rejected or stale edit", () => {
    const clears = { model: null, cost_per_query: null };
    const earlier = { made_from: 2, suggested_change: { litellm_params: clears } } as ChangeDetail;
    const draft = proposalDraft(agent, earlier);
    expect(draft.model).toBe("");
    expect(draft.cost).toBe("");
    expect(buildProposal(draft, "team", agent, earlier)).toMatchObject({
      body: { made_from: 3, change: { litellm_params: clears } },
    });
  });
});
