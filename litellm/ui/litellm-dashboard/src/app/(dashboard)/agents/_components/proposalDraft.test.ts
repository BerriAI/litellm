import { describe, expect, it } from "vitest";
import { buildProposal, type EditableAgent, proposalDraft, typed } from "./proposalDraft";

const agent: EditableAgent = {
  agent_name: "catalog",
  agent_id: "agent-a",
  agent_card_params: { description: "before", url: "https://proxy.example/a2a/a", skills: [] },
  litellm_params: { model: "original", cost_per_query: 1, extra_body: { keep: true } },
  version: 3,
};

describe("proposal drafts", () => {
  it("keeps what the member typed when the agent moves on, and follows the agent everywhere else", () => {
    const shown = proposalDraft(agent);
    const edits = typed(typed({}, shown, "description", "mine"), shown, "model", "other");
    const movedCard = { ...agent.agent_card_params, description: "theirs" };
    const moved = { ...agent, version: 4, agent_card_params: movedCard, litellm_params: { model: "newer" } };

    const draft = { ...proposalDraft(moved), ...typed(edits, shown, "model", "original") };

    expect(draft.description).toBe("mine");
    expect(draft.model).toBe("newer");
    expect(buildProposal(draft, "team", moved)).toEqual({
      body: {
        resource_type: "agent",
        resource_id: "agent-a",
        team_id: "team",
        made_from: 4,
        change: { agent_card_params: { description: "mine" } },
      },
    });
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
    };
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
    };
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
    const earlier = { made_from: null, suggested_change };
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
    const earlier = { made_from: null, suggested_change };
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
    const earlier = { made_from: 2, suggested_change: { litellm_params: clears } };
    const draft = proposalDraft(agent, earlier);
    expect(draft.model).toBe("");
    expect(draft.cost).toBe("");
    expect(buildProposal(draft, "team", agent, earlier)).toMatchObject({
      body: { made_from: 3, change: { litellm_params: clears } },
    });
  });

  it.each(["litellm_params", "static_headers", "extra_headers"])("sends a cleared %s section again", (section) => {
    const earlier = { suggested_change: { [section]: null } };
    const built = buildProposal(proposalDraft(agent, earlier), "team", agent, earlier);
    expect(built).toMatchObject({ body: { change: { [section]: null } } });
  });

  it("rejects a model typed beside cleared provider settings", () => {
    const earlier = { suggested_change: { litellm_params: null } };
    const draft = { ...proposalDraft(agent, earlier), model: "other" };
    expect(buildProposal(draft, "team", agent, earlier)).toEqual({ invalid: "options" });
  });

  it("keeps the description of a revised new agent cleared", () => {
    const card = { name: "new agent", description: "find items", url: "https://catalog.example" };
    const earlier = { suggested_change: { agent_name: "new agent", agent_card_params: card } };
    const draft = { ...proposalDraft(undefined, earlier), description: "" };
    expect(buildProposal(draft, "team", undefined, earlier)).toMatchObject({
      body: { change: { agent_card_params: { description: "" } } },
    });
  });

  it("sends only the description, whatever else the agent has stored", () => {
    const costs = [undefined, null, 0, 1.5, -1, "0.5", "REDACTED", true, { per: 1 }, [2], 2 ** 60];
    const models = [undefined, null, "", "gpt-5", "REDACTED", 7, { name: "m" }];
    const skills = [undefined, null, [], "REDACTED", [1], [{ id: 2 ** 60 }]];
    const params = costs.flatMap((cost_per_query) => models.map((model) => ({ cost_per_query, model })));
    const cards = skills.map((list) => ({ description: "before", url: "REDACTED", skills: list }));
    const stored = [null, {}, { extra_body: { big: 2 ** 60 } }, ...params].flatMap((litellm_params) =>
      [null, {}, { description: 5 }, ...cards].map((agent_card_params) => ({ litellm_params, agent_card_params })),
    );

    const changes = stored.map((sections) => {
      const odd = { ...agent, ...sections };
      const built = buildProposal({ ...proposalDraft(odd), description: "after" }, "team", odd);
      return "body" in built ? built.body.change : built;
    });

    const only = { agent_card_params: { description: "after" } };
    expect(changes).toEqual(stored.map(() => only));
  });

  it("clears every provider setting while the model and cost are left alone", () => {
    const draft = { ...proposalDraft(agent), options: "null" };
    expect(buildProposal(draft, "team", agent)).toMatchObject({ body: { change: { litellm_params: null } } });
  });

  it("refuses a number the browser cannot hold in an earlier proposal's settings", () => {
    const earlier = { suggested_change: { litellm_params: { extra_body: { id: 2 ** 60 } } } };
    const draft = proposalDraft(agent, earlier);
    expect(buildProposal(draft, "team", agent, earlier)).toEqual({ invalid: "options" });
  });
});
