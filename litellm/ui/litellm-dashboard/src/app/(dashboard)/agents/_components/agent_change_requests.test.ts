import { describe, expect, it } from "vitest";

import type { ChangeRequest } from "@/components/networking";

import { buildAgentDataFromForm, parseAgentForForm } from "./agent_config";
import {
  canProposeRole,
  diffProposal,
  proposalAgentName,
  proposalChange,
  proposalDraft,
  proposalKind,
} from "./agent_change_requests";
import { mapAgentEdit } from "./mapper";

const proposal = (overrides: Partial<ChangeRequest> = {}): ChangeRequest => ({
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
  is_create: false,
  out_of_date: false,
  status: "proposed",
  version: null,
  config: { agent_name: "billing-bot" },
  team_id: "team-1",
  created_by: "alice",
  decided_by: null,
  note: null,
  created_at: "2026-12-01T10:00:00Z",
  decided_at: null,
  ...overrides,
});

describe("diffProposal", () => {
  it("ignores key order without hiding nested edits", () => {
    const values = [false, 0, "", "é", ["a", "b"], ["b", "a"], { enabled: false }];
    for (const before of values) {
      for (const after of values) {
        for (const is_public of [false, true]) {
          const params = { model: "m", is_public, options: { value: before, limit: 0 } };
          const proposed = { options: { limit: 0, value: after }, is_public, model: "m" };
          const changes = diffProposal({ litellm_params: proposed }, { litellm_params: params });
          expect(changes).toEqual(
            before === after ? [] : [{ field: "litellm_params", before: params, after: proposed }],
          );
        }
      }
    }
  });

  it("distinguishes stored null parameters from absent keys in both directions", () => {
    const absent = { extra_body: {} };
    const explicit = { extra_body: { retention: null } };
    for (const [before, after] of [
      [absent, explicit],
      [explicit, absent],
    ]) {
      expect(diffProposal({ litellm_params: after }, { litellm_params: before })).toEqual([
        { field: "litellm_params", before, after },
      ]);
    }
  });

  it("shows admin limit drift alongside the proposed fields", () => {
    const config = {
      agent_name: "billing-bot-v2",
      agent_card_params: { name: "Billing", url: "https://billing.example.com" },
      litellm_params: { model: "gpt-4o" },
      tpm_limit: 500,
    };
    const live = {
      agent_name: "billing-bot",
      tpm_limit: 1000,
      agent_card_params: { url: "https://billing.example.com", name: "Billing" },
      litellm_params: { model: "gpt-4o" },
    };

    expect(diffProposal(config, live)).toEqual([
      { field: "agent_name", before: "billing-bot", after: "billing-bot-v2" },
      { field: "tpm_limit", before: 1000, after: 500 },
    ]);
  });

  it("keeps token pricing and generation limits visible while masking credentials inside arrays", () => {
    const params = {
      input_cost_per_token: 0.001,
      max_tokens: 500,
      providers: [{ access: "fake-access", apiKey: "fake-key", headers: { custom: "fake-header" } }],
    };
    const hidden = "REDACTED_BY_LITELM";
    expect(diffProposal({ litellm_params: params }, null)).toEqual([
      {
        field: "litellm_params",
        before: null,
        after: { ...params, providers: [{ access: hidden, apiKey: hidden, headers: hidden }] },
      },
    ]);
  });

  it.each([
    ["max_output_tokens", 128, 512],
    ["cache_read_input_token_cost", 0.001, 0.002],
  ] as const)("shows numeric %s changes without unmasking credentials", (key, before, after) => {
    const live = { [key]: before, access_token: 123 };
    const proposed = { [key]: after, access_token: 456 };
    expect(diffProposal({ litellm_params: proposed }, { litellm_params: live })).toEqual([
      {
        field: "litellm_params",
        before: { [key]: before, access_token: "REDACTED_BY_LITELM" },
        after: { [key]: after, access_token: "REDACTED_BY_LITELM" },
      },
    ]);
  });

  it("shows a change to the card's authenticated extension flag", () => {
    const live = { supportsAuthenticatedExtendedCard: false };
    const proposed = { supportsAuthenticatedExtendedCard: true };

    expect(diffProposal({ agent_card_params: proposed }, { agent_card_params: live })).toEqual([
      { field: "agent_card_params", before: live, after: proposed },
    ]);
  });

  it("ignores missing optional card defaults and empty headers", () => {
    const config = { agent_name: "a", agent_card_params: { name: "A", iconUrl: null }, static_headers: null };
    const live = { agent_name: "a", agent_card_params: { name: "A" } };

    expect(diffProposal(config, live)).toEqual([]);
  });

  it("says the values are hidden when a secret is redacted on both sides", () => {
    const params = { model: "gpt-4o", api_key: "REDACTED_BY_LITELM" };

    expect(diffProposal({ litellm_params: params }, { litellm_params: params })).toEqual([
      { field: "litellm_params", before: params, after: params, hidden: true },
    ]);
    expect(
      diffProposal(
        { static_headers: { Authorization: "REDACTED_BY_LITELM" } },
        { static_headers: { Authorization: "REDACTED_BY_LITELM" } },
      ),
    ).toMatchObject([{ field: "static_headers", hidden: true }]);
  });

  it("shows a plain diff when a redacted field also differs, and no notice for a field that holds no secrets", () => {
    const live = { litellm_params: { model: "gpt-4", api_key: "REDACTED_BY_LITELM" } };
    const config = { litellm_params: { model: "gpt-4o", api_key: "REDACTED_BY_LITELM" } };

    expect(diffProposal(config, live)).toMatchObject([{ field: "litellm_params", hidden: undefined }]);
    const card = { agent_card_params: { description: "REDACTED_BY_LITELM" } };
    expect(diffProposal(card, card)).toEqual([]);
  });

  it("only shows the rename when the writer and proposal agree on is_public", () => {
    const litellm_params = { model: "m", is_public: false };
    const live = { agent_name: "old", litellm_params };
    expect(diffProposal({ agent_name: "new", litellm_params }, live)).toEqual([
      { field: "agent_name", before: "old", after: "new" },
    ]);
  });

  it("treats empty params and no params as the same", () => {
    expect(diffProposal({ litellm_params: {} }, { litellm_params: null })).toEqual([]);
  });

  it("shows stored is_public changes and removals in both directions", () => {
    const values = [{ model: "m" }, { model: "m", is_public: false }, { model: "m", is_public: true }];
    for (const before of values) {
      for (const after of values) {
        expect(diffProposal({ litellm_params: after }, { litellm_params: before })).toEqual(
          before === after ? [] : [{ field: "litellm_params", before, after }],
        );
      }
    }
  });

  it("shows every set field of a new agent against nothing", () => {
    expect(diffProposal({ agent_name: "new-bot", litellm_params: { model: "gpt-4o" } }, null)).toEqual([
      { field: "agent_name", before: null, after: "new-bot" },
      { field: "litellm_params", before: null, after: { model: "gpt-4o" } },
    ]);
  });

  it("has no field changes for a delete proposal", () => {
    expect(diffProposal(null, { agent_name: "billing-bot" })).toEqual([]);
  });
});

describe("admin edits after opening Cost Configuration", () => {
  const settings = { guardrails: ["pii"], extra_body: { locale: "en" } };
  const edit = (price: number, changes: { description?: string; cost_per_query?: string }) => {
    const agent = {
      agent_id: "agent-1",
      agent_name: "billing",
      agent_card_params: {},
      object_permission: null,
      litellm_params: { ...settings, cost_per_query: price },
    };
    const options = {
      dynamicInfo: undefined,
      mountedPanels: ["basic", "cost"],
      appliedDiscoveredSelection: null,
      isDirty: (name: string) => name in changes,
    };
    return mapAgentEdit({ ...parseAgentForForm(agent), ...changes }, agent, options);
  };

  it.each([0, 0.25])("omits unchanged settings when the price is %s", (price) => {
    const payload = edit(price, { description: "Updated" });
    expect(payload).toMatchObject({ agent_card_params: { description: "Updated" } });
    expect(payload).not.toHaveProperty("litellm_params");
  });

  it("keeps unrelated settings when setting or clearing a price", () => {
    expect(edit(0.25, { cost_per_query: "0" })).toMatchObject({ litellm_params: { ...settings, cost_per_query: 0 } });
    const cleared = edit(0, { cost_per_query: "" });
    expect(cleared).toMatchObject({ litellm_params: settings });
    expect(cleared).not.toHaveProperty("litellm_params.cost_per_query");
  });
});

describe("proposalDraft", () => {
  const rejected = proposal({
    status: "rejected",
    config: {
      agent_name: "billing-v2",
      agent_card_params: {
        name: "Billing",
        url: "https://proxy.example/a2a/agent-1",
        description: "New description",
        capabilities: { streaming: false },
      },
      litellm_params: { model: "REDACTED_BY_LITELM", api_key: "hidden", cost_per_query: 0, make_public: true },
      static_headers: { authorization: "hidden" },
    },
  });

  it("recovers only editable fields, excluding credentials and the proxy's substitute URL", () => {
    const expected = {
      team_id: "team-1",
      agent_name: "billing-v2",
      name: "Billing",
      description: "New description",
      streaming: false,
      cost_per_query: 0,
    };
    expect(proposalDraft(rejected)).toStrictEqual(expected);
  });

  it.each(["cost_per_query", "input_cost_per_token", "output_cost_per_token"])(
    "keeps a zero %s without adding omitted prices when resubmitting a rejected create",
    (field) => {
      const prices = { [field]: 0 };
      const draft = proposalDraft({ ...rejected, is_create: true, config: { litellm_params: prices } });
      expect(buildAgentDataFromForm(draft).litellm_params).toStrictEqual(prices);
    },
  );

  it("restores guardrails, tracing and session budgets only when revising a creation", () => {
    const settings = {
      guardrails: ["pii"],
      require_trace_id_on_calls_to_agent: true,
      require_trace_id_on_calls_by_agent: true,
      max_iterations: 10,
      max_budget_per_session: 2,
    };
    const config = { litellm_params: { ...settings, api_key: "hidden" } };
    expect(proposalDraft({ ...rejected, config, is_create: true })).toEqual({ ...settings, team_id: "team-1" });
    expect(proposalDraft({ ...rejected, config })).toEqual({ team_id: "team-1" });
  });

  it.each(["rejected", "withdrawn"] as const)("recovers disabled streaming from a %s edit", (status) => {
    const live = { agent_card_params: { capabilities: { streaming: true, pushNotifications: true } } };
    const config = { agent_card_params: { capabilities: { pushNotifications: true } } };
    const revision = proposal({ status, config });
    const draft = proposalDraft(revision, live);
    expect(draft.streaming).toBe(false);
    expect(proposalDraft({ ...revision, out_of_date: true }, live)).not.toHaveProperty("streaming");
  });

  it("keeps the team but starts from the live settings if someone has edited the agent since", () => {
    expect(proposalDraft({ ...rejected, out_of_date: true })).toStrictEqual({ team_id: "team-1" });
  });
});

describe("proposalKind", () => {
  it("is a delete when the snapshot has no config", () => {
    expect(proposalKind(proposal({ config: null }))).toBe("delete");
  });

  it("distinguishes creates from edits to unversioned agents", () => {
    expect(proposalKind(proposal({ made_from: 0, is_create: false }))).toBe("update");
    expect(proposalKind(proposal({ made_from: 0, is_create: true }))).toBe("create");
  });
});

describe("proposalAgentName", () => {
  it("prefers the proposed name, then the live name, then the resource id", () => {
    expect(proposalAgentName(proposal({ config: { agent_name: "renamed" } }), { agent_name: "billing-bot" })).toBe(
      "renamed",
    );
    expect(proposalAgentName(proposal({ config: null }), { agent_name: "billing-bot" })).toBe("billing-bot");
    expect(proposalAgentName(proposal({ config: null }), undefined)).toBe("agent-1");
  });
});

describe("proposalChange", () => {
  const form = {
    agent_name: "billing-bot",
    agent_card_params: { name: "Billing" },
    litellm_params: { model: "gpt-4o" },
    team_id: "team-1",
    object_permission: { models: ["gpt-4o"] },
    tpm_limit: 100,
    identity: null,
  };

  it("sends a new agent's proposable fields and nothing an admin owns", () => {
    expect(proposalChange(form)).toEqual({
      agent_name: "billing-bot",
      agent_card_params: { name: "Billing" },
      litellm_params: { model: "gpt-4o" },
    });
  });

  it("sends an update's changed fields only", () => {
    const live = {
      agent_name: "billing-bot",
      agent_card_params: { name: "Billing" },
      litellm_params: { model: "gpt-4" },
    };

    expect(proposalChange(form, live)).toEqual({ litellm_params_patch: { model: "gpt-4o" } });
  });

  it("leaves the writer to preserve hidden parameters", () => {
    const live = {
      agent_name: "billing-bot",
      agent_card_params: { name: "Billing" },
      litellm_params: { model: "gpt-4", guardrails: ["pii"], api_key: "REDACTED_BY_LITELM" },
    };

    expect(proposalChange(form, live)).toEqual({
      litellm_params_patch: { model: "gpt-4o" },
    });
  });

  it("does not propose a card the form only normalised", () => {
    const live = { agent_name: "billing-bot", agent_card_params: { name: "Billing", description: "Bills" } };
    const normalised = {
      agent_name: "billing-bot",
      agent_card_params: {
        name: "Billing",
        description: "Bills",
        url: "",
        capabilities: { streaming: false },
        skills: [],
      },
    };

    expect(proposalChange(normalised, live)).toEqual({});
  });

  it("sends only the edited card keys so the writer can preserve concurrent edits", () => {
    const live = { agent_card_params: { name: "Billing", securitySchemes: { key: {} }, skills: [{ id: "pay" }] } };
    const edited = { agent_card_params: { name: "Billing", description: "New", skills: [{ id: "pay" }] } };

    expect(proposalChange(edited, live)).toEqual({ agent_card_patch: { description: "New" } });
  });

  it("keeps explicit clears and only the edited capability", () => {
    const live = {
      agent_card_params: {
        description: "Bills",
        skills: [{ id: "pay" }],
        capabilities: { streaming: true, pushNotifications: true },
      },
    };
    const edited = { agent_card_params: { description: "", skills: [], capabilities: { streaming: false } } };

    expect(proposalChange(edited, live)).toStrictEqual({ agent_card_patch: edited.agent_card_params });
  });

  it("sends nothing when the form matches the live agent", () => {
    const live = {
      agent_name: "billing-bot",
      agent_card_params: { name: "Billing" },
      litellm_params: { model: "gpt-4o" },
    };

    expect(proposalChange(form, live)).toEqual({});
  });
});

describe("canProposeRole", () => {
  it("is true for an internal user and false for admins and view-only users", () => {
    expect(canProposeRole("Internal User")).toBe(true);
    expect(canProposeRole("internal_user")).toBe(true);
    expect(canProposeRole("Internal Viewer")).toBe(false);
    expect(canProposeRole("proxy_admin")).toBe(false);
    expect(canProposeRole(undefined)).toBe(false);
  });
});
