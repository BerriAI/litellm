import { describe, expect, it } from "vitest";

import type { ChangeRequest } from "@/components/networking";

import { diffProposal, proposalAgentName, proposalKind } from "./agent_change_requests";

const proposal = (overrides: Partial<ChangeRequest> = {}): ChangeRequest => ({
  id: "cr-1",
  resource_type: "agent",
  resource_id: "agent-1",
  made_from: 1,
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
  it("ignores key order and list metadata without hiding nested edits", () => {
    const values = [false, 0, "", "é", ["a", "b"], ["b", "a"], { enabled: false }];
    for (const before of values) {
      for (const after of values) {
        const params = { model: "m", options: { value: before, limit: 0 } };
        const proposed = { options: { limit: 0, unset: null, value: after }, model: "m" };
        for (const is_public of [false, true]) {
          const changes = diffProposal({ litellm_params: proposed }, { litellm_params: { is_public, ...params } });
          expect(changes).toEqual(
            before === after ? [] : [{ field: "litellm_params", before: params, after: proposed }],
          );
        }
      }
    }
  });

  it("lists only the proposable fields whose value differs from the live agent", () => {
    const config = {
      agent_name: "billing-bot-v2",
      agent_card_params: { name: "Billing", url: "https://billing.example.com" },
      litellm_params: { model: "gpt-4o" },
      tpm_limit: 500,
    };
    const live = {
      agent_name: "billing-bot",
      agent_card_params: { url: "https://billing.example.com", name: "Billing" },
      litellm_params: { model: "gpt-4o" },
    };

    expect(diffProposal(config, live)).toEqual([
      { field: "agent_name", before: "billing-bot", after: "billing-bot-v2" },
    ]);
  });

  it("treats a null value and a missing key as the same", () => {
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

  it.each([
    ["the same params", { model: "m" }, { model: "m", is_public: false }],
    ["empty params", {}, { is_public: false }],
    ["no params", null, { is_public: true }],
  ])("ignores the is_public flag the agent list adds, against %s", (_name, proposed, listed) => {
    const live = { agent_name: "a", litellm_params: listed };

    expect(diffProposal({ agent_name: "a", litellm_params: proposed }, live)).toEqual([]);
  });

  it("treats empty params and no params as the same", () => {
    expect(diffProposal({ litellm_params: {} }, { litellm_params: null })).toEqual([]);
  });

  it("shows the live params without the list's is_public flag when the params change", () => {
    const live = { litellm_params: { model: "m", is_public: false } };

    expect(diffProposal({ litellm_params: { model: "m2" } }, live)).toEqual([
      { field: "litellm_params", before: { model: "m" }, after: { model: "m2" } },
    ]);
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

describe("proposalKind", () => {
  const live = new Set(["agent-1"]);

  it("is a delete when the snapshot has no config", () => {
    expect(proposalKind(proposal({ config: null }), live)).toBe("delete");
  });

  it("is an update when the agent is live and a create when it is not", () => {
    expect(proposalKind(proposal(), live)).toBe("update");
    expect(proposalKind(proposal({ resource_id: "agent-2" }), live)).toBe("create");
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
