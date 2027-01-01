import { describe, expect, it, vi } from "vitest";

import type { CredentialItem } from "@/components/networking";

import {
  ConfigFileModelsError,
  claudeSubscriptionCommand,
  claudeSubscriptionExpiry,
  disconnectClaudeSubscription,
  newSetupTokenInfo,
} from "./claude_subscription";

const NOW = new Date("2030-01-01T00:00:00Z");

const credential = (authType: string, expiresAt?: string): CredentialItem => ({
  credential_name: "work",
  credential_values: { anthropic_auth_type: authType },
  credential_info: { custom_llm_provider: "anthropic", claude_subscription_expires_at: expiresAt },
});

describe("claudeSubscriptionCommand", () => {
  it("points the command at this proxy", () => {
    expect(claudeSubscriptionCommand("connect", "https://proxy.example.com/llm")).toBe(
      "lite --base-url https://proxy.example.com/llm claude connect",
    );
  });

  it.each([
    ["team/work", "team/work"],
    ["my work; rm x", "'my work; rm x'"],
    ["mateo's $(id)", `'mateo'\\''s $(id)'`],
    ["-work", "-- -work"],
  ])("passes the credential name %s as one shell word", (name, word) => {
    expect(claudeSubscriptionCommand("reconnect", "https://p", name)).toBe(
      `lite --base-url https://p claude reconnect ${word}`,
    );
  });
});

describe("claudeSubscriptionExpiry", () => {
  it.each([
    ["2030-01-02T00:00:00+00:00", "active"],
    ["2030-01-01T00:00:00+00:00", "expired"],
  ])("reads an expiry of %s as %s", (expiresAt, status) => {
    expect(claudeSubscriptionExpiry(credential("claude_subscription", expiresAt), NOW)).toEqual({
      status,
      expiresAt: new Date(expiresAt),
    });
  });

  it.each([
    ["no recorded expiry", credential("claude_subscription")],
    ["an unreadable expiry", credential("claude_subscription", "soon")],
    ["another kind of credential", credential("api_key", "2030-01-02T00:00:00+00:00")],
  ])("shows nothing for %s", (_case, item) => {
    expect(claudeSubscriptionExpiry(item, NOW)).toBeNull();
  });
});

describe("newSetupTokenInfo", () => {
  it("expires a newly pasted setup token a year from now", () => {
    const values = { anthropic_auth_type: "claude_subscription", api_key: "<setup-token>" };

    expect(newSetupTokenInfo(values, NOW)).toEqual({ claude_subscription_expires_at: "2031-01-01T00:00:00.000Z" });
  });

  it.each([
    ["a masked token that was not replaced", { anthropic_auth_type: "claude_subscription", api_key: "ab****yz" }],
    ["a token read from the environment", { anthropic_auth_type: "claude_subscription", api_key: "os.environ/TOKEN" }],
    ["no token", { anthropic_auth_type: "claude_subscription" }],
    ["an API key", { api_key: "<api-key>" }],
  ])("records nothing for %s", (_case, values) => {
    expect(newSetupTokenInfo(values, NOW)).toEqual({});
  });
});

describe("disconnectClaudeSubscription", () => {
  const deployment = (id: string, credentialName?: string) => ({
    model_info: { id },
    litellm_params: { litellm_credential_name: credentialName },
  });
  const connected: CredentialItem = {
    ...credential("claude_subscription"),
    credential_info: { claude_subscription_model_ids: ["listed", "unlisted"] },
  };
  const gatewayWith = (deleteModel: (id: string) => Promise<unknown>) => {
    const calls: string[] = [];
    return {
      calls,
      listDeployments: async () => [
        deployment("listed", "work"),
        deployment("added-by-hand", "work"),
        deployment("other-account", "home"),
        deployment("metered"),
      ],
      deleteModel: vi.fn(async (id: string) => {
        calls.push(`model ${id}`);
        await deleteModel(id);
      }),
      deleteCredential: async (name: string) => {
        calls.push(`credential ${name}`);
      },
    };
  };

  it("deletes the credential's listed and recorded models once each, then the credential", async () => {
    const gateway = gatewayWith(async () => undefined);

    await disconnectClaudeSubscription(connected, gateway);

    expect(gateway.calls).toEqual(["model listed", "model added-by-hand", "model unlisted", "credential work"]);
  });

  it("carries on when a recorded model is already gone", async () => {
    const gateway = gatewayWith(async (id) => {
      if (id === "unlisted") throw new Error("{'error': 'Model with id=unlisted not found in db'}");
    });

    await disconnectClaudeSubscription(connected, gateway);

    expect(gateway.calls.at(-1)).toBe("credential work");
  });

  it("leaves a recorded model that no longer uses the credential", async () => {
    const gateway = gatewayWith(async () => undefined);
    const moved: CredentialItem = {
      ...connected,
      credential_info: { claude_subscription_model_ids: ["listed", "other-account", "metered", "unlisted"] },
    };

    await disconnectClaudeSubscription(moved, gateway);

    expect(gateway.calls).toEqual(["model listed", "model added-by-hand", "model unlisted", "credential work"]);
  });

  it("deletes nothing when a model defined in config.yaml uses the credential", async () => {
    const gateway = {
      ...gatewayWith(async () => undefined),
      listDeployments: async () => [
        { ...deployment("listed", "work"), model_name: "db-haiku", model_info: { id: "listed", db_model: true } },
        {
          ...deployment("in-file", "work"),
          model_name: "config-haiku",
          model_info: { id: "in-file", db_model: false },
        },
        {
          ...deployment("other-file", "home"),
          model_name: "home-haiku",
          model_info: { id: "other-file", db_model: false },
        },
      ],
    };

    await expect(disconnectClaudeSubscription(connected, gateway)).rejects.toEqual(
      new ConfigFileModelsError(["config-haiku"]),
    );
    expect(gateway.calls).toEqual([]);
  });

  it("keeps the credential when a model cannot be deleted", async () => {
    const gateway = gatewayWith(async () => {
      throw new Error("Database is unavailable");
    });

    await expect(disconnectClaudeSubscription(connected, gateway)).rejects.toThrow("Database is unavailable");
    expect(gateway.calls).toEqual(["model listed"]);
  });
});
