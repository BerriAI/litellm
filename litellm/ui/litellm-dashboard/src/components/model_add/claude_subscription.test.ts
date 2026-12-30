import { describe, expect, it } from "vitest";

import type { CredentialItem } from "@/components/networking";

import { claudeSubscriptionCommand, claudeSubscriptionExpiry } from "./claude_subscription";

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
