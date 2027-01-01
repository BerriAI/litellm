import { describe, expect, it } from "vitest";
import type { KeyResponse, Team } from "@/components/key_team_helpers/key_list";
import {
  deriveAccessibleModels,
  formatSpendBudget,
  formatUsd,
  summarizeWorkspaceKeys,
  summarizeWorkspaceTeams,
} from "./nonAdminWorkspace";

const makeTeam = (overrides: Partial<Team> = {}): Team => ({
  team_id: "team-1",
  team_alias: "Platform Engineering",
  models: ["gpt-4o", "claude-sonnet-4-5"],
  max_budget: 250,
  budget_duration: null,
  tpm_limit: null,
  rpm_limit: null,
  organization_id: "",
  created_at: "2026-01-01T00:00:00Z",
  keys: [],
  members_with_roles: [{ user_id: "u1", role: "user", user_email: "dev@example.com" }],
  spend: 12.5,
  ...overrides,
});

const makeKey = (overrides: Partial<KeyResponse> = {}): KeyResponse =>
  ({
    token: "key-token-1",
    key_name: "masked-prefix-1",
    key_alias: "dev-local-key",
    spend: 3.4,
    max_budget: 25,
    team_id: "team-1",
    ...overrides,
  }) as KeyResponse;

describe("nonAdminWorkspace helpers", () => {
  it("formats USD amounts and spend/budget strings cleanly", () => {
    expect(formatUsd(0)).toBe("$0.00");
    expect(formatUsd(12.345)).toBe("$12.35");
    expect(formatUsd(null)).toBe("$0.00");
    expect(formatSpendBudget(4.5, 100)).toBe("$4.50 / $100.00");
    expect(formatSpendBudget(4.5, null)).toBe("$4.50");
  });

  it("uses server-resolved userModels and attaches matching team names without duplicates", () => {
    const teams = [
      makeTeam({ team_id: "t1", team_alias: "Platform", models: ["gpt-4o", "claude-sonnet-4-5"] }),
      makeTeam({ team_id: "t2", team_alias: "Growth", models: ["gpt-4o", "gemini-2.5-pro"] }),
    ];

    const result = deriveAccessibleModels(["gpt-4o", "claude-sonnet-4-5", "gemini-2.5-pro", "gpt-4o"], teams);

    expect(result).toEqual([
      { name: "gpt-4o", teamNames: ["Platform", "Growth"] },
      { name: "claude-sonnet-4-5", teamNames: ["Platform"] },
      { name: "gemini-2.5-pro", teamNames: ["Growth"] },
    ]);
  });

  it("omits uncallable team access-group names when /models returns expanded callable models", () => {
    const teams = [makeTeam({ team_id: "t1", team_alias: "Platform", models: ["prod-access-group", "gpt-4o"] })];

    const result = deriveAccessibleModels(["gpt-4o", "claude-sonnet-4-5", "claude-haiku-4-5"], teams);

    expect(result).toEqual([
      { name: "gpt-4o", teamNames: ["Platform"] },
      { name: "claude-sonnet-4-5", teamNames: [] },
      { name: "claude-haiku-4-5", teamNames: [] },
    ]);
  });

  it("falls back to explicit team models when userModels is empty and supports wildcard teams", () => {
    const explicitTeam = [makeTeam({ team_alias: "Platform", models: ["gpt-4o", "all-proxy-models"] })];
    const wildcardTeam = [makeTeam({ models: ["all-proxy-models"] })];

    expect(deriveAccessibleModels([], explicitTeam)).toEqual([{ name: "gpt-4o", teamNames: ["Platform"] }]);
    expect(deriveAccessibleModels(["gpt-4o", "claude-haiku-4-5"], wildcardTeam)).toEqual([
      { name: "gpt-4o", teamNames: [] },
      { name: "claude-haiku-4-5", teamNames: [] },
    ]);
    expect(deriveAccessibleModels(["gpt-4o-mini"], [])).toEqual([{ name: "gpt-4o-mini", teamNames: [] }]);
  });

  it("resolves team aliases on keys instead of exposing raw team IDs", () => {
    const teams = [makeTeam({ team_id: "uuid-team-1", team_alias: "Platform Engineering" })];
    const prodKeyInput = { token: "tok-1", key_alias: "prod-key", key_name: "key-abc", team_id: "uuid-team-1" };
    const unnamedKeyInput = {
      token: "tok-2",
      key_alias: "",
      key_name: "key-xyz",
      team_id: "unknown-uuid",
      max_budget: null,
    };
    const keys = [makeKey(prodKeyInput), makeKey(unnamedKeyInput)];

    const summarized = summarizeWorkspaceKeys(keys, teams);

    expect(summarized).toEqual([
      {
        id: "tok-1",
        displayName: "prod-key",
        maskedKey: "key-abc",
        teamName: "Platform Engineering",
        spend: 3.4,
        maxBudget: 25,
      },
      {
        id: "tok-2",
        displayName: "key-xyz",
        maskedKey: null,
        teamName: null,
        spend: 3.4,
        maxBudget: null,
      },
    ]);
  });

  it("identifies Team Admin vs Member role and model counts per team", () => {
    const platformTeamInput = {
      team_id: "t1",
      team_alias: "Platform Engineering",
      models: ["gpt-4o", "gpt-4o-mini"],
      members_with_roles: [{ user_id: "maya", role: "admin", user_email: "maya@example.com" }],
    };
    const sharedTeamInput = {
      team_id: "t2",
      team_alias: "Shared Access",
      models: ["all-proxy-models"],
      members_with_roles: [{ user_id: "maya", role: "user", user_email: "maya@example.com" }],
    };
    const teams = [makeTeam(platformTeamInput), makeTeam(sharedTeamInput)];

    expect(summarizeWorkspaceTeams(teams, "maya")).toEqual([
      {
        teamId: "t1",
        teamName: "Platform Engineering",
        isTeamAdmin: true,
        hasAllProxyModels: false,
        modelCount: 2,
        spend: 12.5,
        maxBudget: 250,
      },
      {
        teamId: "t2",
        teamName: "Shared Access",
        isTeamAdmin: false,
        hasAllProxyModels: true,
        modelCount: 0,
        spend: 12.5,
        maxBudget: 250,
      },
    ]);
  });
});
