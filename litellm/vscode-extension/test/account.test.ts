import { describe, expect, it } from "vitest";
import {
  BUDGET_UNREADABLE,
  bindingBudget,
  budgetLine,
  buildSnapshot,
  fetchAccount,
  parseKeyInfo,
  parseUserInfo,
  statusBarText,
  tooltipLines,
  type BudgetLine,
} from "../src/account";
import type { CredentialLookup, KeySession, SessionAccess } from "../src/session";
import type { SsoSession } from "../src/sso";

const ROOT = "https://litellm.example.com";

const userInfoBody = {
  user_id: "u-1",
  user_info: { user_id: "u-1", user_email: "priya@example.com", spend: 63.4, max_budget: 200, budget_reset_at: "2027-01-01T00:00:00Z" },
  keys: [],
  teams: [
    { team_id: "team-payments", team_alias: "Payments Platform", spend: 900, max_budget: 1000, budget_reset_at: "2027-01-01T00:00:00Z" },
    { team_id: "team-other", team_alias: "Other", spend: 0, max_budget: 5 },
  ],
};

const keyInfoBody = {
  key: "sk-...",
  info: { spend: 9.5, max_budget: 10, budget_reset_at: null, team_id: "team-payments", user_id: "u-1", key_alias: "laptop" },
};

const sso: SsoSession = {
  kind: "sso",
  accessToken: "a",
  refreshToken: "r",
  expiresAt: 0,
  clientId: "c",
  tokenEndpoint: `${ROOT}/token`,
  revocationEndpoint: `${ROOT}/revoke`,
  resource: ROOT,
  userId: "u-1",
  teamId: "team-payments",
  userEmail: "priya@example.com",
  userAlias: undefined,
};

const keySession: KeySession = { kind: "key", apiKey: "sk-virtual" };

const line = (scope: BudgetLine["scope"], spend: number, maxBudget: number | undefined): BudgetLine => ({
  scope,
  name: scope,
  spend,
  maxBudget,
  resetsAt: undefined,
});

describe("bindingBudget", () => {
  it("picks the budget with the least money left", () => {
    expect(bindingBudget([line("user", 63.4, 200), line("team", 900, 1000)])?.scope).toBe("team");
    expect(bindingBudget([line("user", 190, 200), line("team", 900, 1000)])?.scope).toBe("user");
    expect(bindingBudget([line("user", 0, 200), line("team", 0, 1000), line("key", 9.5, 10)])?.scope).toBe("key");
  });

  it("ignores spend with no limit and returns nothing when no budget applies", () => {
    expect(bindingBudget([line("user", 5000, undefined), line("team", 10, 20)])?.scope).toBe("team");
    expect(bindingBudget([line("user", 5000, undefined)])).toBeUndefined();
    expect(bindingBudget([])).toBeUndefined();
  });
});

describe("buildSnapshot", () => {
  it("uses the session's team for an SSO sign-in, names it by its alias, and leaves the personal budget out", () => {
    const snapshot = buildSnapshot(sso, parseUserInfo(userInfoBody), undefined);
    expect(snapshot).toEqual({
      userLabel: "priya@example.com",
      teamName: "Payments Platform",
      budgets: [{ scope: "team", name: "Payments Platform team budget", spend: 900, maxBudget: 1000, resetsAt: "2027-01-01T00:00:00Z" }],
    });
    expect(statusBarText(snapshot)).toBe("LiteLLM $900.00 / $1000");
  });

  it("does not show a personal budget the gateway does not apply to the team's requests", () => {
    const personalTen = {
      ...userInfoBody,
      user_info: { ...userInfoBody.user_info, spend: 9.5, max_budget: 10 },
      teams: [{ team_id: "team-payments", team_alias: "Payments Platform", spend: 20, max_budget: 200 }],
    };
    const teamSession = buildSnapshot(sso, parseUserInfo(personalTen), undefined);
    expect(statusBarText(teamSession)).toBe("LiteLLM $20.00 / $200");
    expect(teamSession.budgets.map((line) => line.scope)).toEqual(["team"]);
    const noTeam = buildSnapshot({ ...sso, teamId: undefined }, parseUserInfo(personalTen), undefined);
    expect(statusBarText(noTeam)).toBe("LiteLLM $9.50 / $10");
  });

  it("adds the key's own budget and takes the team from the key in key mode", () => {
    const snapshot = buildSnapshot(keySession, parseUserInfo(userInfoBody), parseKeyInfo(keyInfoBody));
    expect(snapshot.teamName).toBe("Payments Platform");
    expect(snapshot.budgets.map((budget) => budget.name)).toEqual(["Payments Platform team budget", "Key laptop budget"]);
    expect(statusBarText(snapshot)).toBe("LiteLLM $9.50 / $10");
  });

  it("prefers the rolled-over limit when the gateway reports one", () => {
    const rollover = { ...userInfoBody, teams: [], user_info: { ...userInfoBody.user_info, max_budget: 200, effective_max_budget: 260 } };
    expect(buildSnapshot({ ...sso, teamId: undefined }, parseUserInfo(rollover), undefined).budgets).toEqual([
      expect.objectContaining({ scope: "user", maxBudget: 260 }),
    ]);
  });
});

describe("status bar text and tooltip", () => {
  it("reads like the example in the product spec and just LiteLLM without a budget", () => {
    expect(statusBarText({ userLabel: undefined, teamName: undefined, budgets: [line("user", 63.4, 200)] })).toBe("LiteLLM $63.40 / $200");
    expect(statusBarText({ userLabel: undefined, teamName: undefined, budgets: [line("user", 63.4, undefined)] })).toBe("LiteLLM");
    expect(statusBarText(undefined)).toBe("LiteLLM");
  });

  it("says who is signed in, the team, the budget and reset date, the managed gateway, and the last request's cost", () => {
    const account = buildSnapshot(sso, parseUserInfo(userInfoBody), undefined);
    expect(
      tooltipLines({
        gateway: ROOT,
        organization: "Platform Engineering",
        account,
        lastRequest: { model: "claude-sonnet-4-5", answeredBy: undefined, cost: 0.18006 },
      }),
    ).toEqual([
      "Signed in as priya@example.com",
      "Team: Payments Platform",
      "Budget: Payments Platform team budget: $900.00 of $1000, resets on January 1",
      `Gateway: ${ROOT} (set by Platform Engineering)`,
      "Last request: claude-sonnet-4-5, $0.18",
    ]);
    expect(tooltipLines({ gateway: ROOT, organization: undefined, account: undefined, lastRequest: { model: "m", answeredBy: undefined, cost: undefined } })).toEqual([
      "Signed in to LiteLLM",
      "Your budget could not be read from the gateway",
      `Gateway: ${ROOT}`,
      "Last request: m, cost unknown",
    ]);
  });

  it("says no budget limit applies only when the budget was read and has no limit", () => {
    const unlimited = { userLabel: "priya@example.com", teamName: undefined, budgets: [line("user", 12, undefined)] };
    expect(tooltipLines({ gateway: ROOT, organization: undefined, account: unlimited, lastRequest: undefined })).toContain("No budget limit applies");
    expect(tooltipLines({ gateway: ROOT, organization: undefined, account: undefined, lastRequest: undefined })).toContain(BUDGET_UNREADABLE);
  });

  it("names the model that answered when a fallback answered instead of the one picked", () => {
    const lines = tooltipLines({
      gateway: ROOT,
      organization: undefined,
      account: undefined,
      lastRequest: { model: "copilot-gpt-5", answeredBy: "claude-sonnet-4-5", cost: 0.18 },
    });
    expect(lines.at(-1)).toBe("Last request: claude-sonnet-4-5 instead of copilot-gpt-5, $0.18");
  });

  it("describes a spend with no limit", () => {
    expect(budgetLine(line("user", 12.3, undefined))).toBe("user: $12.30 spent, no limit");
  });
});

const fixedSession = (token: string): SessionAccess => ({
  credential: async (): Promise<CredentialLookup> => ({ kind: "ok", apiKey: token, mode: "sso" }),
  renewAfterRejection: async (): Promise<CredentialLookup> => ({ kind: "signed_out" }),
  endSession: async () => undefined,
});

describe("fetchAccount", () => {
  const answering = (paths: Record<string, unknown>): { readonly fetch: typeof fetch; readonly urls: string[] } => {
    const urls: string[] = [];
    return {
      urls,
      fetch: async (input) => {
        const url = String(input);
        urls.push(url);
        const path = new URL(url).pathname;
        return path in paths ? new Response(JSON.stringify(paths[path])) : new Response('{"detail":"Not Found"}', { status: 404 });
      },
    };
  };

  it("reads /user/info for an SSO session and adds /key/info only for a virtual key", async () => {
    const ssoFetch = answering({ "/user/info": userInfoBody, "/key/info": keyInfoBody });
    const ssoResult = await fetchAccount(ssoFetch.fetch, fixedSession("a"), ROOT, sso);
    expect(ssoFetch.urls).toEqual([`${ROOT}/user/info?user_id=u-1`]);
    expect(ssoResult.kind === "ok" && ssoResult.value.budgets.map((budget) => budget.scope)).toEqual(["team"]);

    const keyFetch = answering({ "/user/info": userInfoBody, "/key/info": keyInfoBody });
    const keyResult = await fetchAccount(keyFetch.fetch, fixedSession("sk"), ROOT, keySession);
    expect(keyFetch.urls).toEqual([`${ROOT}/key/info`, `${ROOT}/user/info?user_id=u-1`]);
    expect(keyResult.kind === "ok" && keyResult.value.budgets.map((budget) => budget.scope)).toEqual(["team", "key"]);
  });

  it("still shows the key's budget when the key has no user row", async () => {
    const result = await fetchAccount(answering({ "/key/info": keyInfoBody }).fetch, fixedSession("sk"), ROOT, keySession);
    expect(result.kind === "ok" && result.value.budgets.map((budget) => budget.scope)).toEqual(["key"]);
  });

  it("never asks /user/info without the caller's own user id, which an admin would answer with every user", async () => {
    const unknownUser = answering({ "/user/info": userInfoBody });
    const result = await fetchAccount(unknownUser.fetch, fixedSession("a"), ROOT, { ...sso, userId: undefined });
    expect(unknownUser.urls).toEqual([]);
    expect(result).toMatchObject({ kind: "failed" });
    const keyWithoutUser = answering({ "/key/info": { info: { ...keyInfoBody.info, user_id: null } }, "/user/info": userInfoBody });
    await fetchAccount(keyWithoutUser.fetch, fixedSession("sk"), ROOT, keySession);
    expect(keyWithoutUser.urls).toEqual([`${ROOT}/key/info`]);
  });

  it("fails when the gateway gives no budget at all", async () => {
    expect(await fetchAccount(answering({}).fetch, fixedSession("a"), ROOT, sso)).toMatchObject({ kind: "failed", status: 404 });
  });
});
