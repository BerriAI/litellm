import { APIConnectionError, APIConnectionTimeoutError, APIError, APIUserAbortError } from "openai";
import { describe, expect, it } from "vitest";
import {
  budgetNamedIn,
  keyRejectedNotice,
  sessionEndedNotice,
  fallbackWarning,
  classifyHttpFailure,
  classifyThrown,
  copilotProblemAmong,
  describeFailure,
  fallbackErrorsIn,
  reportedFallbackWarning,
  type FailureContext,
  type GatewayFailure,
  type NamedBudget,
} from "../src/failures";
import { Commands } from "../src/ids";

const envelope = (message: string, type: string, code: number): string => JSON.stringify({ error: { message, type, param: null, code: String(code) } });

const NOT_CONNECTED = "User 'u-1' (the owner of this key) has not connected GitHub Copilot for 'copilot-seat'.";
const REJECTED =
  "GitHub rejected the GitHub Copilot connection for credential 'copilot-seat'. Reconnect GitHub Copilot for credential 'copilot-seat' in the LiteLLM UI (LLM Credentials)";

const context: FailureContext = {
  model: "claude-sonnet-4-5",
  gateway: "https://litellm.example.com",
  teamName: "Payments Platform",
  budgetResets: { user: "2027-01-01T00:00:00Z" },
  noCopilotSeat: false,
};

describe("classifyHttpFailure", () => {
  it("maps each gateway error the extension has a fix for", () => {
    const cases: readonly (readonly [number, string, GatewayFailure])[] = [
      [401, envelope("Authentication Error - Expired Key", "expired_key", 401), { kind: "signed_out", cause: "expired_key", reason: "Authentication Error - Expired Key" }],
      [
        401,
        envelope("Authentication Error, Invalid proxy server token passed", "auth_error", 401),
        { kind: "signed_out", cause: "auth_error", reason: "Authentication Error, Invalid proxy server token passed" },
      ],
      [401, envelope(NOT_CONNECTED, "authentication_error", 401), { kind: "copilot_not_connected", credential: "copilot-seat", rejected: false }],
      [401, envelope(REJECTED, "authentication_error", 401), { kind: "copilot_not_connected", credential: "copilot-seat", rejected: true }],
      [
        422,
        envelope("Budget has been exceeded! Current cost: 200.0, Max budget: 200.0", "budget_exceeded", 422),
        { kind: "budget_exceeded", budget: undefined, spend: 200, maxBudget: 200 },
      ],
      [
        429,
        envelope("Budget has been exceeded! Current cost: 63.4, Max budget: 50", "budget_exceeded", 429),
        { kind: "budget_exceeded", budget: undefined, spend: 63.4, maxBudget: 50 },
      ],
      [403, envelope("team not allowed", "team_model_access_denied", 403), { kind: "model_not_allowed", scope: "team" }],
      [403, envelope("key not allowed", "key_model_access_denied", 403), { kind: "model_not_allowed", scope: "key" }],
      [403, envelope("user not allowed", "user_model_access_denied", 403), { kind: "model_not_allowed", scope: "user" }],
      [403, envelope("agent not allowed", "agent_model_access_denied", 403), { kind: "model_not_allowed", scope: "other" }],
      [
        401,
        envelope("Authentication Error, user 'u-1' no longer exists.", "auth_error", 401),
        { kind: "signed_out", cause: "auth_error", reason: "Authentication Error, user 'u-1' no longer exists." },
      ],
      [
        401,
        envelope("Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin.", "auth_error", 401),
        { kind: "signed_out", cause: "auth_error", reason: "Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin." },
      ],
      [401, envelope("Invalid proxy server token passed.", "token_not_found_in_db", 401), { kind: "signed_out", cause: "token_not_found_in_db", reason: "Invalid proxy server token passed." }],
      [401, '{"detail":"Unauthorized"}', { kind: "signed_out", cause: "detail_only", reason: "Unauthorized" }],
    ];
    cases.forEach(([status, body, expected]) => expect(classifyHttpFailure(status, body)).toEqual(expected));
  });

  it("keeps the summarized gateway message for everything else", () => {
    expect(classifyHttpFailure(500, envelope("upstream exploded", "internal_server_error", 500))).toEqual({ kind: "other", message: "upstream exploded" });
    expect(classifyHttpFailure(403, envelope("forbidden", "auth_error", 403))).toEqual({ kind: "other", message: "forbidden" });
    expect(classifyHttpFailure(502, "<html>Bad Gateway</html>")).toEqual({ kind: "other", message: "<html>Bad Gateway</html>" });
  });

  it("reports a budget error without numbers as unknown amounts", () => {
    expect(classifyHttpFailure(429, envelope("Team budget exceeded", "budget_exceeded", 429))).toEqual({
      kind: "budget_exceeded",
      spend: undefined,
      maxBudget: undefined,
    });
  });
});

describe("classifyThrown", () => {
  it("maps the OpenAI SDK's errors from the chat stream", () => {
    const expired = APIError.generate(401, { error: { message: "Expired Key", type: "expired_key", param: null, code: "401" } }, undefined, new Headers());
    const midStream = new APIError(undefined, { message: NOT_CONNECTED, type: "authentication_error" }, undefined, new Headers());
    expect(classifyThrown(expired)).toEqual({ kind: "signed_out", cause: "expired_key", reason: "Expired Key" });
    expect(classifyThrown(midStream)).toEqual({ kind: "copilot_not_connected", credential: "copilot-seat", rejected: false });
  });

  it("treats connection errors, DNS failures, and timeouts as an unreachable gateway", () => {
    const dns = Object.assign(new Error("getaddrinfo ENOTFOUND litellm.example.com"), { code: "ENOTFOUND" });
    expect(classifyThrown(new APIConnectionError({ cause: dns }))).toEqual({ kind: "unreachable", reason: "ENOTFOUND" });
    expect(classifyThrown(new APIConnectionTimeoutError())).toMatchObject({ kind: "unreachable" });
  });

  it("leaves cancellations and the extension's own errors alone", () => {
    expect(classifyThrown(new APIUserAbortError())).toBeUndefined();
    expect(classifyThrown(new Error("Model returned invalid JSON arguments for tool grep: {oops"))).toBeUndefined();
  });
});

describe("describeFailure", () => {
  it("gives each failure one plain-language message and the one button that fixes it", () => {
    const cases: readonly (readonly [GatewayFailure, string, string | undefined, string | undefined])[] = [
      [{ kind: "signed_out", cause: "expired_key", reason: undefined }, "You were signed out of LiteLLM. Your chat is kept", "Sign in again", Commands.signIn],
      [
        { kind: "copilot_not_connected", credential: "copilot-seat", rejected: false },
        "claude-sonnet-4-5 runs on a GitHub Copilot seat that is not connected",
        "Connect Copilot seat",
        Commands.connectCopilotSeat,
      ],
      [
        { kind: "budget_exceeded", budget: "user", spend: 200, maxBudget: 200 },
        "You have used $200.00 of $200.00 on your personal budget. Resets on January 1",
        "View my usage",
        Commands.showBudget,
      ],
      [
        { kind: "model_not_allowed", scope: "team" },
        "Payments Platform cannot use claude-sonnet-4-5 on this gateway",
        "Pick a model",
        "litellm.pickModel",
      ],
      [{ kind: "model_not_allowed", scope: "key" }, "Your key cannot use claude-sonnet-4-5 on this gateway", "Pick a model", Commands.pickModel],
      [{ kind: "other", message: "upstream exploded" }, "upstream exploded", undefined, undefined],
    ];
    cases.forEach(([failure, message, label, command]) =>
      expect(describeFailure(failure, context)).toEqual({ message, action: label === undefined || command === undefined ? undefined : { label, command } }),
    );
  });

  it("makes Try again on an unreachable gateway probe that same gateway", () => {
    expect(describeFailure({ kind: "unreachable", reason: "ENOTFOUND" }, context)).toEqual({
      message: "Could not reach https://litellm.example.com. Check your VPN. The request was not sent anywhere else",
      action: { label: "Try again", command: "litellm.retryGateway", args: ["https://litellm.example.com"] },
    });
  });

  it("leaves out the reset date and the team name when they are not known", () => {
    const unknown: FailureContext = { ...context, teamName: undefined, budgetResets: {} };
    expect(describeFailure({ kind: "budget_exceeded", budget: undefined, spend: 12.5, maxBudget: 10 }, unknown).message).toBe("You have used $12.50 of $10.00");
    expect(describeFailure({ kind: "budget_exceeded", budget: undefined, spend: undefined, maxBudget: undefined }, unknown).message).toBe(
      "You have reached your LiteLLM budget",
    );
    expect(describeFailure({ kind: "model_not_allowed", scope: "team" }, unknown).message).toBe("Your team cannot use claude-sonnet-4-5 on this gateway");
  });
});

describe("fallback errors the gateway exposed", () => {
  const copilotFallbackIn = (header: string | undefined) => copilotProblemAmong(fallbackErrorsIn(header));

  it("finds a Copilot connection error a fallback hid", () => {
    expect(copilotFallbackIn(JSON.stringify([{ message: "rate limited", type: "rate_limit_error", code: "429" }, { message: REJECTED, type: "authentication_error", code: "401" }]))).toEqual({ credential: "copilot-seat", rejected: true });
    expect(copilotFallbackIn(JSON.stringify([{ message: NOT_CONNECTED, type: "authentication_error", code: "401" }]))).toEqual({ credential: "copilot-seat", rejected: false });
  });

  it("ignores unrelated fallbacks, a missing header, and a header that is not JSON", () => {
    expect(copilotFallbackIn(JSON.stringify([{ message: "rate limited", type: "rate_limit_error", code: "429" }]))).toBeUndefined();
    expect(fallbackErrorsIn(undefined)).toEqual([]);
    expect(fallbackErrorsIn("not json")).toEqual([]);
    expect(fallbackErrorsIn(JSON.stringify({ message: NOT_CONNECTED }))).toEqual([]);
  });

  it("gives the gateway's reason for a seat model's fallback that was not about the seat, with no Connect button", () => {
    const rateLimited = "litellm.RateLimitError: Github_copilotException - 429 Too Many Requests.";
    expect(reportedFallbackWarning("copilot-gpt-5", [rateLimited], true, false)).toEqual({
      message: "This answer came from a fallback model, not copilot-gpt-5: litellm.RateLimitError: Github_copilotException - 429 Too Many Requests",
      action: undefined,
    });
    expect(reportedFallbackWarning("claude-sonnet-4-5", [rateLimited], false, false)).toBeUndefined();
    expect(reportedFallbackWarning("copilot-gpt-5", [rateLimited, NOT_CONNECTED], true, false)?.action).toEqual({
      label: "Connect Copilot seat",
      command: Commands.connectCopilotSeat,
    });
  });
});

describe("a provider key the gateway itself holds", () => {
  const anthropicBody = envelope(
    'litellm.AuthenticationError: AnthropicException - {"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}',
    "authentication_error",
    401,
  );

  it("is the gateway's own message, not the developer's sign-in failing", () => {
    expect(classifyHttpFailure(401, anthropicBody)).toEqual({
      kind: "other",
      message: expect.stringContaining("invalid x-api-key"),
    });
    const thrown = APIError.generate(401, JSON.parse(anthropicBody), undefined, new Headers());
    expect(classifyThrown(thrown)).toMatchObject({ kind: "other" });
  });

  it("still counts the gateway's own auth types and a body with only detail as signed out", () => {
    ["expired_key", "auth_error", "token_not_found_in_db"].forEach((type) =>
      expect(classifyHttpFailure(401, envelope("Authentication Error", type, 401)).kind).toBe("signed_out"),
    );
    expect(classifyHttpFailure(401, '{"detail":"Not authenticated"}').kind).toBe("signed_out");
  });
});

describe("a 401 from a gateway older than v1.101.0", () => {
  it("shows an upstream provider's 401 with a null, empty, or None type as the gateway's message", () => {
    [null, "", "None"].forEach((type) => {
      const body = { error: { message: "litellm.AuthenticationError: OpenAIException - Incorrect API key provided", type, param: null, code: 401 } };
      expect(classifyHttpFailure(401, JSON.stringify(body))).toEqual({
        kind: "other",
        message: "litellm.AuthenticationError: OpenAIException - Incorrect API key provided",
      });
      expect(classifyThrown(APIError.generate(401, body, undefined, new Headers()))).toMatchObject({ kind: "other" });
    });
  });

  it("still treats a FastAPI body with only detail as signed out", () => {
    expect(classifyHttpFailure(401, '{"detail":"Not authenticated"}')).toMatchObject({ kind: "signed_out", reason: "Not authenticated" });
  });

  it("still recognizes a Copilot connection error with no type", () => {
    const body = JSON.stringify({ error: { message: NOT_CONNECTED, type: null } });
    expect(classifyHttpFailure(401, body)).toEqual({ kind: "copilot_not_connected", credential: "copilot-seat", rejected: false });
  });
});

describe("a Copilot seat GitHub stopped accepting", () => {
  it("offers to reconnect that credential instead of Connect, which would say it is already connected", () => {
    const failure = classifyHttpFailure(401, envelope(REJECTED, "authentication_error", 401));
    expect(failure).toEqual({ kind: "copilot_not_connected", credential: "copilot-seat", rejected: true });
    expect(describeFailure(failure, context)).toEqual({
      message: "claude-sonnet-4-5 runs on a GitHub Copilot seat that GitHub no longer accepts",
      action: { label: "Reconnect Copilot seat", command: "litellm.reconnectCopilotSeat", args: ["copilot-seat"] },
    });
    expect(describeFailure(classifyHttpFailure(401, envelope(NOT_CONNECTED, "authentication_error", 401)), context).action).toEqual({
      label: "Connect Copilot seat",
      command: Commands.connectCopilotSeat,
    });
  });

  it("reconnects from a fallback warning too when the hidden error was GitHub rejecting the seat", () => {
    const header = JSON.stringify([{ message: REJECTED, type: "authentication_error", code: "401" }]);
    const problem = copilotProblemAmong(fallbackErrorsIn(header));
    expect(problem).toEqual({ credential: "copilot-seat", rejected: true });
    expect(fallbackWarning("copilot-gpt-5", problem, true).action).toEqual({
      label: "Reconnect Copilot seat",
      command: Commands.reconnectCopilotSeat,
      args: ["copilot-seat"],
    });
    expect(fallbackWarning("copilot-gpt-5", undefined, false).action).toEqual({ label: "Connect Copilot seat", command: Commands.connectCopilotSeat });
  });

  it("offers another model instead of Connect once the GitHub account is known to have no Copilot seat", () => {
    const noSeat: FailureContext = { ...context, model: "copilot-gpt-5", noCopilotSeat: true };
    const pickAnother = { label: "Pick another model", command: Commands.pickModel };
    expect(describeFailure(classifyHttpFailure(401, envelope(NOT_CONNECTED, "authentication_error", 401)), noSeat)).toEqual({
      message:
        "copilot-gpt-5 runs on a GitHub Copilot seat, and your GitHub account has no Copilot seat. Pick another model, or run LiteLLM: Connect GitHub Copilot Seat to try a different GitHub account",
      action: pickAnother,
    });
    expect(fallbackWarning("copilot-gpt-5", undefined, true)).toEqual({
      message:
        "This answer came from a fallback model, not copilot-gpt-5, because your GitHub account has no Copilot seat. Pick another model, or run LiteLLM: Connect GitHub Copilot Seat to try a different GitHub account",
      action: pickAnother,
    });
  });
});

describe("which budget stopped the request", () => {
  const ENFORCED_PERSONAL = "ExceededBudget: User=priya over budget. Spend=0.0866, Budget=0.001";
  const withResets: FailureContext = { ...context, budgetResets: { team: "2027-01-01T00:00:00Z" } };

  it("reads the budget every gateway message form names", () => {
    const cases: readonly (readonly [string, NamedBudget | undefined])[] = [
      [ENFORCED_PERSONAL, "user"],
      ["Budget has been exceeded! User=u1 Current cost: 2.0, Max budget: 1.0", "user"],
      ["ExceededBudget: User=u1 over 30d budget. Spend resumes when the budget window resets.", "user"],
      ["Budget has been exceeded! Team=t1 Current cost: 11.0, Max budget: 10.0", "team"],
      ["Budget has been exceeded! Team=t1 Current cost: 9.5, Estimated request cost: 1.0, Max budget: 10.0", "team"],
      ["ExceededBudget: Team=t1 over 7d budget.", "team"],
      ["Budget has been exceeded! Key=my-alias (sk-...abcd) Current cost: 10.0, Max budget: 10.0", "key"],
      ["ExceededBudget: Key over 1d budget.", "key"],
      ["Budget has been exceeded! User=u1 in Team=t1 Current cost: 5.0, Max budget: 5.0", "team_member"],
      ["Budget has been exceeded! TeamMember=u1:t1 Current cost: 5.0, Max budget: 5.0", "team_member"],
      ["ExceededBudget: End User=e1 over budget. Spend=3, Budget=2", "end_user"],
      ["Budget has been exceeded! EndUser=e1 Current cost: 3.0, Max budget: 2.0", "end_user"],
      ["Budget has been exceeded! Project=p1 Current cost: 3.0, Max budget: 2.0", "project"],
      ["ExceededBudget: customer_org=o1 over budget. Spend=3, Budget=2.", "organization"],
      ["Budget has been exceeded! Current cost: 200.0, Max budget: 200.0", undefined],
      ["Budget has been exceeded!", undefined],
    ];
    cases.forEach(([message, budget]) => expect([message, budgetNamedIn(message)]).toEqual([message, budget]));
  });

  it("names the personal budget the gateway enforced on a team key, with its own numbers and no team reset date", () => {
    const failure = classifyHttpFailure(422, envelope(ENFORCED_PERSONAL, "budget_exceeded", 422));
    expect(failure).toEqual({ kind: "budget_exceeded", budget: "user", spend: 0.0866, maxBudget: 0.001 });
    expect(describeFailure(failure, withResets).message).toBe("You have used $0.09 of $0.0010 on your personal budget");
  });

  it("gives the reset date only of the budget that stopped the request", () => {
    const team = classifyHttpFailure(429, envelope("Budget has been exceeded! Team=t1 Current cost: 5.0, Max budget: 5.0", "budget_exceeded", 429));
    expect(describeFailure(team, withResets).message).toBe("You have used $5.00 of $5.00 on the Payments Platform team budget. Resets on January 1");
    const unnamed = classifyHttpFailure(429, envelope("Budget has been exceeded! Current cost: 5.0, Max budget: 5.0", "budget_exceeded", 429));
    expect(describeFailure(unnamed, withResets).message).toBe("You have used $5.00 of $5.00");
  });
});

describe("gateway text quoted in notices", () => {
  it("drops the markdown backticks VS Code would show literally", () => {
    const reason = "Authentication Error, Team=team-payments is blocked. Update via `/team/unblock` if you're an admin.";
    expect(sessionEndedNotice(reason).message).toBe(
      "You were signed out of LiteLLM: Authentication Error, Team=team-payments is blocked. Update via /team/unblock if you're an admin. Your chat is kept",
    );
    expect(keyRejectedNotice("Authentication Error, Key is blocked. Update via `/key/unblock` if you're an admin.").message).toBe(
      "Your LiteLLM key was rejected: Authentication Error, Key is blocked. Update via /key/unblock if you're an admin.",
    );
  });
});
