import { afterEach, describe, expect, it } from "vitest";
import type * as vscode from "vscode";
import { signIn, type CommandDeps } from "../src/commands";
import { OneAtATime } from "../src/copilot";
import { effectiveSettings, parsePolicy, type PolicyLoad } from "../src/policy";
import type { LiteLLMChatProvider } from "../src/provider";
import { SessionManager } from "../src/session";
import type { SettingsState } from "../src/settings";
import type { StatusController } from "../src/status";
import { inputAnswers, inputPrompts, messageAnswers, shownMessages } from "./vscode-mock";

const ROOT = "http://litellm.internal.example.com:4000";

afterEach(() => {
  shownMessages.splice(0);
  messageAnswers.splice(0);
  inputPrompts.splice(0);
  inputAnswers.splice(0);
});

const discoveryFetch: typeof fetch = async () =>
  new Response(
    JSON.stringify({
      contract_version: 1,
      issuer: ROOT,
      authorization_endpoint: `${ROOT}/authorize`,
      token_endpoint: `${ROOT}/token`,
      registration_endpoint: `${ROOT}/register`,
      revocation_endpoint: `${ROOT}/revoke`,
      resource: ROOT,
      code_challenge_methods_supported: ["S256"],
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );

const commandDeps = (policy: PolicyLoad): { readonly deps: CommandDeps; readonly sessions: SessionManager } => {
  const secrets = new Map<string, string>();
  const sessions = new SessionManager({
    secrets: {
      get: async (key) => secrets.get(key),
      store: async (key, value) => void secrets.set(key, value),
      delete: async (key) => void secrets.delete(key),
    },
    tokens: { refresh: async () => ({ kind: "invalid_grant" }), revoke: async () => undefined },
    now: () => 0,
    sleep: async () => undefined,
    log: { info: () => undefined, warn: () => undefined, error: () => undefined },
    onDidChange: () => undefined,
    signInRefusal: () => undefined,
  });
  const settings = effectiveSettings(policy, { gatewayUrl: ROOT, signIn: "sso", connectCopilotSeat: false }, "/etc/litellm/vscode-policy.json");
  const log = { info: () => undefined, warn: () => undefined, error: () => undefined };
  const deps: CommandDeps = {
    fetch: discoveryFetch,
    log: log as unknown as vscode.LogOutputChannel,
    settings: { current: () => settings, ready: Promise.resolve() } as unknown as SettingsState,
    sessions,
    status: { refresh: async () => undefined, accountContext: () => ({ teamName: undefined, budgetResets: {}, noCopilotSeat: false }) } as unknown as StatusController,
    provider: {} as unknown as LiteLLMChatProvider,
    seatFlow: new OneAtATime(),
  };
  return { deps, sessions };
};

describe("signing in to a plain http gateway that offers SSO", () => {
  it("offers a virtual key when the policy does not require SSO, and signs in with it", async () => {
    const { deps, sessions } = commandDeps({ kind: "absent" });
    messageAnswers.push("Use a virtual key");
    inputAnswers.push("pasted-virtual-key");
    await signIn(deps);
    expect(shownMessages[0]).toEqual({
      level: "error",
      message: `SSO sign-in needs an https gateway URL, and ${ROOT} is plain http. Sign in with a LiteLLM virtual key instead, or set litellm.gatewayUrl to the gateway's https address`,
      buttons: ["Use a virtual key"],
    });
    expect(inputPrompts).toEqual([`SSO sign-in needs https, so paste your LiteLLM virtual key for ${ROOT}`]);
    expect(await sessions.session(ROOT)).toEqual({ kind: "key", apiKey: "pasted-virtual-key" });
  });

  it("tells the developer only their admin can fix it when the policy requires SSO, with no key route", async () => {
    const { deps, sessions } = commandDeps(parsePolicy(JSON.stringify({ "litellm.gatewayUrl": ROOT, "litellm.signIn": "sso" })));
    await signIn(deps);
    expect(shownMessages).toEqual([
      {
        level: "error",
        message: `SSO sign-in needs an https gateway URL, and ${ROOT} is plain http. Your organization's LiteLLM policy requires SSO, so ask your admin to give the gateway an https URL`,
        buttons: [],
      },
    ]);
    expect(inputPrompts).toEqual([]);
    expect(await sessions.session(ROOT)).toBeUndefined();
  });
});
