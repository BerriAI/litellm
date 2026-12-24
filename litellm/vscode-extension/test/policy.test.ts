import { describe, expect, it } from "vitest";
import { sameGateway } from "../src/gateway";
import {
  HIDE_MODELS_NOTE,
  effectiveSettings,
  loadPolicy,
  lockRefusal,
  parsePolicy,
  policyFilePath,
  policyLogLines,
  sessionRouteRefusal,
  type PolicyLoad,
  type UserSettings,
} from "../src/policy";

const noUserSettings: UserSettings = { gatewayUrl: undefined, signIn: undefined, connectCopilotSeat: undefined };

const rolloutPolicy = JSON.stringify({
  "litellm.gatewayUrl": "https://litellm.corp.example.com/",
  "litellm.signIn": "sso",
  "litellm.lockConnection": true,
  "litellm.hideModelsOutsideGateway": true,
  "litellm.connectCopilotSeat": false,
  "litellm.organization": "Platform Engineering",
});

describe("policyFilePath", () => {
  it("uses the machine-wide path each OS reserves for admins", () => {
    expect(policyFilePath("darwin", {})).toBe("/Library/Application Support/LiteLLM/vscode-policy.json");
    expect(policyFilePath("linux", {})).toBe("/etc/litellm/vscode-policy.json");
    expect(policyFilePath("win32", { ProgramData: "D:\\ProgramData" })).toBe("D:\\ProgramData\\LiteLLM\\vscode-policy.json");
  });

  it("falls back to C:\\ProgramData when Windows does not say where ProgramData is", () => {
    expect(policyFilePath("win32", {})).toBe("C:\\ProgramData\\LiteLLM\\vscode-policy.json");
    expect(policyFilePath("win32", { ProgramData: "  " })).toBe("C:\\ProgramData\\LiteLLM\\vscode-policy.json");
  });
});

describe("parsePolicy", () => {
  it("reads every key the admin dashboard's rollout page writes", () => {
    expect(parsePolicy(rolloutPolicy)).toEqual({
      kind: "loaded",
      policy: {
        gatewayUrl: "https://litellm.corp.example.com",
        signIn: "sso",
        lockConnection: true,
        connectCopilotSeat: false,
        hideModelsOutsideGateway: true,
        organization: "Platform Engineering",
      },
      warnings: [],
    });
  });

  it("ignores a malformed file as a whole", () => {
    expect(parsePolicy("{ not json")).toEqual({ kind: "ignored", reason: "the policy file is not a JSON object" });
    expect(parsePolicy('["litellm.gatewayUrl"]')).toEqual({ kind: "ignored", reason: "the policy file is not a JSON object" });
  });

  it("drops a wrong-typed value with a warning and keeps the rest", () => {
    const load = parsePolicy(
      JSON.stringify({
        "litellm.gatewayUrl": "litellm.corp.example.com",
        "litellm.signIn": "password",
        "litellm.lockConnection": "yes",
        "litellm.connectCopilotSeat": true,
        "litellm.telemetry": false,
      }),
    );
    expect(load).toEqual({
      kind: "loaded",
      policy: expect.objectContaining({ gatewayUrl: undefined, signIn: undefined, lockConnection: undefined, connectCopilotSeat: true }),
      warnings: [
        "litellm.gatewayUrl must be an http or https URL, ignoring it",
        'litellm.signIn must be "sso" or "key", ignoring it',
        "litellm.lockConnection must be true or false, ignoring it",
        "litellm.telemetry is not a LiteLLM policy key, ignoring it",
      ],
    });
  });
});

describe("loadPolicy", () => {
  it("treats a missing file as no policy and an unreadable one as ignored", () => {
    expect(loadPolicy({ kind: "missing" })).toEqual({ kind: "absent" });
    expect(loadPolicy({ kind: "unreadable", reason: "EACCES: permission denied" })).toEqual({
      kind: "ignored",
      reason: "EACCES: permission denied",
    });
  });
});

describe("effectiveSettings", () => {
  const user: UserSettings = { gatewayUrl: "https://mine.example.com/v1", signIn: "key", connectCopilotSeat: true };

  it("lets the policy override the user's own settings", () => {
    expect(effectiveSettings(parsePolicy(rolloutPolicy), user)).toEqual({
      gatewayRoot: "https://litellm.corp.example.com",
      gatewaySource: "policy",
      signIn: "sso",
      connectCopilotSeat: false,
      lockedGateway: "https://litellm.corp.example.com",
      organization: "Platform Engineering",
      hideModelsOutsideGateway: true,
    });
  });

  it("uses the user's settings for keys the policy leaves out", () => {
    const partial = parsePolicy(JSON.stringify({ "litellm.signIn": "sso" }));
    expect(effectiveSettings(partial, user)).toMatchObject({
      gatewayRoot: "https://mine.example.com",
      gatewaySource: "user",
      signIn: "sso",
      connectCopilotSeat: true,
      lockedGateway: undefined,
    });
  });

  it("falls back to the user's settings when the policy file is malformed or unreadable", () => {
    const ignored: readonly PolicyLoad[] = [parsePolicy("{"), loadPolicy({ kind: "unreadable", reason: "EACCES" })];
    ignored.forEach((load) => expect(effectiveSettings(load, user)).toEqual(effectiveSettings({ kind: "absent" }, user)));
    expect(effectiveSettings({ kind: "absent" }, user)).toMatchObject({ gatewayRoot: "https://mine.example.com", signIn: "key" });
  });

  it("defaults to SSO, offering the Copilot seat, and no gateway", () => {
    expect(effectiveSettings({ kind: "absent" }, noUserSettings)).toEqual({
      gatewayRoot: undefined,
      gatewaySource: undefined,
      signIn: "sso",
      connectCopilotSeat: true,
      lockedGateway: undefined,
      organization: undefined,
      hideModelsOutsideGateway: false,
    });
  });

  it("does not lock anything when the policy locks the connection without naming a gateway", () => {
    const load = parsePolicy(JSON.stringify({ "litellm.lockConnection": true }));
    expect(effectiveSettings(load, user).lockedGateway).toBeUndefined();
    expect(load.kind === "loaded" && policyLogLines("/etc/litellm/vscode-policy.json", load)).toContain(
      "Managed policy: litellm.lockConnection needs litellm.gatewayUrl, so the connection is not locked",
    );
  });
});

describe("lockRefusal", () => {
  const locked = { lockedGateway: "https://litellm.corp.example.com", organization: "Platform Engineering" };

  it("refuses another gateway, naming the organization and the allowed URL", () => {
    expect(lockRefusal(locked, "https://personal.example.com")).toBe(
      "Platform Engineering only allows the LiteLLM gateway at https://litellm.corp.example.com. Point this provider group at that URL or remove it, and sign in with LiteLLM: Sign In instead",
    );
    expect(lockRefusal({ ...locked, organization: undefined }, "http://localhost:4000")).toMatch(/^Your organization only allows/);
  });

  it("allows the locked gateway however its URL is spelled", () => {
    ["https://litellm.corp.example.com/", "https://LITELLM.corp.example.com:443/v1", " https://litellm.corp.example.com/v1/ "].forEach((url) =>
      expect(lockRefusal(locked, url)).toBeUndefined(),
    );
  });

  it("refuses a lookalike on another port, scheme, or path", () => {
    ["http://litellm.corp.example.com", "https://litellm.corp.example.com:8443", "https://litellm.corp.example.com/team-b"].forEach((url) =>
      expect(lockRefusal(locked, url)).toBeDefined(),
    );
  });

  it("allows everything when nothing is locked", () => {
    expect(lockRefusal({ lockedGateway: undefined, organization: undefined }, "https://anything.example.com")).toBeUndefined();
  });
});

describe("sameGateway", () => {
  it("never matches an address that is not a URL", () => {
    expect(sameGateway("not a url", "not a url")).toBe(false);
  });
});

describe("policyLogLines", () => {
  it("says built-in models are hidden through GitHub Copilot or VS Code policy when the admin asks for it", () => {
    const load = parsePolicy(rolloutPolicy);
    expect(policyLogLines("/etc/litellm/vscode-policy.json", load)).toEqual([
      "Loaded the managed policy at /etc/litellm/vscode-policy.json",
      HIDE_MODELS_NOTE,
    ]);
    expect(HIDE_MODELS_NOTE).toMatch(/GitHub Copilot or VS Code policy/);
  });

  it("logs each ignored value and an ignored file", () => {
    expect(policyLogLines("/p", parsePolicy('{"litellm.signIn": 1}'))).toEqual([
      "Loaded the managed policy at /p",
      'Managed policy: litellm.signIn must be "sso" or "key", ignoring it',
    ]);
    expect(policyLogLines("/p", parsePolicy("nope"))).toEqual(["Ignoring the managed policy at /p: the policy file is not a JSON object"]);
  });
});

describe("sessionRouteRefusal", () => {
  const current = { gatewayRoot: "https://litellm.corp.example.com", lockedGateway: undefined, organization: undefined };

  it("allows a session model from the current gateway however it is spelled", () => {
    expect(sessionRouteRefusal(current, "https://LITELLM.corp.example.com/v1/")).toBeUndefined();
  });

  it("refuses a session model from a gateway LiteLLM no longer points at", () => {
    expect(sessionRouteRefusal(current, "https://old.example.com")).toBe(
      "This model comes from https://old.example.com, but LiteLLM is now set to https://litellm.corp.example.com. Pick a model again",
    );
    expect(sessionRouteRefusal({ ...current, gatewayRoot: undefined }, "https://old.example.com")).toMatch(/now set to no gateway/);
  });

  it("gives the lock's message when the policy locks LiteLLM to another gateway", () => {
    expect(sessionRouteRefusal({ ...current, lockedGateway: "https://litellm.corp.example.com", organization: "Platform Engineering" }, "https://old.example.com")).toMatch(
      /^Platform Engineering only allows the LiteLLM gateway at https:\/\/litellm.corp.example.com/,
    );
  });
});
