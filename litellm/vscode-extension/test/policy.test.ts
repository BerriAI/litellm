import { describe, expect, it } from "vitest";
import { sameGateway } from "../src/gateway";
import {
  HIDE_MODELS_NOTE,
  effectiveSettings,
  loadPolicy,
  lockRefusal,
  parsePolicy,
  describePolicySource,
  parseRegQuery,
  policySource,
  readRegistryPolicy,
  policyLogLines,
  sessionRouteRefusal,
  type PolicyLoad,
  type RunCommand,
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

describe("policySource", () => {
  it("uses a path only an administrator can change on macOS and Linux", () => {
    expect(policySource("darwin", {})).toEqual({ kind: "file", path: "/Library/Application Support/LiteLLM/vscode-policy.json" });
    expect(policySource("linux", {})).toEqual({ kind: "file", path: "/etc/litellm/vscode-policy.json" });
  });

  it("reads the Windows policy from the HKLM registry with the system reg.exe, never from ProgramData", () => {
    expect(policySource("win32", { ProgramData: "C:\\ProgramData", SystemRoot: "D:\\Windows" })).toEqual({
      kind: "registry",
      regExe: "D:\\Windows\\System32\\reg.exe",
    });
    expect(policySource("win32", {})).toEqual({ kind: "registry", regExe: "C:\\Windows\\System32\\reg.exe" });
    expect(describePolicySource(policySource("win32", {}))).toBe("HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy");
  });
});

const regOutput = (type: string, value: string): string =>
  `\r\nHKEY_LOCAL_MACHINE\\SOFTWARE\\Policies\\LiteLLM\\VSCode\r\n    Policy    ${type}    ${value}\r\n\r\n`;

describe("readRegistryPolicy", () => {
  it("queries the 64-bit Policy value and validates its JSON like the policy file", async () => {
    const calls: (readonly string[])[] = [];
    const run: RunCommand = async (file, args) => {
      calls.push([file, ...args]);
      return { exitCode: 0, stdout: regOutput("REG_SZ", rolloutPolicy), stderr: "" };
    };
    const read = await readRegistryPolicy(run, "C:\\Windows\\System32\\reg.exe");
    expect(calls).toEqual([["C:\\Windows\\System32\\reg.exe", "query", "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode", "/v", "Policy", "/reg:64"]]);
    expect(effectiveSettings(loadPolicy(read), noUserSettings, "/etc/litellm/vscode-policy.json")).toMatchObject({
      gatewayRoot: "https://litellm.corp.example.com",
      lockedGateway: "https://litellm.corp.example.com",
      organization: "Platform Engineering",
    });
  });

  it("keeps a JSON value an admin pasted over several lines", () => {
    const multiLine = '{\r\n  "litellm.gatewayUrl": "https://litellm.corp.example.com",\r\n  "litellm.signIn": "key"\r\n}';
    expect(loadPolicy(parseRegQuery({ exitCode: 0, stdout: regOutput("REG_SZ", multiLine), stderr: "" }))).toMatchObject({
      kind: "loaded",
      policy: { gatewayUrl: "https://litellm.corp.example.com", signIn: "key" },
    });
  });

  it("treats a missing key as no policy and anything else unexpected as a broken policy", () => {
    expect(parseRegQuery({ exitCode: 1, stdout: "", stderr: "ERROR: The system was unable to find the specified registry key or value." })).toEqual({
      kind: "missing",
    });
    expect(parseRegQuery({ exitCode: 0, stdout: regOutput("REG_DWORD", "0x1"), stderr: "" })).toEqual({
      kind: "unreadable",
      reason: "the Policy value must be a REG_SZ string, not REG_DWORD",
    });
    expect(parseRegQuery({ exitCode: -1, stdout: "", stderr: "spawn reg.exe ENOENT" })).toEqual({
      kind: "unreadable",
      reason: "reg.exe exited with -1: spawn reg.exe ENOENT",
    });
    expect(loadPolicy(parseRegQuery({ exitCode: 0, stdout: regOutput("REG_SZ", "{ not json"), stderr: "" }))).toEqual({
      kind: "broken",
      reason: "it is not valid JSON",
    });
    expect(loadPolicy(parseRegQuery({ exitCode: 5, stdout: "", stderr: "ERROR: Access is denied." }))).toEqual({
      kind: "broken",
      reason: "reg.exe exited with 5: ERROR: Access is denied.",
    });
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

  it("marks a file that is not valid JSON or not a JSON object as broken", () => {
    expect(parsePolicy("{ not json")).toEqual({ kind: "broken", reason: "it is not valid JSON" });
    expect(parsePolicy('{"litellm.gatewayUrl": "https://litellm.corp.example.com",}')).toEqual({ kind: "broken", reason: "it is not valid JSON" });
    expect(parsePolicy('["litellm.gatewayUrl"]')).toEqual({ kind: "broken", reason: "it is not a JSON object" });
    expect(parsePolicy("42")).toEqual({ kind: "broken", reason: "it is not a JSON object" });
  });

  it("reads a file saved with a UTF-8 byte order mark", () => {
    expect(parsePolicy(`\uFEFF${rolloutPolicy}`)).toMatchObject({ kind: "loaded", policy: { gatewayUrl: "https://litellm.corp.example.com", lockConnection: true } });
  });

  it("fails closed on a bad value of a known key and names the key, while an unknown key only logs", () => {
    expect(
      parsePolicy(
        JSON.stringify({
          "litellm.gatewayUrl": "https://litellm.corp.example.com",
          "litellm.lockConnection": "true",
          "litellm.telemetry": false,
        }),
      ),
    ).toEqual({ kind: "broken", reason: 'litellm.lockConnection must be true or false, not "true"' });
    expect(parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "litellm.corp.example.com", "litellm.signIn": "password" }))).toEqual({
      kind: "broken",
      reason: 'litellm.gatewayUrl must be an http or https URL, not "litellm.corp.example.com" and litellm.signIn must be "sso" or "key", not "password"',
    });
    expect(parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.telemetry": false }))).toEqual({
      kind: "loaded",
      policy: expect.objectContaining({ gatewayUrl: "https://litellm.corp.example.com" }),
      warnings: ["litellm.telemetry is not a LiteLLM policy key, ignoring it"],
    });
  });

  it("blocks instead of unlocking when a bad value would have dropped the lock", () => {
    const user: UserSettings = { gatewayUrl: "https://mine.example.com", signIn: "key", connectCopilotSeat: true };
    const typo = parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "htps://litellm.corp.example.com", "litellm.lockConnection": true }));
    expect(effectiveSettings(typo, user, "/etc/litellm/vscode-policy.json").blocked).toMatch(
      /^Your organization's LiteLLM policy at \/etc\/litellm\/vscode-policy.json could not be read \(litellm.gatewayUrl must be an http or https URL/,
    );
  });
});

describe("loadPolicy", () => {
  it("treats a missing file as no policy and an unreadable one as broken", () => {
    expect(loadPolicy({ kind: "missing" })).toEqual({ kind: "absent" });
    expect(loadPolicy({ kind: "unreadable", reason: "EACCES: permission denied" })).toEqual({
      kind: "broken",
      reason: "EACCES: permission denied",
    });
  });
});

describe("effectiveSettings", () => {
  const user: UserSettings = { gatewayUrl: "https://mine.example.com/v1", signIn: "key", connectCopilotSeat: true };

  it("lets the policy override the user's own settings", () => {
    expect(effectiveSettings(parsePolicy(rolloutPolicy), user, "/etc/litellm/vscode-policy.json")).toEqual({
      gatewayRoot: "https://litellm.corp.example.com",
      gatewaySource: "policy",
      signIn: "sso",
      signInFromPolicy: true,
      connectCopilotSeat: false,
      lockedGateway: "https://litellm.corp.example.com",
      organization: "Platform Engineering",
      hideModelsOutsideGateway: true,
    });
  });

  it("uses the user's settings for keys the policy leaves out", () => {
    const partial = parsePolicy(JSON.stringify({ "litellm.signIn": "sso" }));
    expect(effectiveSettings(partial, user, "/etc/litellm/vscode-policy.json")).toMatchObject({
      gatewayRoot: "https://mine.example.com",
      gatewaySource: "user",
      signIn: "sso",
      connectCopilotSeat: true,
      lockedGateway: undefined,
    });
  });

  it("blocks everything instead of falling back to the user's own gateway when the policy is present but unreadable", () => {
    const broken: readonly (readonly [PolicyLoad, string])[] = [
      [parsePolicy("{"), "it is not valid JSON"],
      [loadPolicy({ kind: "unreadable", reason: "EACCES: permission denied" }), "EACCES: permission denied"],
    ];
    broken.forEach(([load, reason]) =>
      expect(effectiveSettings(load, user, "/etc/litellm/vscode-policy.json").blocked).toBe(
        `Your organization's LiteLLM policy at /etc/litellm/vscode-policy.json could not be read (${reason}). Ask your admin to fix it`,
      ),
    );
    expect(effectiveSettings({ kind: "absent" }, user, "/etc/litellm/vscode-policy.json")).toMatchObject({
      blocked: undefined,
      gatewayRoot: "https://mine.example.com",
      signIn: "key",
    });
  });

  it("defaults to SSO, offering the Copilot seat, and no gateway", () => {
    expect(effectiveSettings({ kind: "absent" }, noUserSettings, "/etc/litellm/vscode-policy.json")).toEqual({
      gatewayRoot: undefined,
      gatewaySource: undefined,
      signIn: "sso",
      signInFromPolicy: false,
      connectCopilotSeat: true,
      lockedGateway: undefined,
      organization: undefined,
      hideModelsOutsideGateway: false,
    });
  });

  it("blocks a policy that locks the connection without naming a gateway", () => {
    const load = parsePolicy(JSON.stringify({ "litellm.lockConnection": true }));
    expect(load).toEqual({ kind: "broken", reason: "litellm.lockConnection is true but litellm.gatewayUrl is missing" });
    expect(effectiveSettings(load, user, "/etc/litellm/vscode-policy.json").blocked).toBeDefined();
  });

  it("says when the policy pins SSO, so a gateway without SSO is not quietly switched to a key", () => {
    expect(effectiveSettings(parsePolicy('{"litellm.signIn": "sso"}'), user, "/p").signInFromPolicy).toBe(true);
    expect(effectiveSettings({ kind: "absent" }, user, "/p").signInFromPolicy).toBe(false);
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

  it("logs each ignored value and a broken file", () => {
    expect(policyLogLines("/p", parsePolicy('{"litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.extra": 1}'))).toEqual([
      "Loaded the managed policy at /p",
      "Managed policy: litellm.extra is not a LiteLLM policy key, ignoring it",
    ]);
    expect(policyLogLines("/p", parsePolicy('{"litellm.signIn": 1}'))).toEqual([
      'Your organization\'s LiteLLM policy at /p could not be read (litellm.signIn must be "sso" or "key", not 1). Ask your admin to fix it',
      "LiteLLM sends nothing to any gateway until the policy can be read",
    ]);
    expect(policyLogLines("/p", parsePolicy("nope"))).toEqual([
      "Your organization's LiteLLM policy at /p could not be read (it is not valid JSON). Ask your admin to fix it",
      "LiteLLM sends nothing to any gateway until the policy can be read",
    ]);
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
