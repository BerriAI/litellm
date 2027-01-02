import { describe, expect, it } from "vitest";
import { sameGateway } from "../src/gateway";
import {
  HIDE_MODELS_NOTE,
  effectiveSettings,
  loadPolicy,
  lockRefusal,
  manualGroupRefusal,
  parsePolicy,
  describePolicySource,
  POWERSHELL_SCRIPT,
  parsePowerShellPolicy,
  policySource,
  readRegistryPolicy,
  policyLogLines,
  sessionRouteRefusal,
  editDistance,
  type PolicyLoad,
  type CommandResult,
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

  it("reads the Windows policy from the HKLM registry with the system Windows PowerShell, never from ProgramData", () => {
    expect(policySource("win32", { ProgramData: "C:\\ProgramData", SystemRoot: "D:\\Windows" })).toEqual({
      kind: "registry",
      powershell: "D:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
    });
    expect(policySource("win32", {})).toEqual({ kind: "registry", powershell: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" });
    expect(describePolicySource(policySource("win32", {}))).toBe("HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy");
  });
});

const powershellSaid = (answer: unknown, exitCode = 0): CommandResult => ({ kind: "exited", exitCode, stdout: `${JSON.stringify(answer)}\r\n`, stderr: "" });

describe("readRegistryPolicy", () => {
  it("runs Windows PowerShell without a profile and validates the value's JSON like the policy file", async () => {
    const calls: (readonly string[])[] = [];
    const run: RunCommand = async (file, args) => {
      calls.push([file, ...args]);
      return powershellSaid({ state: "value", value: rolloutPolicy });
    };
    const read = await readRegistryPolicy(run, "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe");
    expect(calls).toEqual([
      ["C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", "-NoProfile", "-NonInteractive", "-Command", POWERSHELL_SCRIPT],
    ]);
    expect(POWERSHELL_SCRIPT).toContain("'HKLM:\\SOFTWARE\\Policies\\LiteLLM\\VSCode'");
    expect(POWERSHELL_SCRIPT).not.toContain('"');
    expect(effectiveSettings(loadPolicy(read), noUserSettings, "/etc/litellm/vscode-policy.json")).toMatchObject({
      gatewayRoot: "https://litellm.corp.example.com",
      lockedGateway: "https://litellm.corp.example.com",
      organization: "Platform Engineering",
    });
  });

  it("treats a missing key or value as no policy, and only the script's own registry error or a bad value as a broken policy", () => {
    expect(parsePowerShellPolicy(powershellSaid({ state: "missing" }))).toEqual({ kind: "missing" });
    expect(loadPolicy(parsePowerShellPolicy(powershellSaid({ state: "error", message: "Requested registry access is not allowed." })))).toEqual({
      kind: "broken",
      reason: "Requested registry access is not allowed.",
    });
    expect(loadPolicy(parsePowerShellPolicy(powershellSaid({ state: "error", message: "Requested registry access is not allowed." }, 1)))).toMatchObject({
      kind: "broken",
    });
    expect(loadPolicy(parsePowerShellPolicy(powershellSaid({ state: "value", value: "{ not json" })))).toEqual({ kind: "broken", reason: "it is not valid JSON" });
  });

  it("treats PowerShell that antivirus blocked or killed before it answered as unchecked, not broken", () => {
    const blockedByAntivirus: CommandResult = {
      kind: "exited",
      exitCode: 1,
      stdout: "",
      stderr: "Program 'powershell.exe' failed to run: Operation did not complete successfully because the file contains a virus or potentially unwanted software",
    };
    expect(loadPolicy(parsePowerShellPolicy(blockedByAntivirus))).toEqual({
      kind: "unchecked",
      reason:
        "PowerShell exited with 1 without an answer: Program 'powershell.exe' failed to run: Operation did not complete successfully because the file contains a virus or potentially unwanted software",
    });
    expect(loadPolicy(parsePowerShellPolicy({ kind: "killed", signal: "SIGKILL", stdout: "", stderr: "" }))).toEqual({
      kind: "unchecked",
      reason: "PowerShell was stopped by SIGKILL before it answered",
    });
    expect(loadPolicy(parsePowerShellPolicy({ kind: "exited", exitCode: 0, stdout: "Access is denied.\r\n", stderr: "" }))).toEqual({
      kind: "unchecked",
      reason: "PowerShell exited with 0 without an answer: Access is denied.",
    });
  });

  it("applies no policy and says why when PowerShell cannot start at all", () => {
    const load = loadPolicy(parsePowerShellPolicy({ kind: "not_started", reason: "spawn powershell.exe ENOENT" }));
    expect(load).toEqual({ kind: "unchecked", reason: "PowerShell could not start: spawn powershell.exe ENOENT" });
    expect(effectiveSettings(load, noUserSettings, "HKLM").blocked).toBeUndefined();
    expect(policyLogLines("HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy", load)).toEqual([
      "Could not check the managed policy at HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy (PowerShell could not start: spawn powershell.exe ENOENT), and it was never read in this window, so no policy applies. A machine that blocks PowerShell must allow it for the policy to apply",
    ]);
  });

  it("treats a PowerShell read that timed out as unchecked rather than broken", () => {
    expect(loadPolicy(parsePowerShellPolicy({ kind: "timed_out", afterMs: 30_000 }))).toEqual({
      kind: "unchecked",
      reason: "PowerShell did not answer within 30 seconds",
    });
  });

  it("uses only cmdlets Constrained Language Mode allows, so AppLocker and WDAC machines can read the policy", () => {
    const outsideTheGuardedEncodingLine = POWERSHELL_SCRIPT.replace("try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { };", "");
    expect(outsideTheGuardedEncodingLine).not.toMatch(/::|\.\w+\(/);
    expect(POWERSHELL_SCRIPT).toMatch(/Test-Path -LiteralPath \$path -ErrorAction Stop/);
    expect(POWERSHELL_SCRIPT).toMatch(/Get-ItemPropertyValue -LiteralPath \$path -Name Policy -ErrorAction Stop/);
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
      requiredSignIn: "sso",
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
      requiredSignIn: undefined,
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
    expect(effectiveSettings(parsePolicy('{"litellm.signIn": "sso"}'), user, "/p").requiredSignIn).toBe("sso");
    expect(effectiveSettings(parsePolicy('{"litellm.signIn": "key"}'), user, "/p").requiredSignIn).toBe("key");
    expect(effectiveSettings({ kind: "absent" }, user, "/p").requiredSignIn).toBeUndefined();
    const lockedWithoutSignIn = parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true }));
    expect(effectiveSettings(lockedWithoutSignIn, user, "/p").requiredSignIn).toBe("sso");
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

describe("a locked connection", () => {
  const user: UserSettings = { gatewayUrl: "https://mine.example.com", signIn: "key", connectCopilotSeat: true };
  const locked = parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true }));

  it("turns off every hand-added provider group, the approved gateway's included", () => {
    const settings = effectiveSettings(locked, user, "/p");
    expect(manualGroupRefusal(settings)).toBe(
      "Your organization manages the LiteLLM connection and only allows the gateway at https://litellm.corp.example.com, so provider groups added by hand are turned off. Remove this provider group and sign in with LiteLLM: Sign In instead",
    );
    expect(manualGroupRefusal(effectiveSettings({ kind: "absent" }, user, "/p"))).toBeUndefined();
  });

  it("takes the sign-in mode only from the policy, defaulting to SSO", () => {
    expect(effectiveSettings(locked, user, "/p").signIn).toBe("sso");
    const lockedToKey = parsePolicy(
      JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true, "litellm.signIn": "key" }),
    );
    expect(effectiveSettings(lockedToKey, { ...user, signIn: "sso" }, "/p").signIn).toBe("key");
    expect(effectiveSettings({ kind: "absent" }, user, "/p").signIn).toBe("key");
  });
});

describe("a policy key that looks like a known one", () => {
  it("fails closed on a known key with the wrong case or one edit away, naming the key it looks like", () => {
    const cases: readonly (readonly [string, string])[] = [
      ["litellm.lockconnection", "litellm.lockConnection"],
      ["LITELLM.GATEWAYURL", "litellm.gatewayUrl"],
      ["litellm.lockConection", "litellm.lockConnection"],
      ["litellm.gatewayUrls", "litellm.gatewayUrl"],
      ["litellm.signin", "litellm.signIn"],
      ["litellm.signOn", "litellm.signIn"],
    ];
    cases.forEach(([key, meant]) =>
      expect(parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", [key]: true }))).toEqual({
        kind: "broken",
        reason: `${key} is not a LiteLLM policy key but looks like ${meant}`,
      }),
    );
  });

  it("only logs other unknown keys", () => {
    ["litellm.telemetry", "company.lockConnection", "litellm.lock"].forEach((key) =>
      expect(parsePolicy(JSON.stringify({ [key]: true }))).toEqual({
        kind: "loaded",
        policy: expect.anything(),
        warnings: [`${key} is not a LiteLLM policy key, ignoring it`],
      }),
    );
  });

  it("counts insertions, deletions, substitutions, and swaps of adjacent letters as one edit each", () => {
    expect(editDistance("lockconnection", "lockconnection")).toBe(0);
    expect(editDistance("lockconnection", "lockconection")).toBe(1);
    expect(editDistance("lockconnection", "lockconnectoin")).toBe(1);
    expect(editDistance("lockconnection", "lokconectio")).toBe(3);
    expect(editDistance("signin", "signout")).toBe(3);
    expect(editDistance("", "abc")).toBe(3);
  });
});

describe("near-misses of keys that do not decide routing or sign-in", () => {
  it("only logs a lookalike of the display name or the hide-models key, so a harmless typo does not block requests", () => {
    ["litellm.organisation", "litellm.Organization", "litellm.hideModelsOutsideGatway"].forEach((key) =>
      expect(parsePolicy(JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", "litellm.lockConnection": true, [key]: "x" }))).toEqual({
        kind: "loaded",
        policy: expect.objectContaining({ lockConnection: true }),
        warnings: [`${key} is not a LiteLLM policy key, ignoring it`],
      }),
    );
  });

  it("still blocks on a lookalike of a key that decides where requests go or how developers sign in", () => {
    ["litellm.gatewayurl", "litellm.signin", "litellm.lockconnection", "litellm.connectCopilotSeats"].forEach((key) =>
      expect(parsePolicy(JSON.stringify({ [key]: true })).kind).toBe("broken"),
    );
  });
});

describe("lookalikes after normalizing the key", () => {
  const withGateway = (extra: Record<string, unknown>): string => JSON.stringify({ "litellm.gatewayUrl": "https://litellm.corp.example.com", ...extra });

  it("blocks a swapped-letter, snake_case, or dashed spelling of a routing key instead of dropping the lock", () => {
    const cases: readonly (readonly [string, string])[] = [
      ["litellm.lockConnectoin", "litellm.lockConnection"],
      ["litellm.lock_connection", "litellm.lockConnection"],
      ["litellm.Lock-Connection", "litellm.lockConnection"],
      ["litellm.gateway_url", "litellm.gatewayUrl"],
      ["litellm.sign_in", "litellm.signIn"],
      ["litellm.connect_copilot_seat", "litellm.connectCopilotSeat"],
      ["litellm.lockConectoin", "litellm.lockConnection"],
    ];
    cases.forEach(([key, meant]) =>
      expect([key, parsePolicy(withGateway({ [key]: true }))]).toEqual([key, { kind: "broken", reason: `${key} is not a LiteLLM policy key but looks like ${meant}` }]),
    );
  });

  it("refuses the nested litellm object form and says keys must be flat", () => {
    expect(parsePolicy(JSON.stringify({ litellm: { gatewayUrl: "https://litellm.corp.example.com", lockConnection: true } }))).toEqual({
      kind: "broken",
      reason: 'policy keys must use the flat litellm.<name> form, such as "litellm.lockConnection", not a nested "litellm" object',
    });
  });

  it("keeps only logging keys that are not close to a routing key", () => {
    ["litellm.supportUrl", "litellm.organisation", "litellm.hide_models_outside_gateway", "litellm.lock"].forEach((key) =>
      expect(parsePolicy(withGateway({ [key]: "x" }))).toEqual({
        kind: "loaded",
        policy: expect.anything(),
        warnings: [`${key} is not a LiteLLM policy key, ignoring it`],
      }),
    );
  });
});
