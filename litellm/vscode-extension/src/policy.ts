import { win32 } from "node:path";
import { gatewayRoot, sameGateway } from "./gateway";
import { isRecord, parseJson } from "./http";

export type SignInMode = "sso" | "key";

export interface Policy {
  readonly gatewayUrl: string | undefined;
  readonly signIn: SignInMode | undefined;
  readonly lockConnection: boolean | undefined;
  readonly connectCopilotSeat: boolean | undefined;
  readonly hideModelsOutsideGateway: boolean | undefined;
  readonly organization: string | undefined;
}

export type PolicyFileRead =
  | { readonly kind: "missing" }
  | { readonly kind: "read"; readonly text: string }
  | { readonly kind: "unreadable"; readonly reason: string }
  | { readonly kind: "reader_unavailable"; readonly reason: string };

export type PolicyLoad =
  | { readonly kind: "absent" }
  | { readonly kind: "unchecked"; readonly reason: string }
  | { readonly kind: "loaded"; readonly policy: Policy; readonly warnings: readonly string[] }
  | { readonly kind: "broken"; readonly reason: string };

export interface UserSettings {
  readonly gatewayUrl: unknown;
  readonly signIn: unknown;
  readonly connectCopilotSeat: unknown;
}

export type GatewaySource = "policy" | "user";

export interface EffectiveSettings {
  readonly blocked: string | undefined;
  readonly gatewayRoot: string | undefined;
  readonly gatewaySource: GatewaySource | undefined;
  readonly signIn: SignInMode;
  readonly requiredSignIn: SignInMode | undefined;
  readonly connectCopilotSeat: boolean;
  readonly lockedGateway: string | undefined;
  readonly organization: string | undefined;
  readonly hideModelsOutsideGateway: boolean;
}

export const POLICY_FILE_NAME = "vscode-policy.json";
export const POLICY_REGISTRY_KEY = "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode";
export const POLICY_REGISTRY_VALUE = "Policy";
export const DEFAULT_SYSTEM_ROOT = "C:\\Windows";
export const POWERSHELL_SCRIPT = [
  "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { };",
  "$path = 'HKLM:\\SOFTWARE\\Policies\\LiteLLM\\VSCode';",
  "try {",
  "if (-not (Test-Path -LiteralPath $path -ErrorAction Stop)) { @{ state = 'missing' } | ConvertTo-Json -Compress; exit 0 };",
  "if ((Get-Item -LiteralPath $path -ErrorAction Stop).Property -notcontains 'Policy') { @{ state = 'missing' } | ConvertTo-Json -Compress; exit 0 };",
  "$value = Get-ItemPropertyValue -LiteralPath $path -Name Policy -ErrorAction Stop;",
  "if ($value -is [string]) { @{ state = 'value'; value = $value } | ConvertTo-Json -Compress }",
  "else { @{ state = 'error'; message = 'the Policy value must be a REG_SZ string' } | ConvertTo-Json -Compress }",
  "} catch {",
  "if ($_.CategoryInfo.Category -eq 'ObjectNotFound' -or $_.FullyQualifiedErrorId -like 'System.Management.Automation.PSArgumentException,*') { @{ state = 'missing' } | ConvertTo-Json -Compress }",
  "else { @{ state = 'error'; message = $_.Exception.Message } | ConvertTo-Json -Compress }",
  "}",
].join(" ");
export const POWERSHELL_ARGS: readonly string[] = ["-NoProfile", "-NonInteractive", "-Command", POWERSHELL_SCRIPT];
export const HIDE_MODELS_NOTE =
  "litellm.hideModelsOutsideGateway is set. An extension cannot hide VS Code's built-in models, so hide them through your GitHub Copilot or VS Code policy";

export const POLICY_KEYS = {
  gatewayUrl: "litellm.gatewayUrl",
  signIn: "litellm.signIn",
  lockConnection: "litellm.lockConnection",
  connectCopilotSeat: "litellm.connectCopilotSeat",
  hideModelsOutsideGateway: "litellm.hideModelsOutsideGateway",
  organization: "litellm.organization",
} as const;

const KNOWN_KEYS: ReadonlySet<string> = new Set(Object.values(POLICY_KEYS));

export type PolicySource = { readonly kind: "file"; readonly path: string } | { readonly kind: "registry"; readonly powershell: string };

export type CommandResult =
  | { readonly kind: "exited"; readonly exitCode: number; readonly stdout: string; readonly stderr: string }
  | { readonly kind: "killed"; readonly signal: string; readonly stdout: string; readonly stderr: string }
  | { readonly kind: "not_started"; readonly reason: string }
  | { readonly kind: "timed_out"; readonly afterMs: number };

export type RunCommand = (file: string, args: readonly string[]) => Promise<CommandResult>;

export const policySource = (platform: string, env: { readonly [name: string]: string | undefined }): PolicySource => {
  switch (platform) {
    case "darwin":
      return { kind: "file", path: `/Library/Application Support/LiteLLM/${POLICY_FILE_NAME}` };
    case "win32":
      return {
        kind: "registry",
        powershell: win32.join(env.SystemRoot?.trim() || DEFAULT_SYSTEM_ROOT, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"),
      };
    default:
      return { kind: "file", path: `/etc/litellm/${POLICY_FILE_NAME}` };
  }
};

export const describePolicySource = (source: PolicySource): string =>
  source.kind === "file" ? source.path : `${POLICY_REGISTRY_KEY}\\${POLICY_REGISTRY_VALUE}`;

const lastLine = (text: string): string =>
  text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line !== "")
    .at(-1) ?? "";

const scriptAnswer = (stdout: string): PolicyFileRead | undefined => {
  const answer = parseJson(lastLine(stdout));
  if (!isRecord(answer)) {
    return undefined;
  }
  switch (answer.state) {
    case "missing":
      return { kind: "missing" };
    case "value":
      return typeof answer.value === "string" ? { kind: "read", text: answer.value } : undefined;
    case "error":
      return { kind: "unreadable", reason: typeof answer.message === "string" ? answer.message : "the registry could not be read" };
    default:
      return undefined;
  }
};

const MAX_SHOWN_OUTPUT = 300;

const withOutput = (summary: string, stdout: string, stderr: string): string => {
  const output = (stderr.trim() || stdout.trim()).slice(0, MAX_SHOWN_OUTPUT);
  return output === "" ? summary : `${summary}: ${output}`;
};

export const parsePowerShellPolicy = (result: CommandResult): PolicyFileRead => {
  switch (result.kind) {
    case "not_started":
      return { kind: "reader_unavailable", reason: `PowerShell could not start: ${result.reason}` };
    case "timed_out":
      return { kind: "reader_unavailable", reason: `PowerShell did not answer within ${result.afterMs / 1000} seconds` };
    case "exited":
      return (
        scriptAnswer(result.stdout) ?? {
          kind: "reader_unavailable",
          reason: withOutput(`PowerShell exited with ${result.exitCode} without an answer`, result.stdout, result.stderr),
        }
      );
    case "killed":
      return (
        scriptAnswer(result.stdout) ?? {
          kind: "reader_unavailable",
          reason: withOutput(`PowerShell was stopped by ${result.signal} before it answered`, result.stdout, result.stderr),
        }
      );
  }
};

export const readRegistryPolicy = async (run: RunCommand, powershell: string): Promise<PolicyFileRead> =>
  parsePowerShellPolicy(await run(powershell, POWERSHELL_ARGS));

const isSignInMode = (value: unknown): value is SignInMode => value === "sso" || value === "key";

type Field<T> = { readonly value: T | undefined; readonly problem: string | undefined };

const MAX_SHOWN_VALUE = 80;

const field = <T>(
  document: Record<string, unknown>,
  key: string,
  accepts: (value: unknown) => value is T,
  expected: string,
): Field<T> => {
  if (!(key in document)) {
    return { value: undefined, problem: undefined };
  }
  const value = document[key];
  return accepts(value)
    ? { value, problem: undefined }
    : { value: undefined, problem: `${key} must be ${expected}, not ${String(JSON.stringify(value)).slice(0, MAX_SHOWN_VALUE)}` };
};

const POLICY_NAMESPACE = "litellm";
const MAX_LOOKALIKE_EDITS = 2;

const nextDistanceRow = (
  left: readonly string[],
  right: readonly string[],
  i: number,
  previous: readonly number[],
  beforePrevious: readonly number[],
): readonly number[] =>
  right.reduce<readonly number[]>(
    (row, character, index) => {
      const j = index + 1;
      const substitution = (previous[j - 1] ?? Number.POSITIVE_INFINITY) + (left[i - 1] === character ? 0 : 1);
      const deletion = (previous[j] ?? Number.POSITIVE_INFINITY) + 1;
      const insertion = (row[j - 1] ?? Number.POSITIVE_INFINITY) + 1;
      const swap =
        i > 1 && j > 1 && left[i - 1] === right[j - 2] && left[i - 2] === right[j - 1]
          ? (beforePrevious[j - 2] ?? Number.POSITIVE_INFINITY) + 1
          : Number.POSITIVE_INFINITY;
      return [...row, Math.min(substitution, deletion, insertion, swap)];
    },
    [i],
  );

export const editDistance = (leftText: string, rightText: string): number => {
  const left = [...leftText];
  const right = [...rightText];
  const firstRow: readonly number[] = [0, ...right.map((_, index) => index + 1)];
  const [, last] = left.reduce<readonly [readonly number[], readonly number[]]>(
    ([beforePrevious, previous], _, index) => [previous, nextDistanceRow(left, right, index + 1, previous, beforePrevious)],
    [firstRow, firstRow],
  );
  return last[right.length] ?? Number.POSITIVE_INFINITY;
};

const normalizedPolicyKey = (key: string): string | undefined => {
  const lower = key.toLowerCase();
  return lower.startsWith(POLICY_NAMESPACE) ? `${POLICY_NAMESPACE}${lower.slice(POLICY_NAMESPACE.length).replace(/[_.-]/g, "")}` : undefined;
};

const ROUTING_KEYS: readonly string[] = [POLICY_KEYS.gatewayUrl, POLICY_KEYS.signIn, POLICY_KEYS.lockConnection, POLICY_KEYS.connectCopilotSeat];

export const knownKeyLike = (key: string): string | undefined => {
  const normalized = normalizedPolicyKey(key);
  return normalized === undefined
    ? undefined
    : ROUTING_KEYS.find((known) => editDistance(normalizedPolicyKey(known) ?? known, normalized) <= MAX_LOOKALIKE_EDITS);
};

export const NESTED_POLICY_PROBLEM = `policy keys must use the flat ${POLICY_NAMESPACE}.<name> form, such as "${POLICY_KEYS.lockConnection}", not a nested "${POLICY_NAMESPACE}" object`;

const isBoolean = (value: unknown): value is boolean => typeof value === "boolean";
const isNonEmptyString = (value: unknown): value is string => typeof value === "string" && value.trim() !== "";
const isGatewayUrl = (value: unknown): value is string => typeof value === "string" && gatewayRoot(value) !== undefined;

const UTF8_BOM = "\uFEFF";

export const parsePolicy = (text: string): PolicyLoad => {
  const document = parseJson(text.startsWith(UTF8_BOM) ? text.slice(UTF8_BOM.length) : text);
  if (document === undefined) {
    return { kind: "broken", reason: "it is not valid JSON" };
  }
  if (!isRecord(document) || Array.isArray(document)) {
    return { kind: "broken", reason: "it is not a JSON object" };
  }
  const gatewayUrl = field(document, POLICY_KEYS.gatewayUrl, isGatewayUrl, "an http or https URL");
  const signIn = field(document, POLICY_KEYS.signIn, isSignInMode, '"sso" or "key"');
  const lockConnection = field(document, POLICY_KEYS.lockConnection, isBoolean, "true or false");
  const connectCopilotSeat = field(document, POLICY_KEYS.connectCopilotSeat, isBoolean, "true or false");
  const hideModels = field(document, POLICY_KEYS.hideModelsOutsideGateway, isBoolean, "true or false");
  const organization = field(document, POLICY_KEYS.organization, isNonEmptyString, "a non-empty string");
  const nested = isRecord(document[POLICY_NAMESPACE]) && !Array.isArray(document[POLICY_NAMESPACE]) ? [NESTED_POLICY_PROBLEM] : [];
  const unknown = Object.keys(document).filter((key) => !KNOWN_KEYS.has(key) && (nested.length === 0 || key !== POLICY_NAMESPACE));
  const lookalikes = unknown.flatMap((key) => {
    const meant = knownKeyLike(key);
    return meant === undefined ? [] : [`${key} is not a LiteLLM policy key but looks like ${meant}`];
  });
  const unknownKeys = unknown.filter((key) => knownKeyLike(key) === undefined).map((key) => `${key} is not a LiteLLM policy key, ignoring it`);
  const lockWithoutGateway =
    lockConnection.value === true && gatewayUrl.value === undefined && gatewayUrl.problem === undefined
      ? [`${POLICY_KEYS.lockConnection} is true but ${POLICY_KEYS.gatewayUrl} is missing`]
      : [];
  const problems = [
    ...[gatewayUrl, signIn, lockConnection, connectCopilotSeat, hideModels, organization]
      .map((parsed) => parsed.problem)
      .filter((problem): problem is string => problem !== undefined),
    ...nested,
    ...lockWithoutGateway,
    ...lookalikes,
  ];
  if (problems.length > 0) {
    return { kind: "broken", reason: problems.join(" and ") };
  }
  return {
    kind: "loaded",
    policy: {
      gatewayUrl: gatewayUrl.value === undefined ? undefined : gatewayRoot(gatewayUrl.value),
      signIn: signIn.value,
      lockConnection: lockConnection.value,
      connectCopilotSeat: connectCopilotSeat.value,
      hideModelsOutsideGateway: hideModels.value,
      organization: organization.value?.trim(),
    },
    warnings: unknownKeys,
  };
};

export const loadPolicy = (read: PolicyFileRead): PolicyLoad => {
  switch (read.kind) {
    case "missing":
      return { kind: "absent" };
    case "unreadable":
      return { kind: "broken", reason: read.reason };
    case "reader_unavailable":
      return { kind: "unchecked", reason: read.reason };
    case "read":
      return parsePolicy(read.text);
  }
};

const policyOf = (load: PolicyLoad): Policy | undefined => (load.kind === "loaded" ? load.policy : undefined);

const userGateway = (value: unknown): string | undefined => (typeof value === "string" ? gatewayRoot(value) : undefined);

export const policyBlockedMessage = (location: string, reason: string): string =>
  `Your organization's LiteLLM policy at ${location} could not be read (${reason}). Ask your admin to fix it`;

export const effectiveSettings = (load: PolicyLoad, user: UserSettings, location: string): EffectiveSettings => {
  const policy = policyOf(load);
  const policyGateway = policy?.gatewayUrl;
  const ownGateway = userGateway(user.gatewayUrl);
  const gateway = policyGateway ?? ownGateway;
  const locked = policy?.lockConnection === true && policyGateway !== undefined;
  return {
    blocked: load.kind === "broken" ? policyBlockedMessage(location, load.reason) : undefined,
    gatewayRoot: gateway,
    gatewaySource: policyGateway !== undefined ? "policy" : ownGateway !== undefined ? "user" : undefined,
    signIn: policy?.signIn ?? (locked || !isSignInMode(user.signIn) ? "sso" : user.signIn),
    requiredSignIn: policy?.signIn ?? (locked ? "sso" : undefined),
    connectCopilotSeat: policy?.connectCopilotSeat ?? (typeof user.connectCopilotSeat === "boolean" ? user.connectCopilotSeat : true),
    lockedGateway: locked ? policyGateway : undefined,
    organization: policy?.organization,
    hideModelsOutsideGateway: policy?.hideModelsOutsideGateway === true,
  };
};

export const organizationName = (settings: Pick<EffectiveSettings, "organization">): string =>
  settings.organization ?? "Your organization";

export const manualGroupRefusal = (settings: Pick<EffectiveSettings, "lockedGateway" | "organization">): string | undefined =>
  settings.lockedGateway === undefined
    ? undefined
    : `${organizationName(settings)} manages the LiteLLM connection and only allows the gateway at ${settings.lockedGateway}, so provider groups added by hand are turned off. Remove this provider group and sign in with LiteLLM: Sign In instead`;

export const signInModeRefusal = (
  settings: Pick<EffectiveSettings, "requiredSignIn" | "organization">,
  storedMode: SignInMode,
): string | undefined => {
  if (settings.requiredSignIn === undefined || settings.requiredSignIn === storedMode) {
    return undefined;
  }
  return settings.requiredSignIn === "sso"
    ? `${organizationName(settings)} requires SSO sign-in for LiteLLM, so the saved virtual key is not used. Sign in with SSO`
    : `${organizationName(settings)} requires a LiteLLM virtual key, so the saved SSO sign-in is not used. Sign in with a virtual key`;
};

export const lockRefusal = (
  settings: Pick<EffectiveSettings, "lockedGateway" | "organization">,
  baseUrl: string,
): string | undefined => {
  if (settings.lockedGateway === undefined || sameGateway(settings.lockedGateway, baseUrl)) {
    return undefined;
  }
  return `${organizationName(settings)} only allows the LiteLLM gateway at ${settings.lockedGateway}. Point this provider group at that URL or remove it, and sign in with LiteLLM: Sign In instead`;
};

export const sessionRouteRefusal = (
  settings: Pick<EffectiveSettings, "gatewayRoot" | "lockedGateway" | "organization">,
  routeRoot: string,
): string | undefined => {
  const locked = lockRefusal(settings, routeRoot);
  if (locked !== undefined) {
    return locked;
  }
  if (settings.gatewayRoot !== undefined && sameGateway(settings.gatewayRoot, routeRoot)) {
    return undefined;
  }
  return `This model comes from ${routeRoot}, but LiteLLM is now set to ${settings.gatewayRoot ?? "no gateway"}. Pick a model again`;
};

export const policyLogLines = (path: string, load: PolicyLoad): readonly string[] => {
  switch (load.kind) {
    case "absent":
      return [`No managed policy at ${path}`];
    case "unchecked":
      return [
        `Could not check the managed policy at ${path} (${load.reason}), and it was never read in this window, so no policy applies. A machine that blocks PowerShell must allow it for the policy to apply`,
      ];
    case "broken":
      return [policyBlockedMessage(path, load.reason), "LiteLLM sends nothing to any gateway until the policy can be read"];
    case "loaded":
      return [
        `Loaded the managed policy at ${path}`,
        ...load.warnings.map((warning) => `Managed policy: ${warning}`),
        ...(load.policy.hideModelsOutsideGateway === true ? [HIDE_MODELS_NOTE] : []),
      ];
  }
};
