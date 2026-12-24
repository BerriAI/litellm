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
  | { readonly kind: "unreadable"; readonly reason: string };

export type PolicyLoad =
  | { readonly kind: "absent" }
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
  readonly signInFromPolicy: boolean;
  readonly connectCopilotSeat: boolean;
  readonly lockedGateway: string | undefined;
  readonly organization: string | undefined;
  readonly hideModelsOutsideGateway: boolean;
}

export const POLICY_FILE_NAME = "vscode-policy.json";
export const POLICY_REGISTRY_KEY = "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode";
export const POLICY_REGISTRY_VALUE = "Policy";
export const REG_QUERY_ARGS: readonly string[] = ["query", POLICY_REGISTRY_KEY, "/v", POLICY_REGISTRY_VALUE, "/reg:64"];
export const DEFAULT_SYSTEM_ROOT = "C:\\Windows";
export const REG_NOT_FOUND_EXIT_CODE = 1;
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

export type PolicySource = { readonly kind: "file"; readonly path: string } | { readonly kind: "registry"; readonly regExe: string };

export interface CommandResult {
  readonly exitCode: number;
  readonly stdout: string;
  readonly stderr: string;
}

export type RunCommand = (file: string, args: readonly string[]) => Promise<CommandResult>;

export const policySource = (platform: string, env: { readonly [name: string]: string | undefined }): PolicySource => {
  switch (platform) {
    case "darwin":
      return { kind: "file", path: `/Library/Application Support/LiteLLM/${POLICY_FILE_NAME}` };
    case "win32":
      return { kind: "registry", regExe: win32.join(env.SystemRoot?.trim() || DEFAULT_SYSTEM_ROOT, "System32", "reg.exe") };
    default:
      return { kind: "file", path: `/etc/litellm/${POLICY_FILE_NAME}` };
  }
};

export const describePolicySource = (source: PolicySource): string =>
  source.kind === "file" ? source.path : `${POLICY_REGISTRY_KEY}\\${POLICY_REGISTRY_VALUE}`;

const REG_VALUE_LINE = /^[ \t]+Policy[ \t]+(REG_\w+)[ \t]+([\s\S]*)$/im;

export const parseRegQuery = (result: CommandResult): PolicyFileRead => {
  if (result.exitCode === REG_NOT_FOUND_EXIT_CODE) {
    return { kind: "missing" };
  }
  if (result.exitCode !== 0) {
    return { kind: "unreadable", reason: `reg.exe exited with ${result.exitCode}: ${result.stderr.trim()}` };
  }
  const match = REG_VALUE_LINE.exec(result.stdout.replace(/\r\n/g, "\n"));
  const [, type, value] = match ?? [];
  if (type === undefined || value === undefined) {
    return { kind: "unreadable", reason: "reg.exe printed no Policy value" };
  }
  return type.toUpperCase() === "REG_SZ"
    ? { kind: "read", text: value.trim() }
    : { kind: "unreadable", reason: `the Policy value must be a REG_SZ string, not ${type}` };
};

export const readRegistryPolicy = async (run: RunCommand, regExe: string): Promise<PolicyFileRead> => parseRegQuery(await run(regExe, REG_QUERY_ARGS));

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
  const unknownKeys = Object.keys(document)
    .filter((key) => !KNOWN_KEYS.has(key))
    .map((key) => `${key} is not a LiteLLM policy key, ignoring it`);
  const lockWithoutGateway =
    lockConnection.value === true && gatewayUrl.value === undefined && gatewayUrl.problem === undefined
      ? [`${POLICY_KEYS.lockConnection} is true but ${POLICY_KEYS.gatewayUrl} is missing`]
      : [];
  const problems = [
    ...[gatewayUrl, signIn, lockConnection, connectCopilotSeat, hideModels, organization]
      .map((parsed) => parsed.problem)
      .filter((problem): problem is string => problem !== undefined),
    ...lockWithoutGateway,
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
  return {
    blocked: load.kind === "broken" ? policyBlockedMessage(location, load.reason) : undefined,
    gatewayRoot: gateway,
    gatewaySource: policyGateway !== undefined ? "policy" : ownGateway !== undefined ? "user" : undefined,
    signIn: policy?.signIn ?? (isSignInMode(user.signIn) ? user.signIn : "sso"),
    signInFromPolicy: policy?.signIn !== undefined,
    connectCopilotSeat: policy?.connectCopilotSeat ?? (typeof user.connectCopilotSeat === "boolean" ? user.connectCopilotSeat : true),
    lockedGateway: policy?.lockConnection === true ? policyGateway : undefined,
    organization: policy?.organization,
    hideModelsOutsideGateway: policy?.hideModelsOutsideGateway === true,
  };
};

export const organizationName = (settings: Pick<EffectiveSettings, "organization">): string =>
  settings.organization ?? "Your organization";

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
