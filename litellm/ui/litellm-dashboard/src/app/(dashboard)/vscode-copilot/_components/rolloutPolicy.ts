import { productNames } from "@/i18n/untranslated/productNames";

export type SignIn = "sso" | "key";

export interface RolloutSettings {
  readonly gatewayUrl: string;
  readonly signIn: SignIn;
  readonly lockConnection: boolean;
  readonly connectCopilotSeat: boolean;
  readonly hideModelsOutsideGateway: boolean;
  readonly organization: string;
}

export const POLICY_FILENAME = "vscode-policy.json";

export const POLICY_LOCATIONS = [
  { os: productNames.macOS, path: "/Library/Application Support/LiteLLM/vscode-policy.json" },
  { os: productNames.windows, path: "HKLM\\SOFTWARE\\Policies\\LiteLLM\\VSCode\\Policy (REG_SZ)" },
  { os: productNames.linux, path: "/etc/litellm/vscode-policy.json" },
] as const;

const GATEWAY_PROTOCOLS: ReadonlySet<string> = new Set(["http:", "https:"]);

export const isGatewayUrl = (value: string): boolean => {
  const root = value.trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  try {
    return GATEWAY_PROTOCOLS.has(new URL(root).protocol);
  } catch {
    return false;
  }
};

export const policyJson = (settings: RolloutSettings): string => {
  const organization = settings.organization.trim();
  const policy = {
    "litellm.gatewayUrl": settings.gatewayUrl.trim(),
    "litellm.signIn": settings.signIn,
    "litellm.lockConnection": settings.lockConnection,
    "litellm.connectCopilotSeat": settings.connectCopilotSeat,
    "litellm.hideModelsOutsideGateway": settings.hideModelsOutsideGateway,
    ...(organization ? { "litellm.organization": organization } : {}),
  };
  return JSON.stringify(policy, null, 2);
};
