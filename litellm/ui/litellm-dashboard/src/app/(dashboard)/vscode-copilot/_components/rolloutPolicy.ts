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

const GATEWAY_URL =
  /^https?:\/\/(?:[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?(?:\.[a-z0-9_](?:[a-z0-9_-]*[a-z0-9_])?)*|\[[0-9a-f:.]+\])(?::\d{1,5})?(?:\/\S*)?$/i;

export const isGatewayUrl = (value: string): boolean => {
  const root = value.trim().replace(/\/+$/, "").replace(/\/v1$/, "");
  if (!GATEWAY_URL.test(root)) return false;
  try {
    return Boolean(new URL(root).host);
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
