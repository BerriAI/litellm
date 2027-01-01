import type { CredentialItem } from "@/components/networking";
import { extractProxyErrorMessage } from "@/lib/http/client";
import { isMaskedSecret } from "@/utils/maskedSecretUtils";

import { inferAuthMethod } from "./credential_federation";

type ClaudeSubscriptionAction = "connect" | "reconnect" | "disconnect";

const SETUP_TOKEN_LIFETIME_MS = 365 * 24 * 60 * 60 * 1000;

export type ClaudeSubscriptionExpiry = { status: "active" | "expired"; expiresAt: Date };

const shellQuote = (value: string): string =>
  /^[\w@%+=:,./-]+$/.test(value) ? value : `'${value.replaceAll("'", `'\\''`)}'`;

export const claudeSubscriptionCommand = (
  action: ClaudeSubscriptionAction,
  proxyUrl: string,
  credentialName?: string,
): string => {
  const command = `lite --base-url ${shellQuote(proxyUrl)} claude ${action}`;
  if (!credentialName) return command;
  return `${command} ${credentialName.startsWith("-") ? "-- " : ""}${shellQuote(credentialName)}`;
};

export const isClaudeSubscription = (credential: CredentialItem): boolean =>
  inferAuthMethod(credential.credential_values) === "claude_subscription";

export const claudeSubscriptionExpiry = (credential: CredentialItem, now: Date): ClaudeSubscriptionExpiry | null => {
  const recorded = credential.credential_info?.claude_subscription_expires_at;
  if (!recorded || !isClaudeSubscription(credential)) return null;
  const expiresAt = new Date(recorded);
  if (Number.isNaN(expiresAt.getTime())) return null;
  return { status: expiresAt <= now ? "expired" : "active", expiresAt };
};

/** Expiry to save with a newly pasted setup token. Anthropic does not report one, so it counts from now as `lite claude` does. */
export const newSetupTokenInfo = (
  credentialValues: Record<string, unknown>,
  now: Date,
): Pick<CredentialItem["credential_info"], "claude_subscription_expires_at"> => {
  const token = credentialValues.api_key;
  const isReference = typeof token === "string" && (isMaskedSecret(token) || token.startsWith("os.environ/"));
  const pasted = typeof token === "string" && token !== "" && !isReference;
  if (!pasted || inferAuthMethod(credentialValues) !== "claude_subscription") return {};
  return { claude_subscription_expires_at: new Date(now.getTime() + SETUP_TOKEN_LIFETIME_MS).toISOString() };
};

interface CredentialDeployment {
  model_name?: string | null;
  model_info?: { id?: string | null; db_model?: boolean | null } | null;
  litellm_params?: { litellm_credential_name?: string | null } | null;
}

interface SubscriptionGateway {
  listDeployments: () => Promise<readonly CredentialDeployment[]>;
  deleteModel: (modelId: string) => Promise<unknown>;
  deleteCredential: (credentialName: string) => Promise<unknown>;
}

export class ConfigFileModelsError extends Error {
  constructor(readonly modelNames: readonly string[]) {
    super(`Models defined in config.yaml use this credential: ${modelNames.join(", ")}`);
  }
}

const isAlreadyDeleted = (error: unknown): boolean => /not found in db/i.test(extractProxyErrorMessage(error));

/**
 * Deletes the models first, so a failure leaves the credential in place to retry from.
 * The proxy cannot delete a model defined in config.yaml, so one of those stops it before anything is deleted.
 */
export const disconnectClaudeSubscription = async (
  credential: CredentialItem,
  gateway: SubscriptionGateway,
): Promise<void> => {
  const deployments = await gateway.listDeployments();
  const using = deployments.filter(
    (deployment) => deployment.litellm_params?.litellm_credential_name === credential.credential_name,
  );
  const fromConfigFile = using.filter((deployment) => deployment.model_info?.db_model === false);
  if (fromConfigFile.length > 0) {
    throw new ConfigFileModelsError([
      ...new Set(fromConfigFile.map((deployment) => deployment.model_name ?? deployment.model_info?.id ?? "")),
    ]);
  }
  const listed = using.flatMap((deployment) => deployment.model_info?.id ?? []);
  const usedElsewhere = new Set(
    deployments.filter((deployment) => !using.includes(deployment)).map((deployment) => deployment.model_info?.id),
  );
  const recorded = (credential.credential_info?.claude_subscription_model_ids ?? []).filter(
    (modelId) => !usedElsewhere.has(modelId),
  );
  for (const modelId of new Set([...listed, ...recorded])) {
    try {
      await gateway.deleteModel(modelId);
    } catch (error) {
      if (!isAlreadyDeleted(error)) throw error;
    }
  }
  await gateway.deleteCredential(credential.credential_name);
};
