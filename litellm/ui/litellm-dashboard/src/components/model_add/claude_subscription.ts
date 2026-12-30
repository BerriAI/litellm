import type { CredentialItem } from "@/components/networking";

import { inferAuthMethod } from "./credential_federation";

type ClaudeSubscriptionAction = "connect" | "reconnect" | "disconnect";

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
