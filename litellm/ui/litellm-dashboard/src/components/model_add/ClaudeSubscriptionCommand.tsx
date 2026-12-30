import { useWatch } from "react-hook-form";
import { useTranslation } from "react-i18next";

import { type CredentialItem, getProxyBaseUrl } from "@/components/networking";
import CopyButton from "@/components/shared/CopyButton";

import { claudeSubscriptionCommand, isClaudeSubscription } from "./claude_subscription";

export default function ClaudeSubscriptionCommand({
  existingCredential,
}: {
  existingCredential: CredentialItem | null;
}) {
  const { t } = useTranslation();
  const typedName: unknown = useWatch({ name: "credential_name" });
  const reconnecting = existingCredential !== null && isClaudeSubscription(existingCredential);
  const newName = existingCredential === null && typeof typedName === "string" ? typedName.trim() : undefined;
  const command = claudeSubscriptionCommand(
    reconnecting ? "reconnect" : "connect",
    getProxyBaseUrl(),
    reconnecting ? existingCredential.credential_name : newName,
  );
  return (
    <div className="mb-4 flex flex-col gap-2 rounded-md border p-3">
      <p className="text-sm">
        {reconnecting ? t("modelAdd.claudeSubscription.reconnectHelp") : t("modelAdd.claudeSubscription.connectHelp")}
      </p>
      <div className="flex items-center gap-2 rounded bg-muted px-2 py-1">
        <code className="flex-1 break-all text-xs">{command}</code>
        <CopyButton value={command} label={t("modelAdd.claudeSubscription.copyCommand")} />
      </div>
      <p className="text-sm text-muted-foreground">{t("modelAdd.claudeSubscription.manualHelp")}</p>
    </div>
  );
}
