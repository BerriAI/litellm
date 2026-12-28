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
  const credentialName =
    existingCredential && isClaudeSubscription(existingCredential) ? existingCredential.credential_name : undefined;
  const command = claudeSubscriptionCommand(
    credentialName ? "reconnect" : "connect",
    getProxyBaseUrl(),
    credentialName,
  );
  return (
    <div className="mb-4 flex flex-col gap-2 rounded-md border p-3">
      <p className="text-sm">
        {credentialName ? t("modelAdd.claudeSubscription.reconnectHelp") : t("modelAdd.claudeSubscription.connectHelp")}
      </p>
      <div className="flex items-center gap-2 rounded bg-muted px-2 py-1">
        <code className="flex-1 break-all text-xs">{command}</code>
        <CopyButton value={command} label={t("modelAdd.claudeSubscription.copyCommand")} />
      </div>
      <p className="text-sm text-muted-foreground">{t("modelAdd.claudeSubscription.manualHelp")}</p>
    </div>
  );
}
