import { Terminal } from "lucide-react";
import Image from "next/image";
import { useTranslation } from "react-i18next";

import { aiToolById, aiToolForDisplay } from "@/components/shared/aiTools";
import { Badge } from "@/components/ui/badge";

import type { LogEntry } from "./types";

const SUBSCRIPTION_CALL_TYPE = "antigravity_subscription_list_price_estimate";

const requestClientForUserAgent = (userAgent: string) =>
  aiToolForDisplay(userAgent) ?? (/^claude-cli(?:[ /]|$)/i.test(userAgent.trim()) ? aiToolById("claude-code") : undefined);

export function RequestClient({ log }: { log: LogEntry }) {
  const { t } = useTranslation();
  const subscription = log.call_type === SUBSCRIPTION_CALL_TYPE;
  const taggedAgent: unknown = Array.isArray(log.request_tags)
    ? log.request_tags.find((tag: unknown) => typeof tag === "string" && tag.startsWith("User-Agent: "))
    : undefined;
  const metadataAgent: unknown = log.metadata?.user_agent;
  const taggedUserAgent = typeof taggedAgent === "string" ? taggedAgent.slice("User-Agent: ".length) : "";
  const agent = typeof metadataAgent === "string" ? metadataAgent.trim() : "";
  const client = subscription
    ? aiToolById("antigravity")
    : requestClientForUserAgent(agent || taggedUserAgent);

  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground">
      {client ? (
        <Image src={client.logo} alt="" width={14} height={14} className="shrink-0" />
      ) : (
        <Terminal aria-hidden="true" className="size-3.5 shrink-0" />
      )}
      <span>{client?.label ?? t("logs.requestClient.unknown")}</span>{" "}
      <Badge variant={subscription ? "secondary" : "outline"}>
        {subscription ? t("logs.requestClient.subscription") : t("logs.requestClient.apiKey")}
      </Badge>
    </span>
  );
}
