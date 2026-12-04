import { Terminal } from "lucide-react";
import Image from "next/image";
import { useTranslation } from "react-i18next";

import { Badge } from "@/components/ui/badge";

import antigravityLogo from "../../../public/assets/logos/antigravity.svg";
import claudeLogo from "../../../public/assets/logos/claude.svg";
import codexLogo from "../../../public/assets/logos/codex.svg";
import cursorLogo from "../../../public/assets/logos/cursor.svg";
import geminiLogo from "../../../public/assets/logos/gemini.svg";
import type { LogEntry } from "./types";

const SUBSCRIPTION_CALL_TYPE = "antigravity_subscription_list_price_estimate";

const clients = [
  { name: "Antigravity", logo: antigravityLogo, pattern: /^(antigravity|agy)(?:[ /]|$)/i },
  { name: "Claude Code", logo: claudeLogo, pattern: /^(claude-code|claude-cli|claude code)(?:[ /]|$)/i },
  { name: "Codex", logo: codexLogo, pattern: /^codex(?:[-_][\w-]+)?(?:[ /]|$)/i },
  { name: "Gemini CLI", logo: geminiLogo, pattern: /^gemini[-_ ]?cli(?:[ /]|$)/i },
  { name: "Cursor", logo: cursorLogo, pattern: /^cursor(?:[-_][\w-]+)?(?:[ /]|$)/i },
];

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
    ? clients[0]
    : clients.find(({ pattern }) => pattern.test(agent || taggedUserAgent.trim()));

  return (
    <span className="inline-flex shrink-0 items-center gap-1.5 text-xs text-muted-foreground">
      {client ? (
        <Image src={client.logo} alt="" width={14} height={14} className="shrink-0" />
      ) : (
        <Terminal aria-hidden="true" className="size-3.5 shrink-0" />
      )}
      <span>{client?.name ?? t("logs.requestClient.unknown")}</span>{" "}
      <Badge variant={subscription ? "secondary" : "outline"}>
        {subscription ? t("logs.requestClient.subscription") : t("logs.requestClient.apiKey")}
      </Badge>
    </span>
  );
}
