import type { TFunction } from "i18next";
import type { DiscoveredAgent, Source } from "./discoveryTypes";

export type Match = "matched" | "possible" | "none" | "unchecked";

export function matchOf({ registration }: DiscoveredAgent): Match {
  if (registration.status === "registered") return "matched";
  if (registration.reason === "unresolved_registration") return "possible";
  return registration.reason === "lookup_unavailable" ? "unchecked" : "none";
}

export const isUnmatched = (agent: DiscoveredAgent) => ["none", "possible"].includes(matchOf(agent));

export const CLOUDS = {
  aws_agentcore: { name: "AWS", logo: "/ui/assets/logos/aws_mark.svg", agentType: "bedrock_agentcore" },
  azure_foundry: { name: "Azure", logo: "/ui/assets/logos/azure_ai_foundry.png", agentType: "azure_ai_foundry" },
  vertex_ai: { name: "Google Cloud", logo: "/ui/assets/logos/google.svg", agentType: "vertex_agent_engine" },
} as const;

export function scopeOf({ provider, account, region, project }: Source): string {
  if (provider === "azure_foundry") return `${account} / ${project}`;
  return [provider === "vertex_ai" ? project : account, region].filter(Boolean).join(" · ");
}

export function relativeTime(iso: string, now: number, t: TFunction): string {
  const minutes = Math.floor((now - Date.parse(iso)) / 60000);
  if (minutes < 1) return t("agents.discovery.ago.now");
  if (minutes < 60) return t("agents.discovery.ago.minutes", { count: minutes });
  const hours = Math.floor(minutes / 60);
  if (hours < 24) return t("agents.discovery.ago.hours", { count: hours });
  return t("agents.discovery.ago.days", { count: Math.floor(hours / 24) });
}

export type Tone = "success" | "busy" | "idle" | "warning" | "error";

export interface AccountStatus {
  tone: Tone;
  text: string;
}

export function accountStatus(source: Source, syncing: boolean, now: number, t: TFunction): AccountStatus {
  const status = (tone: Tone, text: string) => ({ tone, text });
  const failure = source.result === "failed" && source.error ? source.error : null;
  if (syncing) return status("busy", t("agents.discovery.status.syncing"));
  if (source.state === "paused") {
    // Only a scan that hit a limit or kept crashing pauses its own source.
    return failure === "limit" || failure === "crash"
      ? status("error", t(`agents.discovery.status.autoPaused.${failure}`))
      : status("idle", t("agents.discovery.status.paused"));
  }
  if (failure === "throttled") {
    const retry = source.retry_after ?? source.eligible ?? source.due;
    const time = new Date(retry).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
    return status("warning", t("agents.discovery.status.throttled", { time }));
  }
  if (failure) return status("error", t(`agents.discovery.failure.${failure}`));
  if (source.result === "cancelled") return status("warning", t("agents.discovery.status.cancelled"));
  if (!source.successful_finish) return status("idle", t("agents.discovery.status.neverSynced"));
  const text = t("agents.discovery.status.synced", { ago: relativeTime(source.successful_finish, now, t) });
  if (source.stale === "overdue") return status("warning", text);
  return status(source.stale ? "idle" : "success", text);
}
