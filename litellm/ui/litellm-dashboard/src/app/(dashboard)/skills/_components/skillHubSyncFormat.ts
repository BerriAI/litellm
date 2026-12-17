import type { TFunction } from "i18next";

export function shortCommitSha(sha: string | null | undefined): string | null {
  if (!sha) return null;
  const trimmed = sha.trim();
  return trimmed.length > 0 ? trimmed.slice(0, 7) : null;
}

export function formatRelativeSyncTime(
  syncedAt: string | null | undefined,
  t: TFunction,
  nowMs: number = Date.now(),
): string {
  if (!syncedAt) return t("skills.sync.neverSynced");
  const parsedMs = Date.parse(syncedAt);
  if (Number.isNaN(parsedMs)) return t("skills.sync.neverSynced");
  const diffMinutes = Math.max(0, Math.floor((nowMs - parsedMs) / 60_000));
  if (diffMinutes < 1) return t("skills.sync.justNow");
  if (diffMinutes < 60) return t("skills.sync.minutesAgo", { count: diffMinutes });
  const diffHours = Math.floor(diffMinutes / 60);
  if (diffHours < 24) return t("skills.sync.hoursAgo", { count: diffHours });
  return t("skills.sync.daysAgo", { count: Math.floor(diffHours / 24) });
}

export function formatSyncInterval(intervalMinutes: number | null | undefined, t: TFunction): string | null {
  if (intervalMinutes == null || !Number.isFinite(intervalMinutes) || intervalMinutes <= 0) return null;
  if (intervalMinutes >= 60 && intervalMinutes % 60 === 0) {
    return t("skills.sync.everyHours", { count: intervalMinutes / 60 });
  }
  return t("skills.sync.everyMinutes", { count: intervalMinutes });
}

export function formatSyncChangeSummary(
  added: readonly string[] | undefined,
  updated: readonly string[] | undefined,
  t: TFunction,
): string {
  const parts: string[] = [];
  if (added && added.length > 0) parts.push(t("skills.sync.addedCount", { count: added.length }));
  if (updated && updated.length > 0) parts.push(t("skills.sync.updatedCount", { count: updated.length }));
  return parts.length > 0 ? parts.join(", ") : t("skills.sync.upToDate");
}

export function safeHttpsRepoUrl(url: string | null | undefined): string | null {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" ? parsed.toString() : null;
  } catch {
    return null;
  }
}
