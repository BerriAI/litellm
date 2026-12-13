import { describe, expect, it } from "vitest";
import i18n from "@/i18n/i18n";
import {
  formatRelativeSyncTime,
  formatSyncChangeSummary,
  formatSyncInterval,
  safeHttpsRepoUrl,
  shortCommitSha,
} from "./skillHubSyncFormat";

const t = i18n.t.bind(i18n);

describe("skillHubSyncFormat", () => {
  it("truncates commit SHA to 7 characters", () => {
    expect(shortCommitSha("abc1234567890def")).toBe("abc1234");
    expect(shortCommitSha("  ")).toBeNull();
    expect(shortCommitSha(null)).toBeNull();
  });

  it("formats relative sync times across minutes, hours, and days", () => {
    const now = Date.parse("2026-12-13T12:00:00Z");
    expect(formatRelativeSyncTime(null, t, now)).toBe("Not synced yet");
    expect(formatRelativeSyncTime("2026-12-13T11:59:45Z", t, now)).toBe("just now");
    expect(formatRelativeSyncTime("2026-12-13T11:55:00Z", t, now)).toBe("5m ago");
    expect(formatRelativeSyncTime("2026-12-13T09:00:00Z", t, now)).toBe("3h ago");
    expect(formatRelativeSyncTime("2026-12-11T12:00:00Z", t, now)).toBe("2d ago");
  });

  it("formats sync intervals in minutes or whole hours", () => {
    expect(formatSyncInterval(15, t)).toBe("every 15m");
    expect(formatSyncInterval(60, t)).toBe("every 1h");
    expect(formatSyncInterval(120, t)).toBe("every 2h");
    expect(formatSyncInterval(90, t)).toBe("every 90m");
    expect(formatSyncInterval(null, t)).toBeNull();
  });

  it("formats added and updated change counts", () => {
    expect(formatSyncChangeSummary(["incident-review"], ["docx"], t)).toBe("1 added, 1 updated");
    expect(formatSyncChangeSummary(["a", "b"], [], t)).toBe("2 added");
    expect(formatSyncChangeSummary([], [], t)).toBe("Up to date");
  });

  it("only allows https repository URLs", () => {
    expect(safeHttpsRepoUrl("https://github.com/acme/skills")).toBe("https://github.com/acme/skills");
    expect(safeHttpsRepoUrl("javascript:alert(1)")).toBeNull();
    expect(safeHttpsRepoUrl("http://github.com/acme/skills")).toBeNull();
  });
});
