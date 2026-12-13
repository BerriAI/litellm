import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { renderWithProviders as render } from "@/../tests/test-utils";
import type { SkillHubSyncResult, SkillHubSyncStatus } from "@/components/claude_code_plugins/types";
import { SkillHubSyncBar } from "./SkillHubSyncBar";

const baseStatus: SkillHubSyncStatus = {
  enabled: true,
  repo: "acme/agent-skills",
  url: "https://github.com/acme/agent-skills",
  ref: "main",
  interval_minutes: 15,
  last_synced_at: new Date(Date.now() - 5 * 60_000).toISOString(),
  last_commit_sha: "4a8f12b901234567890abcdef1234567890abcde",
  last_added: [],
  last_updated: [],
  last_unchanged: 2,
  last_error: null,
};

describe("SkillHubSyncBar", () => {
  it("renders nothing when sync is disabled", () => {
    render(
      <SkillHubSyncBar
        status={{ enabled: false }}
        canSync
        isSyncing={false}
        onSyncNow={vi.fn()}
      />,
    );
    expect(screen.queryByTestId("skill-hub-sync-bar")).not.toBeInTheDocument();
  });

  it("shows repo, branch, short commit SHA, interval, and triggers Sync now for admins", async () => {
    const user = userEvent.setup();
    const onSyncNow = vi.fn();
    render(
      <SkillHubSyncBar
        status={baseStatus}
        canSync
        isSyncing={false}
        onSyncNow={onSyncNow}
      />,
    );

    expect(screen.getByRole("link", { name: "acme/agent-skills" })).toHaveAttribute(
      "href",
      "https://github.com/acme/agent-skills",
    );
    expect(screen.getByText("main")).toBeInTheDocument();
    expect(screen.getByText("4a8f12b")).toBeInTheDocument();
    expect(screen.getByText(/every 15m/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Sync now" }));
    expect(onSyncNow).toHaveBeenCalledTimes(1);
  });

  it("hides Sync now button for non-admins", () => {
    render(
      <SkillHubSyncBar
        status={baseStatus}
        canSync={false}
        isSyncing={false}
        onSyncNow={vi.fn()}
      />,
    );
    expect(screen.queryByRole("button", { name: "Sync now" })).not.toBeInTheDocument();
  });

  it("shows pulling state while syncing and change summary after manual sync", () => {
    const { rerender } = render(
      <SkillHubSyncBar
        status={baseStatus}
        canSync
        isSyncing
        onSyncNow={vi.fn()}
      />,
    );

    expect(screen.getByRole("status")).toHaveTextContent("Pulling main");
    expect(screen.getByRole("button", { name: "Syncing…" })).toBeDisabled();

    const manualResult: SkillHubSyncResult = {
      status: "success",
      repo: "acme/agent-skills",
      ref: "main",
      commit_sha: "9c2e71f000000000000000000000000000000000",
      synced_at: new Date().toISOString(),
      added: ["incident-review"],
      updated: ["docx"],
      unchanged: ["pdf"],
      failed: [],
      error: null,
    };

    rerender(
      <SkillHubSyncBar
        status={baseStatus}
        canSync
        isSyncing={false}
        lastManualResult={manualResult}
        onSyncNow={vi.fn()}
      />,
    );

    expect(screen.getByText("9c2e71f")).toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("1 added, 1 updated");
  });
});
