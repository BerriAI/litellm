import { screen } from "@testing-library/react";
import { renderWithProviders } from "@/../tests/test-utils";
import { describe, expect, it, vi } from "vitest";
import i18n from "@/i18n/i18n";
import { DiscoveredSource } from "./DiscoveredSource";
import type { Source } from "./discoveryTypes";

const source = {
  provider: "aws_agentcore" as const,
  identity_ref: "qa",
  interval_seconds: 300,
  source_id: "00000000-0000-4000-8000-000000000001",
  name: "Finance",
  scope: "production",
  revision: 1,
  inventory_revision: 1,
  state: "active" as const,
  due: "2026-12-18T12:00:00Z",
  attempted: null,
  successful_start: null,
  successful_finish: null,
  sync_requested: null,
  result: null,
  error: null,
  eligible: null,
  retry_after: null,
  scanning: false,
  stale: null,
};

function show(changed: Partial<Source>) {
  const shown: Source = { ...source, ...changed };
  renderWithProviders(
    <DiscoveredSource source={shown} stopped={false} canWrite={false} syncPending={false} onSync={vi.fn()} />,
  );
}

describe("Discovered source", () => {
  it("shows when each source last succeeded in the reader's format", () => {
    const successful_finish = "2026-12-18T12:00:00.123456Z";
    show({ successful_finish });
    const time = i18n.t("format.timestamp", { val: successful_finish });
    expect(screen.getByText(`Last success ${time}`)).toBeVisible();
  });

  it("says when a source is scanning", () => {
    show({ scanning: true });
    expect(screen.getByText("Scanning")).toBeVisible();
  });

  it("shows why a paused source stopped and until when its account waits", () => {
    const retry_after = "2026-12-18T13:00:00Z";
    const paused = { state: "paused", stale: "paused", error: "limit", retry_after } as const;
    show(paused);
    expect(screen.getByText("Paused")).toBeVisible();
    expect(screen.getByText("The scan exceeded a size limit")).toBeVisible();
    const time = i18n.t("format.timestamp", { val: retry_after });
    expect(screen.getByText(`Provider retry after ${time}`)).toBeVisible();
  });

  it.each([
    ["stopped", "Stopped"],
    ["paused", "Paused"],
    ["retired", "Retired"],
    ["never_scanned", "Waiting for the first scan"],
    ["failed", "Last scan failed"],
    ["cancelled", "Last scan cancelled"],
    ["overdue", "Scan overdue"],
    ["awaiting_resume", "Waiting for a scan after Resume"],
  ] as const)("names the %s stale value", (stale, text) => {
    show({ stale });
    expect(screen.getByText(text)).toBeVisible();
  });

  it.each([
    ["denied", "The cloud denied access"],
    ["throttled", "The cloud limited the request rate"],
    ["timeout", "The scan timed out"],
    ["invalid", "The cloud returned an invalid response"],
    ["scope", "The configured account or project was not found or did not match"],
    ["limit", "The scan exceeded a size limit"],
    ["crash", "The scan stopped unexpectedly"],
    ["internal", "The proxy could not complete the scan"],
    ["transient", "The cloud was temporarily unavailable"],
  ] as const)("explains a source's %s error", (error, text) => {
    show({ stale: "failed", error });
    expect(screen.getByText(text)).toBeVisible();
  });
});
