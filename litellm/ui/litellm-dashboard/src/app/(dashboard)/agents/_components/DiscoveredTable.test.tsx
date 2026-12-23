import { screen } from "@testing-library/react";
import { renderWithProviders } from "@/../tests/test-utils";
import { describe, expect, it, vi } from "vitest";
import { DiscoveredTable } from "./DiscoveredTable";
import type { DiscoveredAgent, Registration } from "./discoveryTypes";

const agent = {
  source_id: "00000000-0000-4000-8000-000000000001",
  external_id: "cloud-id",
  name: "Billing",
  version: null,
  first_seen: "2026-12-18T12:00:00Z",
  last_seen: "2026-12-18T12:00:00Z",
  missing_since: null,
};
const registeredAs = (name: string, version: string | null = null): Registration => ({
  status: "registered",
  agents: [{ name, version }],
  reason: null,
});

describe("Discovered table", () => {
  it.each<[Registration, string]>([
    [registeredAs("Support", "3"), "Registered as Support (version 3)"],
    [
      {
        status: "registered",
        agents: [
          { name: "Support", version: null },
          { name: "Sales", version: null },
        ],
        reason: null,
      },
      "Registered as Support, Sales",
    ],
    [{ status: "not_registered", agents: [], reason: null }, "No matching registration"],
    [{ status: "unknown", agents: [], reason: "lookup_unavailable" }, "Unknown. Registration lookup unavailable"],
    [{ status: "unknown", agents: [], reason: "stale_source" }, "Unknown. Stale source"],
    [
      { status: "unknown", agents: [{ name: "Helper", version: null }], reason: "unresolved_registration" },
      "Unknown. Could not rule out: Helper",
    ],
  ])("describes the registration %j", (registration, text) => {
    const row: DiscoveredAgent = { ...agent, registration };
    renderWithProviders(
      <DiscoveredTable rows={[row]} sources={[]} conflicted={false} selection="" onSelect={vi.fn()} />,
    );
    expect(screen.getByRole("cell", { name: text })).toBeVisible();
  });
});
