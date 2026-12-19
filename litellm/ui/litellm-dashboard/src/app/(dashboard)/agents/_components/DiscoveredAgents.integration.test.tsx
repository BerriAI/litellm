import { fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { DiscoveredAgents } from "./DiscoveredAgents";

const eastId = "00000000-0000-4000-8000-000000000001";
const westId = "00000000-0000-4000-8000-000000000002";
const source = {
  source_id: eastId,
  name: "Finance",
  scope: "production",
  state: "active",
  sync_requested: null,
  inventory_revision: 1,
};
const agent = { source_id: eastId, external_id: "cloud-id", name: "Billing", registration: "Registered as Support" };
const first = {
  sources: [source],
  stopped: false,
  rows: [agent],
  covered: 1,
  configured: 1,
  count: 26,
  next: "cursor",
};

const empty = { ...first, rows: [], count: 0, next: null };
const west = { ...source, source_id: westId, name: "West" };
const both = {
  ...first,
  sources: [source, west],
  rows: [
    { ...agent, version: "East version" },
    { ...agent, source_id: westId, version: "West version" },
  ],
};

function openInventory(searchParams = "", onUrlUpdate?: OnUrlUpdateFunction) {
  const request = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(first));
  vi.stubGlobal("fetch", request);
  render(<DiscoveredAgents token="test-token" />, { searchParams, onUrlUpdate });
  return request;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Discovered agents", () => {
  it("ignores a malformed source without losing the membership filter", async () => {
    const request = openInventory("?agentSource=invalid&agentState=missing");
    await screen.findByText("Billing");
    expect(request.mock.calls[0][0]).not.toContain("source_id=");
    expect(request.mock.calls[0][0]).toContain("state=missing");
  });

  it.each([404, 503])("keeps rows on an ordinary %i and clears them on access loss", async (status) => {
    const request = openInventory();
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(screen.queryByRole("button", { name: /^Sync/ })).not.toBeInTheDocument();
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(Response.json({}, { status }));
    fireEvent.click(refresh);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Registered as Support")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({}, { status: 403 }));
    fireEvent.click(refresh);
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
  });

  it("opens only the selected source's version when two agents share an external ID", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json(both));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByText("West version");
    const [eastAgent, westAgent] = screen.getAllByText("Billing");
    fireEvent.click(eastAgent);
    await waitFor(() => expect(screen.getByText("East version")).toBeVisible());
    expect(screen.getByText("West version")).not.toBeVisible();
    fireEvent.click(westAgent);
    await waitFor(() => expect(screen.getByText("East version")).not.toBeVisible());
    expect(screen.getByText("West version")).toBeVisible();
  });

  it("selects details by both IDs and clears them on filtering", async () => {
    const request = openInventory();
    fireEvent.click(await screen.findByText("Billing"));
    await waitFor(() => expect(screen.getByText("cloud-id")).toBeVisible());
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.change(screen.getByRole("combobox", { name: "Status" }), { target: { value: "missing" } });
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls[1][0]).toContain("state=missing");
    expect(screen.queryByText("cloud-id")).not.toBeInTheDocument();
  });
});
