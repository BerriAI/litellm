import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import { DiscoveredAgents } from "./DiscoveredAgents";

const source = { source_id: "east", name: "Finance", scope: "production", state: "active" };
const agent = { source_id: "east", external_id: "cloud-id", name: "Billing", registration: "Registered as Support" };
const first = { sources: [source], rows: [agent], covered: 1, configured: 1, count: 26, next: "cursor" };

const empty = { ...first, rows: [], count: 0, next: null };
const west = { ...source, source_id: "west", name: "West" };
const both = {
  ...first,
  sources: [source, west],
  rows: [
    { ...agent, version: "East version" },
    { ...agent, source_id: "west", version: "West version" },
  ],
};

function openInventory(canWrite = false, searchParams = "") {
  const request = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(first));
  vi.stubGlobal("fetch", request);
  render(<DiscoveredAgents token="test-token" canWrite={canWrite} />, { searchParams });
  return request;
}

afterEach(() => vi.unstubAllGlobals());

describe("Discovered agents", () => {
  it("distinguishes pending inventory from a completed empty scan", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(
      Response.json({ ...empty, covered: 0, sources: [{ ...source, stale: "Pending first scan" }] }),
    );
    fireEvent.click(refresh);
    expect(await screen.findByText("No fresh scan results yet.")).toBeVisible();
    expect(screen.queryByText("No agents in this view")).not.toBeInTheDocument();
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(refresh);
    expect(await screen.findByText("No agents in this view")).toBeVisible();
  });

  it("explains retained rows when no source is fresh", async () => {
    const request = openInventory(false, "?agentState=missing");
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, count: 0, covered: 0 }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No fresh sources. Showing the last known inventory.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
  });

  it("restores the selected source, membership and cursor from the URL", async () => {
    const request = openInventory(false, "?agentSource=east&agentState=missing&agentCursor=page2");
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(request.mock.calls[0][0]).toContain("source_id=east");
    expect(request.mock.calls[0][0]).toContain("state=missing");
    expect(request.mock.calls[0][0]).toContain("cursor=page2");
  });

  it("keeps rows on a transient error and clears them on access loss", async () => {
    const request = openInventory();
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(screen.queryByRole("button", { name: /^Sync/ })).not.toBeInTheDocument();
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(refresh);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Registered as Support")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({}, { status: 403 }));
    fireEvent.click(refresh);
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
  });

  it("retries the same cursor immediately after a temporary page failure", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(next);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Last" }], next: null }));
    fireEvent.click(next);
    expect(await screen.findByText("Last")).toBeVisible();
    expect(request.mock.calls[2][0]).toContain("cursor=cursor");
  });

  it("keeps keyboard focus on Next when the last page arrives", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Last" }], next: null }));
    next.focus();
    fireEvent.click(next);
    expect(await screen.findByText("Last")).toBeVisible();
    expect(next).toHaveFocus();
    expect(next).toHaveAttribute("aria-disabled", "true");
  });

  it("withholds a negative match when Stop follows a snapshot conflict", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(
      Response.json({ ...first, rows: [{ ...agent, registration: "No matching registration" }] }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No matching registration")).toBeVisible();
    request
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({ sources: [{ ...source, stale: "Stopped" }], stopped: true }));
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText(/Stopped/)).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(screen.queryByText("No matching registration")).not.toBeInTheDocument();
  });

  it("restores the snapshot warning when source health recovers", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.click(next);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({ sources: [{ ...source, name: "Accounts" }], stopped: false }));
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
    expect(screen.queryByText("Discovery unavailable. Refresh to retry.")).not.toBeInTheDocument();
    expect(next).toBeDisabled();
  });

  it("refreshes from the first page after a snapshot conflict", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({ sources: [source], stopped: false }));
    fireEvent.click(next);
    expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
    expect(next).toBeDisabled();
    expect(request.mock.calls[1][0]).toContain("cursor=cursor");
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).not.toContain("cursor=");
  });

  it("sends sync to the selected source and shows the earliest eligible time", async () => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    request.mockResolvedValueOnce(Response.json({ eligible: "12:10" }, { status: 202 }));
    button.focus();
    fireEvent.click(button);
    expect(button).toHaveAttribute("aria-disabled", "true");
    expect(await screen.findByText("Eligible at 12:10")).toBeVisible();
    expect(button).toHaveFocus();
    expect(request.mock.calls[1][0]).toContain("/sources/east/sync");
    expect(request.mock.calls[1][1]?.method).toBe("POST");
  });

  it("keeps previous results labeled and the requested source selected after a failed filter change", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    const filter = screen.getByRole("combobox", { name: "Source" });
    fireEvent.change(filter, { target: { value: "east" } });
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(filter).toHaveValue("east");
    expect(screen.getByText("Showing previous results for All sources (Listed).")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).toContain("source_id=east");
    expect(screen.queryByText(/Showing previous results/)).not.toBeInTheDocument();
  });

  it("keeps a late East sync confirmation off the West view", async () => {
    const request = openInventory(true);
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json(both));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await screen.findByText("West version");
    let finish!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    expect(screen.getByRole("button", { name: "Sync West" })).toBeVisible();
    fireEvent.click(screen.getByRole("button", { name: "Sync Finance" }));
    request.mockResolvedValueOnce(Response.json({ ...both, rows: [{ ...both.rows[1], name: "West only" }] }));
    fireEvent.change(screen.getByRole("combobox", { name: "Source" }), { target: { value: "west" } });
    expect(await screen.findByText("West only")).toBeVisible();
    await act(async () => finish(Response.json({ eligible: "12:10" }, { status: 202 })));
    expect(screen.queryByText(/12:10/)).not.toBeInTheDocument();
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
