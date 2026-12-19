import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders as render } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { useQueryState } from "nuqs";
import i18n from "@/i18n/i18n";
import { DiscoveredAgents } from "./DiscoveredAgents";

const eligibleAt = (time: string) => `Eligible at ${i18n.t("format.timestamp", { val: time })}`;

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

function openInventory(canWrite = false, searchParams = "", onUrlUpdate?: OnUrlUpdateFunction) {
  const request = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(first));
  vi.stubGlobal("fetch", request);
  render(<DiscoveredAgents token="test-token" canWrite={canWrite} />, { searchParams, onUrlUpdate });
  return request;
}

/** A poll reads source health, then reads the inventory because that health changed. */
function pollFinds(request: ReturnType<typeof openInventory>, changed: object) {
  request.mockResolvedValueOnce(Response.json(changed)).mockResolvedValueOnce(Response.json(changed));
  fireEvent(document, new Event("visibilitychange"));
}

async function openChangedInventory() {
  const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
  const request = openInventory(false, "", onUrlUpdate);
  const next = await screen.findByRole("button", { name: "Next" });
  request
    .mockResolvedValueOnce(Response.json({}, { status: 409 }))
    .mockResolvedValueOnce(Response.json({ sources: [source], stopped: false }));
  fireEvent.click(next);
  await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.get("agentCursor")).toBe("cursor"));
  expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
  return { request, next, onUrlUpdate };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Discovered agents", () => {
  it("polls source health and rereads the inventory only after a scan changes it", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ sources: [{ ...source, scanning: true }], stopped: false }));
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByText("Scanning")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls[1][0]).toMatch(/\/sources$/);
    const scanned = { ...source, inventory_revision: 2 };
    pollFinds(request, { ...first, sources: [scanned], rows: [{ ...agent, name: "Refunds" }] });
    expect(await screen.findByText("Refunds")).toBeVisible();
    expect(request.mock.calls[3][0]).toContain("/inventory");
  });

  it("rereads registrations after a minute even when no scan changed the inventory", async () => {
    const request = openInventory();
    await screen.findByText("Registered as Support");
    vi.spyOn(Date, "now").mockReturnValue(Date.now() + 60_000);
    request.mockResolvedValueOnce(
      Response.json({ ...first, rows: [{ ...agent, registration: "Registered as Sales" }] }),
    );
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByText("Registered as Sales")).toBeVisible();
    expect(request.mock.calls[1][0]).toContain("/inventory");
  });

  it("shows when each source last succeeded in the reader's format", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const successful_finish = "2026-12-18T12:00:00.123456Z";
    request.mockResolvedValueOnce(Response.json({ ...first, sources: [{ ...source, successful_finish }] }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    const time = i18n.t("format.timestamp", { val: successful_finish });
    expect(await screen.findByText(`Last success ${time}`)).toBeVisible();
  });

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
    const request = openInventory(false, `?agentSource=${eastId}&agentState=missing&agentCursor=page2`);
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(request.mock.calls[0][0]).toContain(`source_id=${eastId}`);
    expect(request.mock.calls[0][0]).toContain("state=missing");
    expect(request.mock.calls[0][0]).toContain("cursor=page2");
  });

  it("ignores a malformed source without losing the membership filter", async () => {
    const request = openInventory(false, "?agentSource=invalid&agentState=missing");
    await screen.findByText("Billing");
    expect(request.mock.calls[0][0]).not.toContain("source_id=");
    expect(request.mock.calls[0][0]).toContain("state=missing");
  });

  it("recovers from an unknown source without treating discovery as disabled", async () => {
    const request = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(Response.json({ detail: "Unknown source" }, { status: 404 }));
    vi.stubGlobal("fetch", request);
    render(<DiscoveredAgents token="test-token" canWrite={false} />, {
      searchParams: `?agentSource=${eastId}&agentCursor=old&agentState=missing`,
    });
    expect(await screen.findByText("Unknown source. Refresh to see all sources.")).toBeVisible();
    request.mockResolvedValueOnce(Response.json(first));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(request.mock.calls[1][0]).not.toMatch(/source_id=|cursor=/);
    expect(request.mock.calls[1][0]).toContain("state=missing");
  });

  it("removes the inventory when the proxy disables discovery", async () => {
    const request = openInventory(false, `?agentSource=${eastId}`);
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ detail: "Discovery disabled" }, { status: 404 }));
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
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

  it("shows Stopped instead of an unresolved wait and follows a change of state while stopped", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const waiting = { ...source, unknown_wait: true, stale: "Provider wait unknown" };
    pollFinds(request, { ...first, sources: [waiting] });
    expect(await screen.findByText("Provider wait unknown")).toBeVisible();
    pollFinds(request, { ...first, sources: [{ ...waiting, stale: "Stopped" }], stopped: true });
    expect(await screen.findByText("Stopped")).toBeVisible();
    expect(screen.queryByText("Provider wait unknown")).not.toBeInTheDocument();
    const retired = { ...waiting, state: "retired", stale: "Stopped" };
    pollFinds(request, { ...empty, sources: [retired], stopped: true });
    await waitFor(() => expect(screen.queryByText("Billing")).not.toBeInTheDocument());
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
    const { request, next, onUrlUpdate } = await openChangedInventory();
    expect(next).toBeDisabled();
    expect(request.mock.calls[1][0]).toContain("cursor=cursor");
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).not.toContain("cursor=");
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.has("agentCursor")).toBe(false));
  });

  it("keeps an invalid cursor blocked until a replacement page succeeds", async () => {
    const { request, next } = await openChangedInventory();
    let finish!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(next).toBeDisabled();
    await act(async () => finish(Response.json({}, { status: 503 })));
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(next).toBeDisabled();
    request.mockResolvedValueOnce(Response.json({ ...first, next: "new", count: 27 }));
    fireEvent(document, new Event("visibilitychange"));
    await waitFor(() => expect(next).toBeEnabled());
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(next);
    await screen.findByText("No agents in this view");
    expect(request.mock.calls.at(-1)?.[0]).toContain("cursor=new");
  });

  it.each([
    ["agentState", "missing", "state=missing"],
    ["agentSource", westId, `source_id=${westId}`],
    ["agentCursor", "restored", "cursor=restored"],
  ])("reloads inventory when navigation restores %s after a conflict", async (key, value, expected) => {
    function Navigate() {
      const [, setParam] = useQueryState(key);
      return <button onClick={() => void setParam(value)}>Back</button>;
    }
    const request = vi
      .fn<typeof fetch>()
      .mockResolvedValueOnce(Response.json(first))
      .mockResolvedValueOnce(Response.json({}, { status: 409 }))
      .mockResolvedValueOnce(Response.json({ sources: [source], stopped: false }));
    vi.stubGlobal("fetch", request);
    render(
      <>
        <Navigate />
        <DiscoveredAgents token="test-token" canWrite={false} />
      </>,
    );
    fireEvent.click(await screen.findByRole("button", { name: "Next" }));
    await screen.findByText("Inventory changed. Refresh to continue.");
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Restored" }] }));
    fireEvent.click(screen.getByRole("button", { name: "Back" }));
    expect(await screen.findByText("Restored")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).toContain(expected);
  });

  it("sends sync to the selected source and shows the earliest eligible time", async () => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 }));
    button.focus();
    fireEvent.click(button);
    expect(button).toHaveAttribute("aria-disabled", "true");
    expect(await screen.findByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    expect(button).toHaveFocus();
    expect(request.mock.calls[1][0]).toContain(`/sources/${eastId}/sync`);
    expect(request.mock.calls[1][1]?.method).toBe("POST");
  });

  it("retains a queued sync across an older response and active polls until claimed", async () => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    let finish!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    fireEvent(document, new Event("visibilitychange"));
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 }));
    fireEvent.click(button);
    expect(await screen.findByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    await act(async () => finish(Response.json(first)));
    expect(screen.getByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    pollFinds(request, {
      ...first,
      sources: [{ ...source, sync_requested: "2026-12-18T12:00:00Z", stale: "Overdue" }],
    });
    await screen.findByText("Overdue");
    expect(screen.getByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    pollFinds(request, { ...first, sources: [{ ...source, scanning: true }] });
    await screen.findByText("Scanning");
    expect(screen.queryByText(eligibleAt("2026-12-18T12:10:00Z"))).not.toBeInTheDocument();
  });

  it("keeps confirmations for each waiting source until its request leaves the queue", async () => {
    const request = openInventory(true);
    await screen.findByText("Billing");
    pollFinds(request, both);
    const other = await screen.findByRole("button", { name: "Sync West" });
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 }));
    fireEvent.click(screen.getByRole("button", { name: "Sync Finance" }));
    expect(await screen.findByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:20:00Z" }, { status: 202 }));
    fireEvent.click(other);
    expect(await screen.findByText(eligibleAt("2026-12-18T12:20:00Z"))).toBeVisible();
    expect(screen.getByText(eligibleAt("2026-12-18T12:10:00Z"))).toBeVisible();
    request.mockResolvedValueOnce(
      Response.json({ ...both, sources: [source, { ...west, sync_requested: "2026-12-18T12:00:00Z" }] }),
    );
    fireEvent(document, new Event("visibilitychange"));
    await waitFor(() => expect(screen.queryByText(eligibleAt("2026-12-18T12:10:00Z"))).not.toBeInTheDocument());
    expect(screen.getByText(eligibleAt("2026-12-18T12:20:00Z"))).toBeVisible();
    pollFinds(request, { ...both, stopped: true });
    await waitFor(() => expect(screen.queryByText(eligibleAt("2026-12-18T12:20:00Z"))).not.toBeInTheDocument());
  });

  it.each([403, 404])("keeps readable inventory after sync returns %i", async (status) => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    request.mockResolvedValueOnce(Response.json({}, { status }));
    fireEvent.click(button);
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({}, { status: 403 }));
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
  });

  it("shows why the proxy refused a sync", async () => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    request.mockResolvedValueOnce(Response.json({ detail: "Stopped or inactive" }, { status: 409 }));
    fireEvent.click(button);
    expect(await screen.findByText("Stopped or inactive")).toBeVisible();
  });

  it("keeps previous results labeled and the requested source selected after a failed filter change", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    const filter = screen.getByRole("combobox", { name: "Source" });
    fireEvent.change(filter, { target: { value: eastId } });
    expect(await screen.findByText("Discovery unavailable. Refresh to retry.")).toBeVisible();
    expect(filter).toHaveValue(eastId);
    expect(screen.getByText("Showing previous results for All sources (Listed).")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(screen.getByRole("button", { name: "Next" })).toBeDisabled();
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).toContain(`source_id=${eastId}`);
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
    fireEvent.change(screen.getByRole("combobox", { name: "Source" }), { target: { value: westId } });
    expect(await screen.findByText("West only")).toBeVisible();
    await act(async () => finish(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 })));
    expect(screen.queryByText(/Eligible at/)).not.toBeInTheDocument();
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
