import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import { renderWithProviders } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import i18n from "@/i18n/i18n";
import zhCN from "@/i18n/locales/zh-CN.json";
import { DiscoveredAgents } from "./DiscoveredAgents";

// The adapter's reset also runs on later renders, where it can drop a filter change.
const render: typeof renderWithProviders = (ui, options) =>
  renderWithProviders(ui, { resetUrlUpdateQueueOnMount: false, ...options });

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
const registeredAs = (name: string, version: string | null = null) => ({
  status: "registered",
  agents: [{ name, version }],
  reason: null,
});
const notRegistered = { status: "not_registered", agents: [], reason: null };
const agent = { source_id: eastId, external_id: "cloud-id", name: "Billing", registration: registeredAs("Support") };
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

const failure = (code: string, status: number) =>
  Response.json({ detail: { code, message: `Server sentence for ${code}` } }, { status });
const conflict = () => failure("inventory_changed", 409);
const gone = () => Response.json({ detail: "Not Found" }, { status: 404 });
const accessLoss = [
  ["401", () => Response.json({ error: { message: "Expired" } }, { status: 401 })],
  ["403", () => failure("forbidden", 403)],
  ["404 without a code", gone],
] as const;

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

afterEach(async () => {
  await i18n.changeLanguage("en");
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("Discovered agents", () => {
  it("distinguishes pending inventory from a completed empty scan", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const refresh = screen.getByRole("button", { name: "Refresh" });
    request.mockResolvedValueOnce(
      Response.json({ ...empty, covered: 0, sources: [{ ...source, stale: "never_scanned" }] }),
    );
    fireEvent.click(refresh);
    expect(await screen.findByText("No fresh scan results yet.")).toBeVisible();
    expect(screen.queryByText("No agents in this view")).not.toBeInTheDocument();
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(refresh);
    expect(await screen.findByText("No agents in this view")).toBeVisible();
  });

  it("words a count of one as one agent", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, count: 1 }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("1 agent in fresh results (1 of 1 sources)")).toBeVisible();
  });

  it("explains retained rows when no source is fresh", async () => {
    const request = openInventory(false, "?agentState=missing");
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, count: 0, covered: 0 }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No fresh sources. Showing the last known inventory.")).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
  });

  it("tells a retired source apart from the active one that reuses its name", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    const retired = { ...west, name: "Finance", state: "retired" };
    request.mockResolvedValueOnce(Response.json({ ...both, sources: [source, retired] }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByRole("option", { name: "Finance (retired)" })).toHaveValue(westId);
    expect(screen.getByRole("option", { name: "Finance" })).toHaveValue(eastId);
    expect(screen.getByRole("cell", { name: "Finance (retired)" })).toBeVisible();
  });

  it.each(accessLoss)("removes the inventory when a poll returns %s", async (_, response) => {
    const request = openInventory(false, `?agentSource=${eastId}`);
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(response());
    fireEvent(document, new Event("visibilitychange"));
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Billing")).not.toBeInTheDocument();
  });

  it.each([
    ["an unavailable proxy", () => failure("unavailable", 503), "Discovery unavailable. Refresh to retry."],
    ["an unknown source", () => failure("unknown_source", 404), "Unknown source. Refresh to see all sources."],
    ["an invalid request", () => failure("invalid_input", 400), "Invalid request. Refresh to start over."],
    ["a bare server error", () => Response.json({}, { status: 500 }), "Discovery unavailable. Refresh to retry."],
  ])("keeps rows after %s and explains it", async (_, response, message) => {
    const request = openInventory();
    expect(await screen.findByText("Billing")).toBeVisible();
    expect(screen.queryByRole("button", { name: /^Sync/ })).not.toBeInTheDocument();
    request.mockResolvedValueOnce(response());
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText(message)).toBeVisible();
    expect(screen.getByText("Registered as Support")).toBeVisible();
    expect(screen.queryByText(/Server sentence/)).not.toBeInTheDocument();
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

  it("keeps keyboard focus on Next after a snapshot conflict", async () => {
    const request = openInventory();
    const next = await screen.findByRole("button", { name: "Next" });
    request.mockResolvedValueOnce(conflict());
    next.focus();
    fireEvent.click(next);
    expect(await screen.findByText("Inventory changed. Refresh to continue.")).toBeVisible();
    expect(next).toHaveFocus();
    expect(next).toHaveAttribute("aria-disabled", "true");
  });

  it("withholds a negative match when Stop follows a snapshot conflict", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, registration: notRegistered }] }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No matching registration")).toBeVisible();
    request
      .mockResolvedValueOnce(conflict())
      .mockResolvedValueOnce(Response.json({ sources: [{ ...source, stale: "stopped" }], stopped: true }));
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText(/Stopped/)).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(screen.queryByText("No matching registration")).not.toBeInTheDocument();
    expect(screen.getByText("Unknown. Refresh inventory to check registration.")).toBeVisible();
  });

  it("follows a source's change of state while stopped", async () => {
    const request = openInventory();
    await screen.findByText("Billing");
    pollFinds(request, { ...first, sources: [{ ...source, stale: "stopped" }], stopped: true });
    expect(await screen.findByText("Stopped")).toBeVisible();
    const retired = { ...source, state: "retired", stale: "stopped" };
    pollFinds(request, { ...empty, sources: [retired], stopped: true });
    await waitFor(() => expect(screen.queryByText("Billing")).not.toBeInTheDocument());
    expect(screen.getByText("Finance (retired)", { selector: "strong" })).toBeVisible();
  });

  it("translates states, errors and registrations into Chinese", async () => {
    i18n.addResourceBundle("zh-CN", "translation", zhCN);
    await i18n.changeLanguage("zh-CN");
    const request = vi.fn<typeof fetch>().mockResolvedValueOnce(
      Response.json({
        ...first,
        sources: [{ ...source, stale: "failed", error: "denied" }],
        rows: [{ ...agent, registration: registeredAs("Support", "3") }],
      }),
    );
    vi.stubGlobal("fetch", request);
    render(<DiscoveredAgents token="test-token" canWrite />);
    expect(await screen.findByText("上次扫描失败")).toBeVisible();
    expect(screen.getByText("云提供商拒绝访问")).toBeVisible();
    expect(screen.getByRole("cell", { name: "已注册为 Support（版本 3）" })).toBeVisible();
    request.mockResolvedValueOnce(failure("scanning_stopped", 409));
    fireEvent.click(screen.getByRole("button", { name: "同步 Finance" }));
    expect(await screen.findByText("扫描已停止。")).toBeVisible();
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

  it("keeps keyboard focus on Sync when discovery stops", async () => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    button.focus();
    pollFinds(request, { ...first, sources: [{ ...source, stale: "stopped" }], stopped: true });
    expect(await screen.findByText("Stopped")).toBeVisible();
    expect(button).toHaveFocus();
    expect(button).toHaveAttribute("aria-disabled", "true");
  });

  it.each([
    ["scanning_stopped", 409, "Scanning is stopped."],
    ["source_inactive", 409, "This source is not active."],
    ["unknown_source", 404, "Unknown source. Refresh to see all sources."],
    ["unavailable", 503, "Discovery unavailable. Refresh to retry."],
    ["a_code_from_a_newer_proxy", 409, "Discovery unavailable. Refresh to retry."],
  ])("explains a sync refused with %s and keeps the inventory", async (code, status, message) => {
    const request = openInventory(true);
    const button = await screen.findByRole("button", { name: "Sync Finance" });
    request.mockResolvedValueOnce(failure(code, status));
    fireEvent.click(button);
    expect(await screen.findByText(message)).toBeVisible();
    expect(screen.getByText("Billing")).toBeVisible();
    expect(screen.queryByText(/Server sentence/)).not.toBeInTheDocument();
    expect(button).not.toHaveAttribute("aria-disabled", "true");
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
    expect(screen.getByRole("button", { name: "Next" })).toHaveAttribute("aria-disabled", "true");
    request.mockResolvedValueOnce(Response.json(empty));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    expect(request.mock.calls.at(-1)?.[0]).toContain(`source_id=${eastId}`);
    expect(screen.queryByText(/Showing previous results/)).not.toBeInTheDocument();
  });

  it("does not describe the new filters with the empty results of a retired source", async () => {
    const request = openInventory(false, `?agentSource=${westId}`);
    await screen.findByText("Billing");
    const retired = { ...west, name: "Finance", state: "retired" };
    request.mockResolvedValueOnce(Response.json({ ...empty, sources: [source, retired] }));
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }));
    expect(await screen.findByText("No agents in this view")).toBeVisible();
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    fireEvent.change(screen.getByRole("combobox", { name: "Source" }), { target: { value: eastId } });
    expect(await screen.findByText("Showing previous results for Finance (retired) (Listed).")).toBeVisible();
    expect(screen.queryByText("No agents in this view")).not.toBeInTheDocument();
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
