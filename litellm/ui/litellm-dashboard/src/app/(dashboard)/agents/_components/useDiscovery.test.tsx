import { act, configure, fireEvent, renderHook, waitFor } from "@testing-library/react";
import { useQueryState } from "nuqs";
import { NuqsTestingAdapter, type OnUrlUpdateFunction } from "nuqs/adapters/testing";
import type { PropsWithChildren } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useDiscovery } from "./useDiscovery";

// These waits cross several requests, so they get the time the integration tests get.
configure({ asyncUtilTimeout: 5_000 });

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
const registeredAs = (name: string) => ({ status: "registered", agents: [{ name, version: null }], reason: null });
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
const both = { ...first, sources: [source, west] };

const failure = (code: string, status: number) =>
  Response.json({ detail: { code, message: `Server sentence for ${code}` } }, { status });
const conflict = () => failure("inventory_changed", 409);
const accessLoss = [
  ["401", () => Response.json({ error: { message: "Expired" } }, { status: 401 })],
  ["403", () => failure("forbidden", 403)],
  ["404 without a code", () => Response.json({ detail: "Not Found" }, { status: 404 })],
] as const;

function wrapper(searchParams: string, onUrlUpdate?: OnUrlUpdateFunction) {
  return function Wrapper({ children }: PropsWithChildren) {
    return (
      <NuqsTestingAdapter
        searchParams={searchParams}
        onUrlUpdate={onUrlUpdate}
        resetUrlUpdateQueueOnMount={false}
        hasMemory
      >
        {children}
      </NuqsTestingAdapter>
    );
  };
}

function fetchAnswers(...responses: Response[]) {
  const request = vi.fn<typeof fetch>();
  responses.forEach((response) => request.mockResolvedValueOnce(response));
  vi.stubGlobal("fetch", request);
  return request;
}

function openInventory(searchParams = "", onUrlUpdate?: OnUrlUpdateFunction) {
  const request = fetchAnswers(Response.json(first));
  const { result } = renderHook(() => useDiscovery("test-token"), { wrapper: wrapper(searchParams, onUrlUpdate) });
  return { request, result };
}

async function opened(searchParams = "", onUrlUpdate?: OnUrlUpdateFunction) {
  const inventory = openInventory(searchParams, onUrlUpdate);
  await waitFor(() => expect(inventory.result.current.page).toBeDefined());
  return inventory;
}

const poll = () => fireEvent(document, new Event("visibilitychange"));

/** A poll reads source health, then reads the inventory because that health changed. */
function pollFinds(request: ReturnType<typeof fetchAnswers>, changed: object) {
  request.mockResolvedValueOnce(Response.json(changed)).mockResolvedValueOnce(Response.json(changed));
  poll();
}

async function openChangedInventory() {
  const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
  const inventory = await opened("", onUrlUpdate);
  inventory.request
    .mockResolvedValueOnce(conflict())
    .mockResolvedValueOnce(Response.json({ sources: [source], stopped: false }));
  act(() => inventory.result.current.nextPage());
  await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.get("agentCursor")).toBe("cursor"));
  await waitFor(() => expect(inventory.result.current.notice).toBe("inventory_changed"));
  return { ...inventory, onUrlUpdate };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("useDiscovery", () => {
  it("polls source health and rereads the inventory only after a scan changes it", async () => {
    const { request, result } = await opened();
    request.mockResolvedValueOnce(Response.json({ sources: [{ ...source, scanning: true }], stopped: false }));
    poll();
    await waitFor(() => expect(result.current.page?.sources[0].scanning).toBe(true));
    expect(result.current.page?.rows[0].name).toBe("Billing");
    expect(request).toHaveBeenCalledTimes(2);
    expect(request.mock.calls[1][0]).toMatch(/\/sources$/);
    const scanned = { ...source, inventory_revision: 2 };
    pollFinds(request, { ...first, sources: [scanned], rows: [{ ...agent, name: "Refunds" }] });
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Refunds"));
    expect(request.mock.calls[3][0]).toContain("/inventory");
  });

  it("rereads registrations after a minute even when no scan changed the inventory", async () => {
    const { request, result } = await opened();
    vi.spyOn(Date, "now").mockReturnValue(Date.now() + 60_000);
    request.mockResolvedValueOnce(
      Response.json({ ...first, rows: [{ ...agent, registration: registeredAs("Sales") }] }),
    );
    poll();
    await waitFor(() => expect(result.current.page?.rows[0].registration).toEqual(registeredAs("Sales")));
    expect(request.mock.calls[1][0]).toContain("/inventory");
  });

  it("restores the selected source, membership and cursor from the URL", async () => {
    const { request, result } = await opened(`?agentSource=${eastId}&agentState=missing&agentCursor=page2`);
    expect(result.current).toMatchObject({ source: eastId, state: "missing", cursor: "page2" });
    expect(request.mock.calls[0][0]).toContain(`source_id=${eastId}`);
    expect(request.mock.calls[0][0]).toContain("state=missing");
    expect(request.mock.calls[0][0]).toContain("cursor=page2");
  });

  it("ignores a malformed source without losing the membership filter", async () => {
    const { request } = await opened("?agentSource=invalid&agentState=missing");
    expect(request.mock.calls[0][0]).not.toContain("source_id=");
    expect(request.mock.calls[0][0]).toContain("state=missing");
  });

  it("recovers from an unknown source without treating discovery as disabled", async () => {
    const request = fetchAnswers(failure("unknown_source", 404));
    const { result } = renderHook(() => useDiscovery("test-token"), {
      wrapper: wrapper(`?agentSource=${eastId}&agentCursor=old&agentState=missing`),
    });
    await waitFor(() => expect(result.current.notice).toBe("unknown_source"));
    expect(result.current.revoked).toBe(false);
    request.mockResolvedValueOnce(Response.json(first));
    act(() => result.current.startOver());
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Billing"));
    expect(request.mock.calls[1][0]).not.toMatch(/source_id=|cursor=/);
    expect(request.mock.calls[1][0]).toContain("state=missing");
  });

  it("retries the same cursor immediately after a temporary page failure", async () => {
    const { request, result } = await opened();
    request.mockResolvedValueOnce(Response.json({}, { status: 503 }));
    act(() => result.current.nextPage());
    await waitFor(() => expect(result.current.notice).toBe("unavailable"));
    expect(result.current.page?.rows[0].name).toBe("Billing");
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Last" }], next: null }));
    act(() => result.current.nextPage());
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Last"));
    expect(request.mock.calls[2][0]).toContain("cursor=cursor");
  });

  it("restores the snapshot warning when source health recovers", async () => {
    const { request, result } = await opened();
    request.mockResolvedValueOnce(conflict()).mockResolvedValueOnce(failure("unavailable", 503));
    act(() => result.current.nextPage());
    await waitFor(() => expect(result.current.notice).toBe("unavailable"));
    request.mockResolvedValueOnce(Response.json({ sources: [{ ...source, name: "Accounts" }], stopped: false }));
    poll();
    await waitFor(() => expect(result.current.notice).toBe("inventory_changed"));
    expect(result.current.restartRequired).toBe(true);
  });

  it("refreshes from the first page after a snapshot conflict", async () => {
    const { request, result, onUrlUpdate } = await openChangedInventory();
    expect(result.current.restartRequired).toBe(true);
    expect(request.mock.calls[1][0]).toContain("cursor=cursor");
    request.mockResolvedValueOnce(Response.json(empty));
    act(() => result.current.startOver());
    await waitFor(() => expect(result.current.page?.rows).toEqual([]));
    expect(request.mock.calls.at(-1)?.[0]).not.toContain("cursor=");
    await waitFor(() => expect(onUrlUpdate.mock.lastCall?.[0].searchParams.has("agentCursor")).toBe(false));
  });

  it("keeps an invalid cursor blocked until a replacement page succeeds", async () => {
    const { request, result } = await openChangedInventory();
    let finish!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    act(() => result.current.startOver());
    expect(result.current.restartRequired).toBe(true);
    await act(async () => finish(Response.json({}, { status: 503 })));
    await waitFor(() => expect(result.current.notice).toBe("unavailable"));
    expect(result.current.restartRequired).toBe(true);
    request.mockResolvedValueOnce(Response.json({ ...first, next: "new", count: 27 }));
    poll();
    await waitFor(() => expect(result.current.restartRequired).toBe(false));
    request.mockResolvedValueOnce(Response.json(empty));
    act(() => result.current.nextPage());
    await waitFor(() => expect(result.current.page?.rows).toEqual([]));
    expect(request.mock.calls.at(-1)?.[0]).toContain("cursor=new");
  });

  it.each([
    ["agentState", "missing", "state=missing"],
    ["agentSource", westId, `source_id=${westId}`],
    ["agentCursor", "restored", "cursor=restored"],
  ])("reloads inventory when navigation restores %s after a conflict", async (key, value, expected) => {
    const request = fetchAnswers(
      Response.json(first),
      conflict(),
      Response.json({ sources: [source], stopped: false }),
    );
    const { result } = renderHook(
      () => {
        const [, navigate] = useQueryState(key);
        return { discovery: useDiscovery("test-token"), navigate };
      },
      { wrapper: wrapper("") },
    );
    await waitFor(() => expect(result.current.discovery.page).toBeDefined());
    act(() => result.current.discovery.nextPage());
    await waitFor(() => expect(result.current.discovery.notice).toBe("inventory_changed"));
    request.mockResolvedValueOnce(Response.json({ ...first, rows: [{ ...agent, name: "Restored" }] }));
    act(() => void result.current.navigate(value));
    await waitFor(() => expect(result.current.discovery.page?.rows[0].name).toBe("Restored"));
    expect(request.mock.calls.at(-1)?.[0]).toContain(expected);
  });

  it("retains a queued sync across an older response and active polls until claimed", async () => {
    const { request, result } = await opened();
    const queued = () => result.current.syncResult(eastId);
    const answered = expect.objectContaining({ eligible: "2026-12-18T12:10:00Z" });
    let finish!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    poll();
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 }));
    await act(() => result.current.sync(eastId));
    expect(queued()).toEqual(answered);
    await act(async () => finish(Response.json(first)));
    expect(queued()).toEqual(answered);
    pollFinds(request, {
      ...first,
      sources: [{ ...source, sync_requested: "2026-12-18T12:00:00Z", stale: "overdue" }],
    });
    await waitFor(() => expect(result.current.page?.sources[0].stale).toBe("overdue"));
    expect(queued()).toEqual(answered);
    pollFinds(request, { ...first, sources: [{ ...source, scanning: true }] });
    await waitFor(() => expect(result.current.page?.sources[0].scanning).toBe(true));
    expect(queued()).toBeUndefined();
  });

  it("keeps confirmations for each waiting source until its request leaves the queue", async () => {
    const { request, result } = await opened();
    const eligible = (id: string) => {
      const queued = result.current.syncResult(id);
      return queued && "eligible" in queued ? queued.eligible : undefined;
    };
    pollFinds(request, both);
    await waitFor(() => expect(result.current.page?.sources).toHaveLength(2));
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:10:00Z" }, { status: 202 }));
    await act(() => result.current.sync(eastId));
    expect(eligible(eastId)).toBe("2026-12-18T12:10:00Z");
    request.mockResolvedValueOnce(Response.json({ eligible: "2026-12-18T12:20:00Z" }, { status: 202 }));
    await act(() => result.current.sync(westId));
    expect(eligible(westId)).toBe("2026-12-18T12:20:00Z");
    expect(eligible(eastId)).toBe("2026-12-18T12:10:00Z");
    request.mockResolvedValueOnce(
      Response.json({ ...both, sources: [source, { ...west, sync_requested: "2026-12-18T12:00:00Z" }] }),
    );
    poll();
    await waitFor(() => expect(eligible(eastId)).toBeUndefined());
    expect(eligible(westId)).toBe("2026-12-18T12:20:00Z");
    pollFinds(request, { ...both, stopped: true });
    await waitFor(() => expect(eligible(westId)).toBeUndefined());
  });

  it.each(accessLoss)("removes the inventory when sync returns %s", async (_, response) => {
    const { request, result } = await opened();
    request.mockResolvedValueOnce(response());
    await act(() => result.current.sync(eastId));
    expect(result.current.revoked).toBe(true);
    expect(result.current.page).toBeUndefined();
  });

  it.each(accessLoss)("stays refused when an earlier read answers after sync returns %s", async (_, response) => {
    const { request, result } = await opened();
    let answer: (read: Response) => void = () => {};
    request.mockReturnValueOnce(new Promise<Response>((resolve) => (answer = resolve)));
    vi.spyOn(Date, "now").mockReturnValue(Date.now() + 60_000);
    poll();
    request.mockResolvedValueOnce(response());
    await act(async () => {
      await result.current.sync(eastId);
      // The read finishes before React has rerendered for the refusal.
      answer(Response.json(first));
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(result.current.revoked).toBe(true);
    expect(result.current.page).toBeUndefined();
  });

  it.each(accessLoss)("shows the inventory again once a later read succeeds after %s", async (_, response) => {
    const { request, result } = await opened();
    request.mockImplementation(async () => response());
    poll();
    await waitFor(() => expect(result.current.revoked).toBe(true));
    expect(result.current.page).toBeUndefined();
    request.mockImplementation(async () => Response.json(first));
    poll();
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Billing"));
    expect(result.current.revoked).toBe(false);
  });

  it.each([
    ["inventory_changed", 409],
    ["invalid_input", 422],
    ["unknown_source", 404],
  ] as const)("lets the user start over when the read after access returns is refused as %s", async (code, status) => {
    const { request, result } = await opened();
    request.mockImplementation(async () => failure("forbidden", 403));
    poll();
    await waitFor(() => expect(result.current.revoked).toBe(true));
    request.mockImplementation(async (url) =>
      String(url).endsWith("/sources") ? Response.json({ sources: [source], stopped: false }) : failure(code, status),
    );
    poll();
    await waitFor(() => expect(result.current.revoked).toBe(false));
    await waitFor(() => expect(result.current.notice).toBe(code));
    request.mockImplementation(async () => Response.json(first));
    act(() => result.current.startOver());
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Billing"));
  });

  it("stays refused while the proxy cannot answer", async () => {
    const { request, result } = await opened();
    request.mockImplementation(async () => failure("forbidden", 403));
    poll();
    await waitFor(() => expect(result.current.revoked).toBe(true));
    const reads = request.mock.calls.length;
    request.mockImplementation(async () => failure("unavailable", 503));
    poll();
    await waitFor(() => expect(request.mock.calls.length).toBeGreaterThan(reads));
    await waitFor(() => expect(result.current.notice).toBe("unavailable"));
    expect(result.current.revoked).toBe(true);
  });

  it("reads the inventory again after access is lost behind a changed page", async () => {
    const { request, result } = await openChangedInventory();
    request.mockImplementation(async () => Response.json({ error: { message: "Expired" } }, { status: 401 }));
    await act(() => result.current.sync(eastId));
    await waitFor(() => expect(result.current.revoked).toBe(true));
    request.mockImplementation(async () => Response.json(first));
    poll();
    await waitFor(() => expect(result.current.page?.rows[0].name).toBe("Billing"));
    expect(result.current.revoked).toBe(false);
  });

  it("ignores a read sent before the change that answers after it", async () => {
    const { request, result } = await opened();
    let late!: (response: Response) => void;
    request
      .mockImplementationOnce(() => new Promise((resolve) => (late = resolve)))
      .mockImplementation(() => new Promise<Response>(() => undefined));
    poll();
    // Inside act the old read is not yet cleaned up, as between React's render and its effects.
    await act(async () => {
      result.current.changed(() => ({ stopped: true }));
      late(Response.json(first));
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(result.current.page?.stopped).toBe(true);
  });
});
