import { act, configure, fireEvent, renderHook, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useDiscovery } from "./useDiscovery";

// These waits cross several requests, so they get the time the integration tests get.
configure({ asyncUtilTimeout: 5_000 });

const source = {
  source_id: "east",
  state: "active",
  inventory_revision: 1,
  stale: null,
  successful_finish: "2026-01-01T00:00:00Z",
  attempted: "2026-01-01T00:00:00Z",
  eligible: "2026-01-01T00:00:00Z",
  scanning: false,
};
const failure = (code: string, status: number) => Response.json({ detail: { code } }, { status });
const later = () => new Date(Date.now() + 600_000).toISOString();

/** A discovery API that pages `rows` and takes queued overrides. */
function serve(rows = ["a", "b", "c"], pageSize = 2) {
  const server = {
    sources: [source] as object[],
    rows,
    missing: ["gone"],
    requests: [] as string[],
    answer: undefined as ((method: string, url: URL) => Response | Promise<Response> | undefined) | undefined,
  };
  vi.stubGlobal("fetch", (async (input, init) => {
    const url = new URL(String(input), "http://proxy.test");
    const method = init?.method ?? "GET";
    const path = url.pathname.split("/discovery")[1];
    server.requests.push(`${method} ${path} ${url.searchParams.get("state") ?? ""}`.trim());
    const own = await server.answer?.(method, url);
    if (own) return own;
    const health = { sources: server.sources, stopped: false };
    if (path === "/sources") return Response.json(health);
    if (path === "/inventory") {
      const all = url.searchParams.get("state") === "missing" ? server.missing : server.rows;
      const start = Number(url.searchParams.get("cursor") ?? 0);
      const next = start + pageSize < all.length ? String(start + pageSize) : null;
      const page = all.slice(start, start + pageSize).map((name) => ({ external_id: name }));
      return Response.json({ ...health, rows: page, next });
    }
    return Response.json({ eligible: later() }, { status: 202 });
  }) satisfies typeof fetch);
  return server;
}

const open = (removed = false) =>
  renderHook(({ wanted }) => useDiscovery("test-token", wanted), { initialProps: { wanted: removed } });
const ids = (list?: readonly { external_id: string }[]) => list?.map((row) => row.external_id);
const poll = () => fireEvent(document, new Event("visibilitychange"));
const afterSeconds = (seconds: number) => vi.spyOn(Date, "now").mockReturnValue(Date.now() + seconds * 1000);

async function opened(server = serve()) {
  const hook = open();
  await waitFor(() => expect(hook.result.current.listed).toBeDefined());
  return { server, ...hook };
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("useDiscovery", () => {
  it("reads every page, and the removed agents only when asked", async () => {
    const { server, result, rerender } = await opened();
    expect(ids(result.current.listed)).toEqual(["a", "b", "c"]);
    expect(server.requests).toEqual(["GET /inventory listed", "GET /inventory listed"]);
    rerender({ wanted: true });
    await waitFor(() => expect(ids(result.current.missing)).toEqual(["gone"]));
  });

  it("polls source health and reads the inventory again only when it could have changed", async () => {
    const { server, result } = await opened();
    server.requests.length = 0;
    afterSeconds(11);
    poll();
    await waitFor(() => expect(server.requests).toEqual(["GET /sources"]));
    server.sources = [{ ...source, inventory_revision: 2 }];
    server.rows = ["z"];
    afterSeconds(22);
    poll();
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["z"]));
  });

  it("reads the inventory again after a minute, since registrations can change alone", async () => {
    const { server, result } = await opened();
    server.rows = ["registered-since"];
    afterSeconds(61);
    poll();
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["registered-since"]));
  });

  const onLaterPages = (response: () => Response) => (_: string, url: URL) =>
    url.searchParams.get("cursor") ? response() : undefined;
  const changing = () => failure("inventory_changed", 409);
  const unavailable = () => failure("unavailable", 503);

  it.each([
    ["the inventory keeps changing", changing, 10],
    ["a later page fails", unavailable, 2],
  ])("keeps the old list when %s under a reread", async (_, response, requests) => {
    const { server, result } = await opened();
    server.answer = onLaterPages(response);
    server.rows = ["x", "y", "z"];
    server.requests.length = 0;
    act(() => result.current.changed());
    await waitFor(() => expect(result.current.failed).toBe(true));
    expect(server.requests).toHaveLength(requests);
    expect(ids(result.current.listed)).toEqual(["a", "b", "c"]);
  });

  it.each([
    ["a later page fails", unavailable],
    ["the inventory keeps changing", changing],
  ])("publishes nothing when %s on a first read, and reads again on the next poll", async (_, response) => {
    const server = serve();
    server.answer = onLaterPages(response);
    const { result } = open();
    await waitFor(() => expect(result.current.failed).toBe(true));
    expect(result.current.listed).toBeUndefined();
    server.answer = undefined;
    afterSeconds(11);
    poll();
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["a", "b", "c"]));
    expect(result.current.failed).toBe(false);
  });

  it("publishes a list only when its last page has arrived", async () => {
    let release!: () => void;
    const held = new Promise<void>((resolve) => (release = resolve));
    const server = serve();
    server.answer = (_, url) => (url.searchParams.get("cursor") ? held.then(() => undefined as never) : undefined);
    const { result } = open();
    await waitFor(() => expect(server.requests).toHaveLength(2));
    expect(result.current.listed).toBeUndefined();
    await act(async () => release());
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["a", "b", "c"]));
  });

  it("does not let a read sent before a change undo it", async () => {
    const { server, result } = await opened();
    let finish!: (response: Response) => void;
    server.answer = () => new Promise<Response>((resolve) => (finish = resolve));
    afterSeconds(61);
    poll();
    const stale = finish;
    server.answer = undefined;
    server.rows = ["new"];
    act(() => result.current.changed());
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["new"]));
    await act(async () => stale(Response.json({ sources: [], stopped: true })));
    expect(result.current.health?.stopped).toBe(false);
  });

  it.each([
    ["401", 401],
    ["403", 403],
    ["404 without a code", 404],
  ])("forgets everything on %s and reads it again once access is back", async (_, status) => {
    const { server, result } = await opened();
    server.answer = () => Response.json({ detail: "no" }, { status });
    afterSeconds(11);
    poll();
    await waitFor(() => expect(result.current.revoked).toBe(true));
    expect([result.current.health, result.current.listed]).toEqual([undefined, undefined]);
    server.answer = undefined;
    afterSeconds(22);
    poll();
    await waitFor(() => expect(ids(result.current.listed)).toEqual(["a", "b", "c"]));
    expect(result.current.revoked).toBe(false);
  });

  it("treats an unknown source as a failure, not as lost access", async () => {
    const server = serve();
    server.answer = () => failure("unknown_source", 404);
    const { result } = open();
    await waitFor(() => expect(result.current.failed).toBe(true));
    expect(result.current.revoked).toBe(false);
  });

  it("keeps a sync asked for until a check has started since the click", async () => {
    const eligible = later();
    const server = serve();
    server.sources = [{ ...source, eligible }];
    server.answer = (method) => (method === "POST" ? Response.json({ eligible }, { status: 202 }) : undefined);
    const { result } = await opened(server);
    await act(async () => void (await result.current.sync("east")));
    expect(result.current.syncResult("east")).toMatchObject({ eligible });
    afterSeconds(11);
    poll();
    await waitFor(() => expect(server.requests).toContain("GET /sources"));
    expect(result.current.syncResult("east")).toMatchObject({ eligible });
    server.sources = [{ ...source, eligible, attempted: eligible }];
    afterSeconds(22);
    poll();
    await waitFor(() => expect(result.current.syncResult("east")).toBeUndefined());
  });

  it("reports a refused sync until a later read", async () => {
    const { server, result } = await opened();
    server.answer = (method) => (method === "POST" ? failure("scanning_stopped", 409) : undefined);
    await act(async () => void (await result.current.sync("east")));
    expect(result.current.syncResult("east")).toMatchObject({ refused: "scanning_stopped" });
    server.answer = undefined;
    afterSeconds(11);
    poll();
    await waitFor(() => expect(result.current.syncResult("east")).toBeUndefined());
  });

  it("clears the list when a sync is refused for lack of access", async () => {
    const { server, result } = await opened();
    server.answer = (method) => (method === "POST" ? failure("forbidden", 403) : undefined);
    await act(async () => void (await result.current.sync("east")));
    expect(result.current.revoked).toBe(true);
  });

  it("ignores a read sent before the change that answers after it", async () => {
    const { server, result } = await opened();
    let late!: (response: Response) => void;
    server.answer = () => new Promise<Response>((resolve) => (late = resolve));
    afterSeconds(11);
    poll();
    const answer = late;
    server.answer = () => new Promise<Response>(() => undefined);
    // Inside act the old read is not yet cleaned up, as between React's render and its effects.
    await act(async () => {
      result.current.changed(() => ({ stopped: true }));
      answer(Response.json({ sources: server.sources, stopped: false }));
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(result.current.health?.stopped).toBe(true);
  });
});
