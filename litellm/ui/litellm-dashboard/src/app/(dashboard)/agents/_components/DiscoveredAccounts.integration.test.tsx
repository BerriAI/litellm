import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n/i18n";
import zhCN from "@/i18n/locales/zh-CN.json";
import { DiscoveredAccounts } from "./DiscoveredAccounts";
import { useDiscovery } from "./useDiscovery";

const ago = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString();
const finance = {
  source_id: "finance",
  provider: "azure_foundry",
  account: "contoso",
  region: null,
  project: "finance",
  name: "Finance",
  scope: "contoso/finance",
  state: "active",
  revision: 4,
  inventory_revision: 1,
  due: "2026-01-01T00:00:00Z",
  attempted: "2026-01-01T00:00:00Z",
  successful_finish: ago(5),
  result: "succeeded",
  error: null,
  eligible: null,
  retry_after: null,
  scanning: false,
  stale: null,
};

const failure = (code: string, status: number) => Response.json({ detail: { code } }, { status });

function Accounts({ canWrite }: { canWrite: boolean }) {
  const discovery = useDiscovery("test-token", false);
  const controls = { token: "test-token", onChanged: discovery.changed, onAccessLost: discovery.accessLost };
  if (!discovery.health) return null;
  return (
    <DiscoveredAccounts
      open
      onOpenChange={vi.fn()}
      sources={discovery.health.sources}
      discovery={discovery}
      controls={canWrite ? controls : undefined}
    />
  );
}

/** Reads are answered from `server`; each write takes the next queued answer. */
async function open(sources: object[] = [finance], { canWrite = true, stopped = false } = {}) {
  const write = vi.fn<typeof fetch>();
  const server = { sources, stopped, write };
  vi.stubGlobal("fetch", (async (input, init) => {
    if (init?.method !== "GET") return write(input, init);
    const health = { sources: server.sources, stopped: server.stopped };
    const listing = String(input).includes("/inventory");
    return Response.json(listing ? { ...health, rows: [], next: null } : health);
  }) satisfies typeof fetch);
  renderWithProviders(<Accounts canWrite={canWrite} />);
  await screen.findByRole("dialog");
  return server;
}

const panel = () => screen.getByRole("dialog");
const menu = async () => userEvent.setup().click(await screen.findByRole("button", { name: "Actions for Finance" }));
const item = (name: string) => screen.findByRole("menuitem", { name });
const pick = async (name: string) => {
  await menu();
  await userEvent.setup().click(await item(name));
};
const sent = ({ write }: Awaited<ReturnType<typeof open>>) => {
  const [url, init] = write.mock.calls[0];
  return { url: String(url), method: init?.method, body: init?.body ? JSON.parse(String(init.body)) : undefined };
};

afterEach(async () => {
  await i18n.changeLanguage("en");
  vi.unstubAllGlobals();
});

describe("Cloud accounts", () => {
  const failed = (error: string) => ({ result: "failed", error, stale: "failed" });

  it("names each account with its cloud and scope, and leaves retired ones to the caller", async () => {
    await open([finance]);
    expect(within(panel()).getByText("Finance")).toBeVisible();
    expect(within(panel()).getByText("contoso / finance")).toBeVisible();
    expect(within(panel()).getByRole("img", { name: /Azure/ })).toBeVisible();
  });

  it.each([
    ["Pause", {}, { state: "paused" }, "Resume"],
    ["Resume", { state: "paused" }, { state: "active" }, "Pause"],
  ])("sends %s at the current revision and shows the result", async (name, before, saved, after) => {
    const server = await open([{ ...finance, ...before }]);
    const answer = { ...finance, ...before, ...saved, revision: 5 };
    server.write.mockImplementation(async () => {
      server.sources = [answer];
      return Response.json(answer);
    });
    await pick(name);
    await menu();
    expect(await item(after)).toBeVisible();
    expect(sent(server)).toMatchObject({ method: "PATCH", body: { revision: 4, ...saved } });
    expect(sent(server).url).toMatch(/\/v1\/agents\/discovery\/sources\/finance$/);
  });

  it("sends only one change for a double click", async () => {
    const server = await open();
    server.write.mockImplementation(async () => Response.json({ ...finance, state: "paused", revision: 5 }));
    await menu();
    await userEvent.setup().dblClick(await item("Pause"));
    expect(server.write).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["Pause", "invalid_input", "The gateway rejected the request"],
    ["Pause", "unknown_source", "This account no longer exists"],
    ["Pause", "unavailable", "Can't reach the gateway"],
    ["Pause", "source_changed", "The account changed. Try again."],
    ["Resume", "invalid_input", "The saved credential can't be used"],
    ["Scan now", "scanning_stopped", "Scanning is off"],
    ["Scan now", "source_inactive", "This account is paused"],
  ])("says under the row why %s was refused with %s", async (action, code, words) => {
    const server = await open([{ ...finance, state: action === "Resume" ? "paused" : "active" }]);
    server.write.mockImplementation(async () => failure(code, 409));
    await pick(action);
    expect(await within(panel()).findByText(words)).toBeVisible();
  });

  it("reads an account that someone else changed, so that the next click works", async () => {
    const server = await open();
    server.write.mockImplementationOnce(async () => {
      server.sources = [{ ...finance, revision: 9 }];
      return failure("source_changed", 409);
    });
    await pick("Pause");
    await within(panel()).findByText("The account changed. Try again.");
    server.write.mockImplementationOnce(async () => Response.json({ ...finance, state: "paused", revision: 10 }));
    await pick("Pause");
    await waitFor(() => expect(server.write).toHaveBeenCalledTimes(2));
    expect(JSON.parse(String(server.write.mock.calls[1][1]?.body))).toEqual({ revision: 9, state: "paused" });
  });

  it("scans one account and says when a delayed scan will happen", async () => {
    const later = new Date(Date.now() + 600_000).toISOString();
    const server = await open([{ ...finance, eligible: later }]);
    server.write.mockImplementation(async () => Response.json({ eligible: later }, { status: 202 }));
    await pick("Scan now");
    expect(await within(panel()).findByText(`Will scan at ${new Date(later).toLocaleTimeString()}`)).toBeVisible();
    expect(sent(server).url).toMatch(/\/sources\/finance\/sync$/);
  });

  it.each([
    ["a paused account", { state: "paused" }, {}],
    ["a running one", { scanning: true }, {}],
    ["any account while scanning is off", {}, { stopped: true }],
  ])("does not offer to scan %s", async (_, over, options) => {
    await open([{ ...finance, ...over }], options);
    await menu();
    expect(await item("Scan now")).toHaveAttribute("aria-disabled", "true");
  });

  it("opens with focus on the panel, so that a second Enter does not stop scanning", async () => {
    await open();
    await waitFor(() => expect(panel()).toHaveFocus());
  });

  it("replaces a refused pause with the answer to a later scan", async () => {
    const later = new Date(Date.now() + 600_000).toISOString();
    const server = await open([{ ...finance, eligible: later }]);
    const notes = within(panel()).getAllByRole("status");
    server.write.mockImplementationOnce(async () => failure("unavailable", 503));
    await pick("Pause");
    expect(await within(panel()).findByText("Can't reach the gateway")).toBeVisible();
    server.write.mockImplementationOnce(async () => Response.json({ eligible: later }, { status: 202 }));
    await pick("Scan now");
    expect(await within(panel()).findByText(`Will scan at ${new Date(later).toLocaleTimeString()}`)).toBeVisible();
    expect(within(panel()).queryByText("Can't reach the gateway")).not.toBeInTheDocument();
    // A screen reader announces a change inside a region only if the region was there before it.
    expect(within(panel()).getAllByRole("status")).toEqual(notes);
  });

  it.each(["Enter", " "])("ignores a held %j key, so that it cannot undo the change it made", async (key) => {
    await open();
    await menu();
    const pause = await item("Pause");
    expect(fireEvent.keyDown(panel(), { key })).toBe(true);
    expect(fireEvent.keyDown(pause, { key, repeat: true })).toBe(false);
    expect(fireEvent.keyDown(within(panel()).getByRole("switch"), { key, repeat: true })).toBe(false);
  });

  it("holds Scan now while a pause is being saved", async () => {
    const server = await open();
    server.write.mockImplementation(() => new Promise<Response>(() => undefined));
    await pick("Pause");
    await menu();
    expect(await item("Scan now")).toHaveAttribute("aria-disabled", "true");
  });

  it("turns scanning off and on", async () => {
    const server = await open();
    server.write.mockImplementation(async (url) => {
      server.stopped = String(url).endsWith("/stop");
      return Response.json({ stopped: server.stopped });
    });
    const scanning = () => within(panel()).getByRole("switch", { name: "Scanning" });
    expect(scanning()).toBeChecked();
    await act(async () => fireEvent.click(scanning()));
    await waitFor(() => expect(scanning()).not.toBeChecked());
    await act(async () => fireEvent.click(scanning()));
    await waitFor(() => expect(scanning()).toBeChecked());
    expect(server.write.mock.calls.map(([url]) => String(url).split("/discovery")[1])).toEqual(["/stop", "/resume"]);
  });

  it("says why scanning could not be turned off", async () => {
    const server = await open();
    server.write.mockImplementation(async () => failure("unavailable", 503));
    fireEvent.click(within(panel()).getByRole("switch", { name: "Scanning" }));
    expect(await within(panel()).findByText("Can't reach the gateway")).toBeVisible();
  });

  it("shows a read-only administrator the accounts without controls", async () => {
    await open([finance], { canWrite: false });
    expect(within(panel()).getByText("Scanned 5 min ago")).toBeVisible();
    expect(within(panel()).queryByRole("switch")).not.toBeInTheDocument();
    expect(within(panel()).queryByRole("button", { name: /Actions for/ })).not.toBeInTheDocument();
  });

  it("is worded in Chinese", async () => {
    i18n.addResourceBundle("zh-CN", "translation", zhCN);
    await i18n.changeLanguage("zh-CN");
    await open([{ ...finance, ...failed("denied") }]);
    expect(within(panel()).getByText("访问被拒绝")).toBeVisible();
    await userEvent.setup().click(screen.getByRole("button", { name: "Finance 的操作" }));
    expect(await item("暂停")).toBeVisible();
  });
});
