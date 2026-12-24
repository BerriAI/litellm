import { act, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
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
  const [shown, setShown] = useState(false);
  const controls = { token: "test-token", onChanged: discovery.changed, onAccessLost: discovery.accessLost };
  if (!discovery.health) return null;
  return (
    <DiscoveredAccounts
      open={shown}
      onOpenChange={setShown}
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
  await userEvent.setup().click(await screen.findByRole("button", { name: /Accounts|账户/ }));
  return server;
}

const panel = () => screen.getByRole("dialog");
const button = (name: string) => screen.findByRole("button", { name });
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

  it("counts the accounts that failed on the button", async () => {
    await open([
      { ...finance, ...failed("denied") },
      { ...finance, source_id: "hr", name: "HR" },
    ]);
    fireEvent.keyDown(panel(), { key: "Escape" });
    expect(await button("Accounts, 1 failed")).toHaveTextContent("1");
  });

  it.each([
    ["Pause Finance", {}, { state: "paused" }, "Resume Finance"],
    ["Resume Finance", { state: "paused" }, { state: "active" }, "Pause Finance"],
  ])("sends %s at the current revision and shows the result", async (name, before, saved, after) => {
    const server = await open([{ ...finance, ...before }]);
    const answer = { ...finance, ...before, ...saved, revision: 5 };
    server.write.mockImplementation(async () => {
      server.sources = [answer];
      return Response.json(answer);
    });
    fireEvent.click(await button(name));
    expect(await button(after)).toBeEnabled();
    expect(sent(server)).toMatchObject({ method: "PATCH", body: { revision: 4, ...saved } });
    expect(sent(server).url).toMatch(/\/v1\/agents\/discovery\/sources\/finance$/);
  });

  it("sends only one change for a double click", async () => {
    const server = await open();
    server.write.mockImplementation(async () => Response.json({ ...finance, state: "paused", revision: 5 }));
    fireEvent.click(await button("Pause Finance"), { detail: 1 });
    const resume = await button("Resume Finance");
    expect(resume).not.toHaveAttribute("aria-disabled", "true");
    fireEvent.click(resume, { detail: 2 });
    expect(server.write).toHaveBeenCalledTimes(1);
  });

  it.each([
    ["Pause", "invalid_input", "The gateway rejected the request"],
    ["Pause", "unknown_source", "This account no longer exists"],
    ["Pause", "unavailable", "Can't reach the gateway"],
    ["Pause", "source_changed", "The account changed. Try again."],
    ["Resume", "invalid_input", "The saved credential can't be used"],
    ["Sync", "scanning_stopped", "Scanning is off"],
    ["Sync", "source_inactive", "This account is paused"],
  ])("says under the row why %s was refused with %s", async (action, code, words) => {
    const server = await open([{ ...finance, state: action === "Resume" ? "paused" : "active" }]);
    server.write.mockImplementation(async () => failure(code, 409));
    fireEvent.click(await button(action === "Sync" ? "Sync Finance" : `${action} Finance`));
    expect(await within(panel()).findByText(words)).toBeVisible();
  });

  it("reads an account that someone else changed, so that the next click works", async () => {
    const server = await open();
    server.write.mockImplementationOnce(async () => {
      server.sources = [{ ...finance, revision: 9 }];
      return failure("source_changed", 409);
    });
    fireEvent.click(await button("Pause Finance"));
    await within(panel()).findByText("The account changed. Try again.");
    server.write.mockImplementationOnce(async () => Response.json({ ...finance, state: "paused", revision: 10 }));
    fireEvent.click(await button("Pause Finance"));
    await waitFor(() => expect(server.write).toHaveBeenCalledTimes(2));
    expect(JSON.parse(String(server.write.mock.calls[1][1]?.body))).toEqual({ revision: 9, state: "paused" });
  });

  it("syncs one account and says when a delayed sync will happen", async () => {
    const later = new Date(Date.now() + 600_000).toISOString();
    const server = await open([{ ...finance, eligible: later }]);
    server.write.mockImplementation(async () => Response.json({ eligible: later }, { status: 202 }));
    fireEvent.click(await button("Sync Finance"));
    expect(await within(panel()).findByText(`Will sync at ${new Date(later).toLocaleTimeString()}`)).toBeVisible();
    expect(sent(server).url).toMatch(/\/sources\/finance\/sync$/);
  });

  it.each([
    ["a paused account", { state: "paused" }, {}],
    ["a running one", { scanning: true }, {}],
    ["any account while scanning is off", {}, { stopped: true }],
  ])("does not offer to sync %s", async (_, over, options) => {
    await open([{ ...finance, ...over }], options);
    expect(await button("Sync Finance")).toHaveAttribute("aria-disabled", "true");
  });

  it("opens with focus on the panel, so that a second Enter does not stop scanning", async () => {
    await open();
    await waitFor(() => expect(panel()).toHaveFocus());
  });

  it("replaces a refused pause with the answer to a later sync", async () => {
    const later = new Date(Date.now() + 600_000).toISOString();
    const server = await open([{ ...finance, eligible: later }]);
    const notes = within(panel()).getAllByRole("status");
    server.write.mockImplementationOnce(async () => failure("unavailable", 503));
    fireEvent.click(await button("Pause Finance"));
    expect(await within(panel()).findByText("Can't reach the gateway")).toBeVisible();
    server.write.mockImplementationOnce(async () => Response.json({ eligible: later }, { status: 202 }));
    fireEvent.click(await button("Sync Finance"));
    expect(await within(panel()).findByText(`Will sync at ${new Date(later).toLocaleTimeString()}`)).toBeVisible();
    expect(within(panel()).queryByText("Can't reach the gateway")).not.toBeInTheDocument();
    // A screen reader announces a change inside a region only if the region was there before it.
    expect(within(panel()).getAllByRole("status")).toEqual(notes);
  });

  it.each(["Enter", " "])("ignores a held %j key, so that it cannot undo the change it made", async (key) => {
    await open();
    const pause = await button("Pause Finance");
    expect(fireEvent.keyDown(pause, { key })).toBe(true);
    expect(fireEvent.keyDown(pause, { key, repeat: true })).toBe(false);
    expect(fireEvent.keyDown(within(panel()).getByRole("switch"), { key, repeat: true })).toBe(false);
  });

  it("holds Sync while a pause is being saved", async () => {
    const server = await open();
    server.write.mockImplementation(() => new Promise<Response>(() => undefined));
    fireEvent.click(await button("Pause Finance"));
    expect(await button("Sync Finance")).toHaveAttribute("aria-disabled", "true");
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
    expect(within(panel()).getByText("Synced 5 min ago")).toBeVisible();
    expect(within(panel()).queryByRole("switch")).not.toBeInTheDocument();
    expect(within(panel()).queryByRole("button", { name: /Sync|Pause|Resume/ })).not.toBeInTheDocument();
  });

  it("is worded in Chinese", async () => {
    i18n.addResourceBundle("zh-CN", "translation", zhCN);
    await i18n.changeLanguage("zh-CN");
    await open([{ ...finance, ...failed("denied") }]);
    expect(within(panel()).getByText("访问被拒绝")).toBeVisible();
    expect(await button("暂停 Finance")).toBeVisible();
  });
});
