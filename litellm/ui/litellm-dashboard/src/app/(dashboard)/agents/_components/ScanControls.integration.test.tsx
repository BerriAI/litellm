import { act, fireEvent, renderHook, screen, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import type { PropsWithChildren } from "react";
import { renderWithProviders } from "@/../tests/test-utils";
import { afterEach, describe, expect, it, vi } from "vitest";
import i18n from "@/i18n/i18n";
import zhCN from "@/i18n/locales/zh-CN.json";
import { DiscoveredAgents } from "./DiscoveredAgents";
import { useDiscovery } from "./useDiscovery";

const financeId = "00000000-0000-4000-8000-000000000001";
const supportId = "00000000-0000-4000-8000-000000000002";
const salesId = "00000000-0000-4000-8000-000000000003";
const finance = {
  source_id: financeId,
  name: "Finance",
  scope: "production",
  state: "active",
  revision: 4,
  sync_requested: null,
  inventory_revision: 1,
};
const support = { ...finance, source_id: supportId, name: "Support", state: "paused", revision: 7 };
const sales = { ...finance, source_id: salesId, name: "Sales", state: "retired" };
const inventory = {
  sources: [finance, support, sales],
  stopped: false,
  rows: [],
  covered: 1,
  configured: 2,
  count: 0,
  next: null,
};

const failure = (code: string, status: number) =>
  Response.json({ detail: { code, message: `Server sentence for ${code}` } }, { status });
const changedElsewhere = "This source changed. Check its status before you continue.";
const pending = () => new Promise<Response>(() => undefined);

/** Reads answer with `server.inventory`. Changes are answered by the queued `server.change` mocks. */
function open({ canWrite = true, searchParams = "" } = {}) {
  const change = vi.fn<typeof fetch>();
  const read = vi.fn<typeof fetch>(async () => Response.json(server.inventory));
  const server = { inventory, change, read };
  vi.stubGlobal("fetch", ((url, init) => (init?.method === "GET" ? read : change)(url, init)) satisfies typeof fetch);
  renderWithProviders(<DiscoveredAgents token="test-token" canWrite={canWrite} />, {
    searchParams,
    resetUrlUpdateQueueOnMount: false,
  });
  return server;
}

const button = (name: string) => screen.findByRole("button", { name });
const sent = ({ change }: ReturnType<typeof open>, call = 0) => {
  const [url, init] = change.mock.calls[call];
  return { url: String(url), method: init?.method, body: init?.body ? JSON.parse(String(init.body)) : undefined };
};

afterEach(async () => {
  await i18n.changeLanguage("en");
  vi.unstubAllGlobals();
});

describe("Discovery scan controls", () => {
  it("offers Pause for an active source, Resume for a paused one and nothing for a retired one", async () => {
    open();
    expect(await button("Pause Finance")).toBeEnabled();
    expect(screen.getByRole("button", { name: "Resume Support" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Stop scanning" })).toBeEnabled();
    expect(screen.queryByRole("button", { name: /(Pause|Resume) Sales/ })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Resume Finance" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Pause Support" })).not.toBeInTheDocument();
  });

  it("offers a read-only administrator no buttons", async () => {
    open({ canWrite: false });
    expect(await screen.findByText("Finance", { selector: "strong" })).toBeVisible();
    expect(screen.queryByRole("button", { name: /Pause|Resume|Stop/ })).not.toBeInTheDocument();
  });

  it.each([
    { name: "Pause Finance", saved: { ...finance, state: "paused", revision: 5 }, after: "Resume Finance" },
    { name: "Resume Support", saved: { ...support, state: "active", revision: 8 }, after: "Pause Support" },
  ])("sends $name at the current revision and shows the result at once", async ({ name, saved, after }) => {
    const server = open();
    const clicked = await button(name);
    let finish!: (response: Response) => void;
    server.change.mockImplementationOnce(() => new Promise((resolve) => (finish = resolve)));
    fireEvent.click(clicked);
    expect(clicked).toHaveAttribute("aria-disabled", "true");
    fireEvent.click(clicked);
    expect(server.change).toHaveBeenCalledTimes(1);
    server.read.mockImplementation(pending);
    finish(Response.json(saved));
    expect(await button(after)).toBeEnabled();
    const body = { revision: saved.revision - 1, state: saved.state };
    expect(sent(server)).toMatchObject({ method: "PATCH", body });
    expect(sent(server).url).toMatch(new RegExp(`/v1/agents/discovery/sources/${saved.source_id}$`));
  });

  it.each([
    { name: "Stop scanning", saved: { stopped: true }, after: "Resume scanning" },
    { name: "Pause Finance", saved: { ...finance, state: "paused", revision: 5 }, after: "Resume Finance" },
  ])("sends only the first click of a double-click on $name", async ({ name, saved, after }) => {
    const server = open();
    const clicked = await button(name);
    server.change.mockImplementation(async () => Response.json(saved));
    server.read.mockImplementation(pending);
    fireEvent.click(clicked, { detail: 1 });
    const next = await button(after);
    await waitFor(() => expect(next).not.toHaveAttribute("aria-disabled", "true"));
    fireEvent.click(next, { detail: 2 });
    expect(server.change).toHaveBeenCalledTimes(1);
    fireEvent.click(next, { detail: 1 });
    expect(server.change).toHaveBeenCalledTimes(2);
  });

  it("stops and resumes scanning for the whole deployment", async () => {
    const server = open();
    const stop = await button("Stop scanning");
    server.change.mockResolvedValueOnce(Response.json({ stopped: true }));
    server.read.mockImplementation(pending);
    fireEvent.click(stop);
    expect(stop).toHaveAttribute("aria-disabled", "true");
    const resume = await button("Resume scanning");
    await waitFor(() => expect(resume).toBeEnabled());
    server.change.mockResolvedValueOnce(Response.json({ stopped: false }));
    fireEvent.click(resume);
    expect(await button("Stop scanning")).toBeVisible();
    expect(sent(server, 0)).toMatchObject({ method: "POST", url: expect.stringMatching(/\/discovery\/stop$/) });
    expect(sent(server, 1)).toMatchObject({ method: "POST", url: expect.stringMatching(/\/discovery\/resume$/) });
  });

  it("reads the same filter and page again after a change", async () => {
    const server = open({ searchParams: `?agentSource=${financeId}&agentState=missing&agentCursor=page-two` });
    const pause = await button("Pause Finance");
    server.change.mockResolvedValueOnce(Response.json({ ...finance, state: "paused", revision: 5 }));
    server.inventory = { ...inventory, sources: [{ ...finance, state: "paused", revision: 5 }, support] };
    fireEvent.click(pause);
    await waitFor(() => expect(server.read).toHaveBeenCalledTimes(2));
    const reread = String(server.read.mock.calls[1][0]);
    expect(reread).toContain("/inventory?");
    expect(reread).toContain(`source_id=${financeId}`);
    expect(reread).toContain("state=missing");
    expect(reread).toContain("cursor=page-two");
  });

  it("reads a source again after someone else changed it, so the next click works", async () => {
    const server = open();
    const pause = await button("Pause Finance");
    server.inventory = { ...inventory, sources: [{ ...finance, revision: 9 }, support] };
    server.change.mockResolvedValueOnce(failure("source_changed", 409));
    fireEvent.click(pause);
    expect(await screen.findByText(changedElsewhere)).toBeVisible();
    await waitFor(() => expect(server.read).toHaveBeenCalledTimes(3));
    await waitFor(() => expect(pause).not.toHaveAttribute("aria-disabled", "true"));
    server.change.mockResolvedValueOnce(Response.json({ ...finance, state: "paused", revision: 10 }));
    fireEvent.click(pause);
    expect(await button("Resume Finance")).toBeVisible();
    expect(sent(server, 1).body).toEqual({ revision: 9, state: "paused" });
    expect(screen.queryByText(/This source changed/)).not.toBeInTheDocument();
  });

  it("shows Resume and sends nothing more when someone else had already paused the source", async () => {
    const server = open();
    const pause = await button("Pause Finance");
    server.inventory = { ...inventory, sources: [{ ...finance, state: "paused", revision: 5 }, support] };
    server.change.mockResolvedValueOnce(failure("source_changed", 409));
    fireEvent.click(pause);
    const resume = await button("Resume Finance");
    await waitFor(() => expect(resume).not.toHaveAttribute("aria-disabled", "true"));
    expect(resume).toHaveAccessibleDescription(changedElsewhere);
    expect(screen.queryByText(/try again/i)).not.toBeInTheDocument();
    expect(server.change).toHaveBeenCalledTimes(1);
  });

  it("keeps a Stop made while a changed source was still being re-read", async () => {
    const server = open();
    const pause = await button("Pause Finance");
    let answer!: (response: Response) => void;
    server.read.mockImplementation((url) =>
      String(url).endsWith("/sources") ? new Promise((resolve) => (answer = resolve)) : pending(),
    );
    server.change.mockResolvedValueOnce(failure("source_changed", 409));
    fireEvent.click(pause);
    await waitFor(() => expect(server.read).toHaveBeenCalledTimes(2));
    server.change.mockResolvedValueOnce(Response.json({ stopped: true }));
    fireEvent.click(screen.getByRole("button", { name: "Stop scanning" }));
    await button("Resume scanning");
    answer(Response.json({ sources: [{ ...finance, revision: 9 }], stopped: false }));
    await waitFor(() => expect(pause).not.toHaveAttribute("aria-disabled", "true"));
    expect(screen.getByRole("button", { name: "Resume scanning" })).toBeVisible();
    expect(screen.getByRole("button", { name: "Resume Support" })).toBeVisible();
  });

  it("holds the button until the changed source is re-read, so an immediate retry uses it", async () => {
    const server = open();
    const pause = await button("Pause Finance");
    let answer!: (response: Response) => void;
    server.read.mockImplementation((url) =>
      String(url).endsWith("/sources") ? new Promise((resolve) => (answer = resolve)) : pending(),
    );
    server.change.mockResolvedValueOnce(failure("source_changed", 409));
    fireEvent.click(pause);
    await waitFor(() => expect(server.read).toHaveBeenCalledTimes(2));
    expect(pause).toHaveAttribute("aria-disabled", "true");
    answer(Response.json({ sources: [{ ...finance, revision: 9 }], stopped: false }));
    await waitFor(() => expect(pause).not.toHaveAttribute("aria-disabled", "true"));
    server.change.mockResolvedValueOnce(Response.json({ ...finance, state: "paused", revision: 10 }));
    fireEvent.click(pause);
    expect(await button("Resume Finance")).toBeVisible();
    expect(sent(server, 1).body).toEqual({ revision: 9, state: "paused" });
  });

  it("ignores a read sent before the change that answers after it", async () => {
    const request = vi.fn<typeof fetch>().mockResolvedValueOnce(Response.json(inventory));
    vi.stubGlobal("fetch", request);
    const wrapper = ({ children }: PropsWithChildren) => (
      <NuqsTestingAdapter resetUrlUpdateQueueOnMount={false} hasMemory>
        {children}
      </NuqsTestingAdapter>
    );
    const { result } = renderHook(() => useDiscovery("test-token"), { wrapper });
    await waitFor(() => expect(result.current.page).toBeDefined());
    let late!: (response: Response) => void;
    request.mockImplementationOnce(() => new Promise((resolve) => (late = resolve))).mockImplementation(pending);
    fireEvent(document, new Event("visibilitychange"));
    // Inside act the old read is not yet cleaned up, as between React's render and its effects.
    await act(async () => {
      result.current.changed(() => ({ stopped: true }));
      late(Response.json(inventory));
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    expect(result.current.page?.stopped).toBe(true);
  });

  it.each([
    ["Resume Support", "invalid_input", 400, "The saved credential is missing or can't be used."],
    ["Pause Finance", "unknown_source", 404, "Unknown source. Refresh to see all sources."],
    ["Pause Finance", "unavailable", 503, "Discovery unavailable. Refresh to retry."],
    ["Stop scanning", "unavailable", 503, "Discovery unavailable. Refresh to retry."],
  ])("explains %s refused with %s beside the button", async (name, code, status, message) => {
    const server = open();
    const clicked = await button(name);
    server.change.mockResolvedValueOnce(failure(code, status));
    fireEvent.click(clicked);
    const shown = await screen.findByText(message);
    expect(shown).toBeVisible();
    expect(clicked).toHaveAccessibleDescription(message);
    expect(clicked).not.toHaveAttribute("aria-disabled", "true");
    expect(screen.queryByText(/Server sentence/)).not.toBeInTheDocument();
  });

  it.each([
    ["Pause Finance", "401", () => Response.json({ error: { message: "Expired" } }, { status: 401 })],
    ["Pause Finance", "403", () => failure("forbidden", 403)],
    ["Stop scanning", "404 without a code", () => Response.json({ detail: "Not Found" }, { status: 404 })],
  ])("removes the inventory when %s returns %s", async (name, _, response) => {
    const server = open();
    const clicked = await button(name);
    server.read.mockImplementation(pending);
    server.change.mockResolvedValueOnce(response());
    fireEvent.click(clicked);
    expect(await screen.findByRole("alert")).toHaveTextContent("Access unavailable");
    expect(screen.queryByText("Finance", { selector: "strong" })).not.toBeInTheDocument();
  });

  it("words the buttons and refusals in Chinese", async () => {
    i18n.addResourceBundle("zh-CN", "translation", zhCN);
    await i18n.changeLanguage("zh-CN");
    const server = open();
    expect(await button("暂停 Finance")).toBeVisible();
    expect(screen.getByRole("button", { name: "停止扫描" })).toBeVisible();
    server.change.mockResolvedValueOnce(failure("invalid_input", 400));
    fireEvent.click(screen.getByRole("button", { name: "恢复 Support" }));
    expect(await screen.findByText("已保存的凭证缺失或无法使用。")).toBeVisible();
  });
});
