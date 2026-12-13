import { screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import { FactorySidebar } from "@/components/factory/FactorySidebar";
import FactoryView from "./FactoryView";

const SERVICE = "https://factory.example.com";
const network = vi.fn<typeof fetch>();

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });

const serve = (routes: Record<string, () => Response>) => {
  network.mockImplementation(async (input, init) => {
    const request = input instanceof Request ? input : new Request(new URL(String(input), window.location.href), init);
    const url = new URL(request.url);
    const route = routes[`${request.method} ${url.origin === SERVICE ? url.pathname : `proxy:${url.pathname}`}`];
    return route ? route() : json({ error: "not_found" }, 404);
  });
};

const ticket = () => json({ factory_url: SERVICE, ticket: "ticket-1", expires_in: 60 });

const view = () =>
  renderWithProviders(
    <>
      <FactorySidebar collapsed={false} />
      <FactoryView />
    </>,
  );

beforeEach(() => {
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  vi.unstubAllGlobals();
  testQueryClient.clear();
  network.mockReset();
});

it("explains what to set when the proxy has no Factory service configured", async () => {
  serve({});

  view();

  expect(await screen.findByText("LITELLM_FACTORY_URL")).toBeInTheDocument();
  expect(screen.getByText("LITELLM_FACTORY_SIGNING_KEY")).toBeInTheDocument();
});

it("frames the page and the sidebar from the Factory service, each signed in with its own ticket", async () => {
  let issued = 0;
  serve({
    "GET proxy:/factory/ticket": () => json({ factory_url: SERVICE, ticket: `ticket-${++issued}`, expires_in: 60 }),
    "GET /_f/health": () => json({ status: "ok" }),
  });

  view();

  await waitFor(() => expect(screen.getAllByTitle("LiteLLM Factory")).toHaveLength(2));
  const frames = screen.getAllByTitle("LiteLLM Factory");
  const entries = frames.map((frame) => new URL(frame.getAttribute("src") ?? ""));
  expect(entries.map((url) => url.origin + url.pathname)).toEqual([`${SERVICE}/_f/enter`, `${SERVICE}/_f/enter`]);
  expect(entries.map((url) => url.searchParams.get("view")).sort()).toEqual(["app", "sidebar"]);
  expect(new Set(entries.map((url) => url.searchParams.get("ticket"))).size).toBe(2);
});

it("offers a retry instead of a broken frame when the Factory service does not answer", async () => {
  network.mockImplementation(async (input) => {
    if (String(input instanceof Request ? input.url : input).startsWith(SERVICE))
      throw new TypeError("Failed to fetch");
    return ticket();
  });

  view();

  expect(await screen.findByRole("alert")).toHaveTextContent("did not answer");
  expect(screen.queryByTitle("LiteLLM Factory")).not.toBeInTheDocument();
});
