import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useClaudeCodeMarketplaceName } from "./useClaudeCodeMarketplaceName";

const renderMarketplaceName = (respond: () => Promise<Response>) => {
  const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(respond);
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const { result } = renderHook(() => useClaudeCodeMarketplaceName(), {
    wrapper: ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });
  const settled = () =>
    waitFor(() =>
      expect(
        client
          .getQueryCache()
          .getAll()
          .map((query) => query.state.status),
      ).toEqual(["success"]),
    );
  return { result, fetchSpy, settled };
};

describe("useClaudeCodeMarketplaceName", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each([
    [{ claude_code_marketplace_name: "acme-internal" }, "acme-internal"],
    [{}, "litellm"],
  ])("reads %o from the UI config as marketplace name %s", async (config, name) => {
    const { result, fetchSpy, settled } = renderMarketplaceName(
      async () => new Response(JSON.stringify(config), { status: 200 }),
    );

    await settled();
    expect(result.current).toBe(name);
    expect(fetchSpy.mock.calls.map(([request]) => new URL((request as Request).url).pathname)).toEqual([
      "/.well-known/litellm-ui-config",
    ]);
  });

  it("uses the default name while the proxy has not answered yet", async () => {
    const { result, fetchSpy } = renderMarketplaceName(() => new Promise<Response>(() => {}));

    await waitFor(() => expect(fetchSpy).toHaveBeenCalled());
    expect(result.current).toBe("litellm");
  });
});
