/* @vitest-environment jsdom */
import React from "react";
import { renderHook, waitFor } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useToolsetAddableServers } from "./useToolsetAddableServers";

const client = vi.hoisted(() => ({ POST: vi.fn() }));
vi.mock("@/lib/http/api", () => ({ backgroundFetchClient: client }));

const wrapper = ({ children }: { children: React.ReactNode }) =>
  React.createElement(
    QueryClientProvider,
    { client: new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } }) },
    children,
  );

describe("useToolsetAddableServers", () => {
  it("keeps a role limited to the servers it may add after the picker closes", async () => {
    client.POST.mockResolvedValue({ data: { server_ids: ["remote"] } });
    const serverIds = ["remote", "artifacts"];
    const { result, rerender } = renderHook(({ open }) => useToolsetAddableServers(true, open, serverIds), {
      wrapper,
      initialProps: { open: true },
    });
    await waitFor(() => expect(result.current.serverIds).toEqual(new Set(["remote"])));

    rerender({ open: false });

    expect(result.current).toEqual({ serverIds: new Set(["remote"]), loading: false });
  });
});
