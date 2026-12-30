import { getUiSettings } from "@/components/networking";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React, { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useRolesEnabled } from "./useRolesEnabled";
import { useUISettings } from "./useUISettings";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost",
  getUiSettings: vi.fn(),
}));

describe("useRolesEnabled", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    vi.clearAllMocks();
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  const render = () => renderHook(() => ({ enabled: useRolesEnabled(), query: useUISettings() }), { wrapper }).result;

  it("is off while the settings load and on once the proxy says so", async () => {
    vi.mocked(getUiSettings).mockResolvedValue({ enable_custom_roles: true });
    const result = render();
    expect(result.current.enabled).toBe(false);
    await waitFor(() => expect(result.current.enabled).toBe(true));
  });

  it("is off when the proxy leaves the field out", async () => {
    vi.mocked(getUiSettings).mockResolvedValue({ values: {} });
    const result = render();
    await waitFor(() => expect(result.current.query.isSuccess).toBe(true));
    expect(result.current.enabled).toBe(false);
  });

  it("is off when the settings request fails", async () => {
    vi.mocked(getUiSettings).mockRejectedValue(new Error("unavailable"));
    const result = render();
    await waitFor(() => expect(result.current.query.isError).toBe(true));
    expect(result.current.enabled).toBe(false);
  });

  it("turns off when a refresh fails after the flag was on", async () => {
    vi.mocked(getUiSettings)
      .mockResolvedValueOnce({ enable_custom_roles: true })
      .mockRejectedValue(new Error("unavailable"));
    const result = render();
    await waitFor(() => expect(result.current.enabled).toBe(true));
    await result.current.query.refetch();
    await waitFor(() => expect(result.current.enabled).toBe(false));
  });
});
