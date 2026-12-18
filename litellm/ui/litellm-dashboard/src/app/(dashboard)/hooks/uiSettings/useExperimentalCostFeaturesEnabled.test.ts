import { getUiSettings } from "@/components/networking";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React, { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { useExperimentalCostFeaturesEnabled } from "./useExperimentalCostFeaturesEnabled";
import { useUISettings } from "./useUISettings";

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost",
  getUiSettings: vi.fn(),
}));

describe("useExperimentalCostFeaturesEnabled", () => {
  it.each([
    [{ values: { enable_experimental_cost_features: true } }, true],
    [{ values: { enable_experimental_cost_features: false } }, false],
    [{ values: { enable_experimental_cost_features: "true" } }, false],
    [{ values: {} }, false],
  ])("reads %j as %s", async (settings, enabled) => {
    vi.mocked(getUiSettings).mockResolvedValue(settings);
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: ReactNode }) =>
      React.createElement(QueryClientProvider, { client: queryClient }, children);
    const { result } = renderHook(() => ({ enabled: useExperimentalCostFeaturesEnabled(), query: useUISettings() }), {
      wrapper,
    });
    await waitFor(() => expect(result.current.query.isSuccess).toBe(true));
    expect(result.current.enabled).toBe(enabled);
  });
});
