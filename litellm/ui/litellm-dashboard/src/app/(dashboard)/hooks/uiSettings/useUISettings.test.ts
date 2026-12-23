import { getUiSettings } from "@/components/networking";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React, { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { useUISettings } from "./useUISettings";

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));

// Mock the networking function
vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "http://localhost",
  getUiSettings: vi.fn(),
}));

// Mock data
const mockUISettings: Record<string, any> = {
  values: { aria_internal_user_access: "own_and_team_usage" },
  theme: "dark",
  language: "en",
  notifications: true,
  dashboard_layout: "compact",
  api_keys_visible: false,
};

describe("useUISettings", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

    // Reset all mocks
    vi.clearAllMocks();
    vi.mocked(useControlPlane).mockReturnValue(null);
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should return UI settings data when query is successful", async () => {
    // Mock successful API call
    (getUiSettings as any).mockResolvedValue(mockUISettings);

    const { result } = renderHook(() => useUISettings(), { wrapper });

    // Initially loading
    expect(result.current.isLoading).toBe(true);
    expect(result.current.data).toBeUndefined();

    // Wait for success
    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual(mockUISettings);
    expect(result.current.error).toBeNull();
    expect(getUiSettings).toHaveBeenCalledWith("http://localhost");
    expect(getUiSettings).toHaveBeenCalledTimes(1);
  });

  it("should handle error when getUiSettings fails", async () => {
    const errorMessage = "Failed to fetch UI settings";
    const testError = new Error(errorMessage);

    // Mock failed API call
    (getUiSettings as any).mockRejectedValue(testError);

    const { result } = renderHook(() => useUISettings(), { wrapper });

    // Initially loading
    expect(result.current.isLoading).toBe(true);

    // Wait for error
    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(testError);
    expect(result.current.data).toBeUndefined();
    expect(getUiSettings).toHaveBeenCalledWith("http://localhost");
    expect(getUiSettings).toHaveBeenCalledTimes(1);
  });

  it("should return empty object when API returns empty settings", async () => {
    // Mock API returning empty object
    (getUiSettings as any).mockResolvedValue({});

    const { result } = renderHook(() => useUISettings(), { wrapper });

    // Wait for success
    await waitFor(() => {
      expect(result.current.isLoading).toBe(false);
      expect(result.current.isSuccess).toBe(true);
    });

    expect(result.current.data).toEqual({});
    expect(getUiSettings).toHaveBeenCalledWith("http://localhost");
  });

  it("should handle network timeout error", async () => {
    const timeoutError = new Error("Network timeout");

    // Mock network timeout
    (getUiSettings as any).mockRejectedValue(timeoutError);

    const { result } = renderHook(() => useUISettings(), { wrapper });

    // Wait for error
    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toEqual(timeoutError);
    expect(result.current.data).toBeUndefined();
  });

  it("retries a failed settings call when a consumer mounts, unless that consumer opts out", async () => {
    vi.mocked(getUiSettings).mockRejectedValue(new Error("Database not connected"));
    const first = renderHook(() => useUISettings(), { wrapper });
    await waitFor(() => expect(first.result.current.isError).toBe(true));

    renderHook(() => useUISettings({ retryOnMount: false }), { wrapper });
    expect(getUiSettings).toHaveBeenCalledTimes(1);

    renderHook(() => useUISettings(), { wrapper });
    await waitFor(() => expect(getUiSettings).toHaveBeenCalledTimes(2));
  });

  it("reads each selected dataplane's own settings, and none before one is selected", async () => {
    const select = (selected: string | null) =>
      vi.mocked(useControlPlane).mockReturnValue({ selected } as ReturnType<typeof useControlPlane>);
    const render = () => renderHook(() => useUISettings({ selectedDataplane: true }), { wrapper });
    select(null);
    expect(render().result.current.fetchStatus).toBe("idle");
    expect(getUiSettings).not.toHaveBeenCalled();

    vi.mocked(getUiSettings).mockResolvedValueOnce({ enable_change_requests: true }).mockResolvedValueOnce({});
    select("east");
    const east = render();
    await waitFor(() => expect(east.result.current.data).toEqual({ enable_change_requests: true }));
    select("west");
    const west = render();
    await waitFor(() => expect(west.result.current.data).toEqual({}));
    expect(getUiSettings).toHaveBeenCalledTimes(2);
  });
});
