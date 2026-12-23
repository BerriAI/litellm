import React, { ReactNode } from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useHealthReadinessDetails } from "./useHealthReadinessDetails";

const mockUseOptionalAuth = vi.fn();
const mockProxyFetch = vi.fn();

vi.mock("@/contexts/AuthContext", () => ({
  useOptionalAuth: () => mockUseOptionalAuth(),
}));

vi.mock("@/lib/http/controlPlaneProxy", () => ({
  proxyFetch: (...args: unknown[]) => mockProxyFetch(...args),
}));

vi.mock("@/components/networking", () => ({
  getProxyBaseUrl: () => "https://proxy.example.com",
  getGlobalLitellmHeaderName: () => "Authorization",
}));

describe("useHealthReadinessDetails", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });
    vi.clearAllMocks();
    mockProxyFetch.mockResolvedValue({
      ok: true,
      json: async () => ({ status: "healthy" }),
    });
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("should fetch health readiness details for writable proxy admins", async () => {
    mockUseOptionalAuth.mockReturnValue({ userRole: "Admin", isViewOnly: false });

    const { result } = renderHook(() => useHealthReadinessDetails("test-token"), { wrapper });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });
    expect(mockProxyFetch).toHaveBeenCalledWith(
      "https://proxy.example.com/health/readiness/details",
      expect.objectContaining({ method: "GET" }),
    );
  });

  it.each([
    { userRole: "Internal User", isViewOnly: false },
    { userRole: "Internal Viewer", isViewOnly: true },
    { userRole: "Admin", isViewOnly: true },
    { userRole: "Admin Viewer", isViewOnly: true },
  ])("should not fetch health readiness details for role $userRole (isViewOnly=$isViewOnly)", (auth) => {
    mockUseOptionalAuth.mockReturnValue(auth);

    const { result } = renderHook(() => useHealthReadinessDetails("test-token"), { wrapper });

    expect(result.current.fetchStatus).toBe("idle");
    expect(mockProxyFetch).not.toHaveBeenCalled();
  });
});
