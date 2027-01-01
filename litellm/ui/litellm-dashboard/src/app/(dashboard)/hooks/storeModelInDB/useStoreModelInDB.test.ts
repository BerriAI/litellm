import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { renderHook, waitFor } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React, { ReactNode } from "react";
import { apiClient } from "@/components/networking";
import { proxyConfigKeys } from "../proxyConfig/useProxyConfig";
import { useStoreModelInDB } from "./useStoreModelInDB";

vi.mock("@/components/networking", () => ({
  apiClient: {
    post: vi.fn(),
  },
}));

const mockApiPost = vi.mocked(apiClient.post);

describe("useStoreModelInDB", () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    vi.clearAllMocks();
    queryClient = new QueryClient({
      defaultOptions: {
        mutations: { retry: false },
      },
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  const wrapper = ({ children }: { children: ReactNode }) =>
    React.createElement(QueryClientProvider, { client: queryClient }, children);

  it("sends the ConfigFieldUpdate body to /config/field/update and invalidates proxyConfig queries", async () => {
    mockApiPost.mockResolvedValue({ message: "Success" });
    const invalidateSpy = vi.spyOn(queryClient, "invalidateQueries");

    const { result } = renderHook(() => useStoreModelInDB(), { wrapper });

    result.current.mutate({ store_model_in_db: true });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(mockApiPost).toHaveBeenCalledWith("/config/field/update", {
      accessToken: expect.any(String),
      body: {
        field_name: "store_model_in_db",
        field_value: true,
        config_type: "general_settings",
      },
    });
    expect(invalidateSpy).toHaveBeenCalledWith({ queryKey: proxyConfigKeys.all });
  });

  it("handles setting store_model_in_db to false", async () => {
    mockApiPost.mockResolvedValue({ message: "Success" });

    const { result } = renderHook(() => useStoreModelInDB(), { wrapper });

    result.current.mutate({ store_model_in_db: false });

    await waitFor(() => {
      expect(result.current.isSuccess).toBe(true);
    });

    expect(mockApiPost).toHaveBeenCalledWith("/config/field/update", {
      accessToken: expect.any(String),
      body: {
        field_name: "store_model_in_db",
        field_value: false,
        config_type: "general_settings",
      },
    });
  });

  it("throws when access token is missing", async () => {
    vi.spyOn(await import("../useAuthorized"), "default").mockReturnValue({
      accessToken: null,
      userRole: null,
      userId: null,
      token: null,
      userEmail: null,
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    } as never);

    const { result } = renderHook(() => useStoreModelInDB(), { wrapper });

    result.current.mutate({ store_model_in_db: true });

    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error?.message).toBe("Access token is required");
    expect(mockApiPost).not.toHaveBeenCalled();
  });

  it("propagates API errors from apiClient", async () => {
    const error = new Error("Unauthorized");
    mockApiPost.mockRejectedValue(error);

    const { result } = renderHook(() => useStoreModelInDB(), { wrapper });

    result.current.mutate({ store_model_in_db: true });

    await waitFor(() => {
      expect(result.current.isError).toBe(true);
    });

    expect(result.current.error).toBe(error);
  });
});
