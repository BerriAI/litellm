import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook } from "@testing-library/react";
import React, { type ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { useCloudZeroCreate } from "./useCloudZeroCreate";
import { cloudZeroSettingsKeys } from "./useCloudZeroSettings";

vi.mock("@/components/networking", async () => {
  const { createApiClient } = await import("@/lib/http/client");
  return {
    apiClient: createApiClient({
      getBaseUrl: () => "https://proxy.example.com",
      getAuthHeaderName: () => "X-LiteLLM-API-Key",
    }),
  };
});

const fetchMock = vi.fn<typeof fetch>();
const respond = (status: number, body: object) =>
  fetchMock.mockImplementation(async () => new Response(JSON.stringify(body), { status }));

const request = () => {
  const [url, init] = fetchMock.mock.calls[0];
  const body = typeof init?.body === "string" ? JSON.parse(init.body) : undefined;
  return { url, method: init?.method, headers: init?.headers, body };
};

const AUTH = { "X-LiteLLM-API-Key": "Bearer test-token" };
const SAVED = { message: "saved", status: "success" };

let queryClient: QueryClient;
const wrapper = ({ children }: { children: ReactNode }) =>
  React.createElement(QueryClientProvider, { client: queryClient }, children);

beforeEach(() => {
  queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
});

describe("useCloudZeroCreate", () => {
  const params = { api_key: "cz-key", connection_id: "conn-1", timezone: "UTC" };

  it("posts the integration and refetches the settings", async () => {
    respond(200, SAVED);
    queryClient.setQueryData(cloudZeroSettingsKeys.list({}), null);
    const { result } = renderHook(() => useCloudZeroCreate("test-token"), { wrapper });

    await expect(result.current.mutateAsync(params)).resolves.toEqual(SAVED);

    const expectedRequest = {
      url: "https://proxy.example.com/cloudzero/init",
      method: "POST",
      headers: AUTH,
      body: params,
    };
    expect(request()).toMatchObject(expectedRequest);
    expect(queryClient.getQueryState(cloudZeroSettingsKeys.list({}))?.isInvalidated).toBe(true);
  });

  it("rejects with the proxy's message, status, and body, and leaves the settings alone", async () => {
    const body = { detail: { error: "Failed to initialize CloudZero settings" } };
    respond(500, body);
    queryClient.setQueryData(cloudZeroSettingsKeys.list({}), null);
    const { result } = renderHook(() => useCloudZeroCreate("test-token"), { wrapper });

    await expect(result.current.mutateAsync(params)).rejects.toMatchObject({
      message: "Failed to initialize CloudZero settings",
      status: 500,
      body,
    });
    expect(queryClient.getQueryState(cloudZeroSettingsKeys.list({}))?.isInvalidated).toBe(false);
  });

  it("does not call the proxy without an access token", async () => {
    const { result } = renderHook(() => useCloudZeroCreate(""), { wrapper });

    await expect(result.current.mutateAsync(params)).rejects.toThrow("Access token is required");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
