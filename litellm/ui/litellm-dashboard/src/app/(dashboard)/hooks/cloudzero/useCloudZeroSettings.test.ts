import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderHook, waitFor } from "@testing-library/react";
import React, { type ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  cloudZeroSettingsKeys,
  useCloudZeroDeleteSettings,
  useCloudZeroSettings,
  useCloudZeroUpdateSettings,
} from "./useCloudZeroSettings";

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

const SETTINGS = { api_key_masked: "cz-****1234", connection_id: "conn-1", timezone: "UTC", status: "configured" };

describe("useCloudZeroSettings", () => {
  const render = (token = "test-token") => renderHook(() => useCloudZeroSettings(token), { wrapper });

  it("returns the stored settings", async () => {
    respond(200, SETTINGS);
    const { result } = render();

    await waitFor(() => expect(result.current.data).toEqual(SETTINGS));
    expect(request()).toMatchObject({
      url: "https://proxy.example.com/cloudzero/settings",
      method: "GET",
      headers: AUTH,
    });
  });

  it("returns null when neither the key nor the connection id is set", async () => {
    const unconfigured = { api_key_masked: null, connection_id: null, timezone: null, status: null };
    respond(200, unconfigured);
    const { result } = render();

    await waitFor(() => expect(result.current.data).toBeNull());
  });

  it("returns the settings when only the connection id is set", async () => {
    respond(200, { connection_id: "conn-1" });
    const { result } = render();

    await waitFor(() => expect(result.current.data).toEqual({ connection_id: "conn-1" }));
  });

  it("surfaces the proxy's error message", async () => {
    respond(500, { detail: { error: "Failed to decrypt CloudZero API key" } });
    const { result } = render();

    await waitFor(() => expect(result.current.error?.message).toBe("Failed to decrypt CloudZero API key"));
  });

  it("does not fetch without an access token", () => {
    render("");

    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe.each([
  {
    name: "useCloudZeroUpdateSettings",
    useRun: (token: string) => {
      const { mutateAsync } = useCloudZeroUpdateSettings(token);
      return () => mutateAsync({ connection_id: "conn-2", timezone: "UTC" });
    },
    sent: {
      url: "https://proxy.example.com/cloudzero/settings",
      method: "PUT",
      body: { connection_id: "conn-2", timezone: "UTC" },
    },
  },
  {
    name: "useCloudZeroDeleteSettings",
    useRun: (token: string) => {
      const { mutateAsync } = useCloudZeroDeleteSettings(token);
      return () => mutateAsync();
    },
    sent: { url: "https://proxy.example.com/cloudzero/delete", method: "DELETE", body: undefined },
  },
])("$name", ({ useRun, sent }) => {
  const isInvalidated = () => queryClient.getQueryState(cloudZeroSettingsKeys.list({}))?.isInvalidated;

  beforeEach(() => {
    queryClient.setQueryData(cloudZeroSettingsKeys.list({}), SETTINGS);
  });

  it("sends the request and refetches the settings", async () => {
    respond(200, SAVED);
    const { result } = renderHook(() => useRun("test-token"), { wrapper });

    await expect(result.current()).resolves.toEqual(SAVED);
    expect(request()).toEqual({ ...sent, headers: expect.objectContaining(AUTH) });
    expect(isInvalidated()).toBe(true);
  });

  it("rejects with the proxy's message and status, and leaves the settings alone", async () => {
    respond(404, { detail: { error: "CloudZero settings not found" } });
    const { result } = renderHook(() => useRun("test-token"), { wrapper });

    await expect(result.current()).rejects.toMatchObject({ message: "CloudZero settings not found", status: 404 });
    expect(isInvalidated()).toBe(false);
  });

  it("does not call the proxy without an access token", async () => {
    const { result } = renderHook(() => useRun(""), { wrapper });

    await expect(result.current()).rejects.toThrow("Access token is required");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
