import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import { getGatewayBaseUrl } from "@/components/networking";

import CreatedKeyDisplay from "./CreatedKeyDisplay";

const network = vi.hoisted(() => ({ getUiSettings: vi.fn() }));

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  ...network,
}));

const RETRY_DELAY_MS = 10_000;
const POLL_INTERVAL_MS = 30_000;

const SettingsPoller = () => {
  useUISettings({ staleTime: 0, refetchInterval: POLL_INTERVAL_MS });
  return null;
};

describe("CreatedKeyDisplay", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.resetAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("falls back to the default URL when the first load fails and offers the regions once a retry succeeds", async () => {
    network.getUiSettings.mockRejectedValueOnce(new Error("settings unavailable")).mockResolvedValue({
      values: { gateway_urls: [{ name: "US", url: "https://us.example.com" }] },
    });
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: 1, retryDelay: RETRY_DELAY_MS } },
    });
    render(
      <QueryClientProvider client={queryClient}>
        <CreatedKeyDisplay apiKey="<API_KEY>" />
      </QueryClientProvider>,
    );
    expect(screen.getByRole("button", { name: "Copy URL" })).toBeDisabled();

    expect(await screen.findByText(getGatewayBaseUrl())).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy URL" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Copy instructions" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Show" })).toBeEnabled();
    expect(network.getUiSettings).toHaveBeenCalledTimes(1);

    await act(() => vi.advanceTimersByTimeAsync(RETRY_DELAY_MS));

    expect(screen.getByRole("combobox", { name: "Region:" })).toHaveTextContent("US");
    expect(screen.getByText("https://us.example.com")).toBeInTheDocument();
  });

  it("keeps the default URL while another screen polls settings that never loaded", async () => {
    network.getUiSettings
      .mockRejectedValueOnce(new Error("settings unavailable"))
      .mockRejectedValueOnce(new Error("settings unavailable"))
      .mockReturnValue(new Promise(() => {}));
    const queryClient = new QueryClient({
      defaultOptions: { queries: { retry: 1, retryDelay: RETRY_DELAY_MS } },
    });
    render(
      <QueryClientProvider client={queryClient}>
        <SettingsPoller />
        <CreatedKeyDisplay apiKey="<API_KEY>" />
      </QueryClientProvider>,
    );
    await act(() => vi.advanceTimersByTimeAsync(RETRY_DELAY_MS));
    expect(network.getUiSettings).toHaveBeenCalledTimes(2);
    expect(queryClient.isFetching()).toBe(0);

    await act(() => vi.advanceTimersByTimeAsync(POLL_INTERVAL_MS));

    expect(network.getUiSettings).toHaveBeenCalledTimes(3);
    expect(queryClient.isFetching()).toBe(1);
    expect(screen.getByText(getGatewayBaseUrl())).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Copy URL" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Copy instructions" })).toBeEnabled();
    expect(screen.getByRole("button", { name: "Show" })).toBeEnabled();
  });
});
