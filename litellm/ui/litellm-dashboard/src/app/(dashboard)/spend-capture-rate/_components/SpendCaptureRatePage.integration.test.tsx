import { afterEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { fireEvent, jsonResponse, render, screen, waitFor, within } from "../../../../../tests/test-utils";
import SpendCaptureRatePage from "./SpendCaptureRatePage";

const auth = vi.hoisted(() => ({ userRole: "proxy_admin" }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "sk-test", userRole: auth.userRole }),
}));

const REPORT = {
  provider: "openai",
  start_date: "2026-03-01",
  end_date: "2026-03-02",
  captured_spend: 60,
  provider_spend: 100,
  capture_rate: 0.6,
  threshold: 0.9,
  below_threshold: true,
  upper_threshold: 1.1,
  above_threshold: false,
  days: [
    { date: "2026-03-01", captured_spend: 10, provider_spend: 50, capture_rate: 0.2 },
    { date: "2026-03-02", captured_spend: 60, provider_spend: 50, capture_rate: 1.2 },
  ],
};

const renderPage = (searchParams = "?start=2026-03-01&end=2026-03-02&upper=1.1") =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <NuqsTestingAdapter searchParams={searchParams} hasMemory>
        <SpendCaptureRatePage />
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );

const requestedUrls = (fetchSpy: { mock: { calls: unknown[][] } }) =>
  fetchSpy.mock.calls.map(([request]) => new URL((request as Request).url));

describe("SpendCaptureRatePage", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    auth.userRole = "proxy_admin";
  });

  it("requests the chosen window and bounds and flags the days outside them", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(jsonResponse(REPORT)));
    renderPage();

    expect(await screen.findByText("60.0%")).toBeVisible();
    const [url] = requestedUrls(fetchSpy);
    expect(url.pathname).toBe("/spend/capture_rate");
    expect(url.search).toBe(
      "?provider=openai&start_date=2026-03-01&end_date=2026-03-02&threshold=0.9&upper_threshold=1.1",
    );
    expect(screen.getByText("$40.00")).toBeVisible();
    expect(within(screen.getByRole("row", { name: /2026-03-01/ })).getByText("Under bill")).toBeVisible();
    expect(within(screen.getByRole("row", { name: /2026-03-02/ })).getByText("Over bill")).toBeVisible();
  });

  it("refetches with the new lower bound when the admin changes it", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(jsonResponse(REPORT)));
    renderPage();
    await screen.findByText("60.0%");

    fireEvent.change(screen.getByLabelText("Alert under (ratio)"), { target: { value: "0.5" } });

    await waitFor(() => expect(requestedUrls(fetchSpy).at(-1)?.searchParams.get("threshold")).toBe("0.5"));
  });

  it("reads the bill of the provider named in the URL and names it in the description", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(() => Promise.resolve(jsonResponse({ ...REPORT, provider: "bedrock" })));
    renderPage("?provider=bedrock&start=2026-03-01&end=2026-03-02");

    expect(await screen.findByText(/tracked for Amazon Bedrock divided by what Amazon Bedrock billed/)).toBeVisible();
    await waitFor(() => expect(requestedUrls(fetchSpy)[0]?.searchParams.get("provider")).toBe("bedrock"));
  });

  it("shows the proxy's reason when the provider bill cannot be read", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(() =>
      Promise.resolve(jsonResponse({ detail: "OPENAI_ADMIN_KEY is not set on the proxy" }, 503)),
    );
    renderPage();

    expect(await screen.findByRole("alert")).toHaveTextContent("OPENAI_ADMIN_KEY is not set on the proxy");
  });

  it("asks nothing of the proxy while the bounds are invalid", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(jsonResponse(REPORT)));
    renderPage("?start=2026-03-05&end=2026-03-02");

    expect(await screen.findByText(/Pick a start day on or before the end day/)).toBeVisible();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("does not call the admin endpoint for a non-admin", () => {
    auth.userRole = "internal_user";
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(() => Promise.resolve(jsonResponse(REPORT)));
    renderPage();

    expect(screen.getByText("Cost reconciliation is available to proxy admins only")).toBeVisible();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
