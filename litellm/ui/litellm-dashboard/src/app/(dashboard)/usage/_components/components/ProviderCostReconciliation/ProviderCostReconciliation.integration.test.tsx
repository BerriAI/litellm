import { afterEach, describe, expect, it, vi } from "vitest";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { fireEvent, jsonResponse, render, screen, waitFor, within } from "../../../../../../../tests/test-utils";
import ProviderCostReconciliation from "./ProviderCostReconciliation";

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

const AZURE_REPORT = {
  ...REPORT,
  provider: "azure",
  days: [
    { date: "2026-03-01", captured_spend: 30, provider_spend: 30, capture_rate: 1 },
    { date: "2026-03-02", captured_spend: 25, provider_spend: 20, capture_rate: 1.25 },
  ],
};

const renderPage = (searchParams = "?start=2026-03-01&end=2026-03-02") =>
  render(
    <QueryClientProvider client={new QueryClient()}>
      <NuqsTestingAdapter searchParams={searchParams} hasMemory>
        <ProviderCostReconciliation />
      </NuqsTestingAdapter>
    </QueryClientProvider>,
  );

const requestedUrls = (fetchSpy: { mock: { calls: unknown[][] } }) =>
  fetchSpy.mock.calls.map(([request]) => new URL((request as Request).url));

const mockProviders = () =>
  vi.spyOn(globalThis, "fetch").mockImplementation((request) => {
    const provider = new URL((request as Request).url).searchParams.get("provider");
    if (provider === "vertex_ai") return Promise.resolve(jsonResponse({ detail: "set gcp_billing_export_table" }, 502));
    if (provider === "anthropic")
      return Promise.resolve(
        jsonResponse(
          { detail: "ANTHROPIC_ADMIN_KEY is not set on the proxy, so the anthropic bill cannot be read" },
          503,
        ),
      );
    if (provider === "bedrock")
      return Promise.resolve(jsonResponse({ detail: "not authorized to perform ce:GetCostAndUsage" }, 503));
    return Promise.resolve(jsonResponse(provider === "azure" ? AZURE_REPORT : REPORT));
  });

describe("ProviderCostReconciliation", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
    auth.userRole = "proxy_admin";
  });

  it("asks every provider for the chosen window and bounds", async () => {
    const fetchSpy = mockProviders();
    renderPage();

    await screen.findByLabelText("Billed");
    const urls = requestedUrls(fetchSpy);
    expect(urls.map((url) => url.searchParams.get("provider")).sort()).toEqual([
      "anthropic",
      "azure",
      "bedrock",
      "openai",
      "vertex_ai",
    ]);
    expect(urls.find((url) => url.searchParams.get("provider") === "openai")?.search).toBe(
      "?start_date=2026-03-01&end_date=2026-03-02&threshold=0.9&upper_threshold=1.1&provider=openai",
    );
  });

  it("totals the connected providers in each card and marks the rest not connected", async () => {
    mockProviders();
    renderPage();

    const billed = await screen.findByLabelText("Billed");
    expect(await within(billed).findByText("$150.00")).toBeVisible();
    expect(within(billed).getByText("$100.00")).toBeVisible();
    expect(within(billed).getByText("$50.00")).toBeVisible();
    expect(within(billed).getAllByText("not connected")).toHaveLength(3);
    expect(within(screen.getByLabelText("LiteLLM tracked")).getByText("$125.00")).toBeVisible();
    const difference = screen.getByLabelText("Difference");
    expect(within(difference).getByText("+$25.00")).toBeVisible();
    expect(within(difference).getByText("Billed more than LiteLLM tracked")).toBeVisible();
    expect(within(difference).getByText("+$30.00")).toBeVisible();
    expect(within(difference).getByText("-$5.00")).toBeVisible();
    expect(await screen.findByText("LiteLLM tracked · OpenAI")).toBeVisible();
    expect(screen.getByText("LiteLLM tracked · Azure")).toBeVisible();
    expect(screen.queryByText("LiteLLM tracked · Amazon Bedrock")).not.toBeInTheDocument();
    expect(screen.queryByText("LiteLLM tracked · Google Vertex AI")).not.toBeInTheDocument();
  });

  it("shows each provider as its own bill arrives and marks the rest as loading", async () => {
    let finishBedrock: (response: Response) => void = () => undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((request) => {
      const provider = new URL((request as Request).url).searchParams.get("provider");
      if (provider === "bedrock") return new Promise<Response>((resolve) => (finishBedrock = resolve));
      if (provider === "openai") return Promise.resolve(jsonResponse(REPORT));
      return Promise.resolve(jsonResponse({ detail: "billing access is not configured" }, 502));
    });
    renderPage();

    const openai = await screen.findByRole("row", { name: /OpenAI.*70\.0%/ });
    expect(within(openai).getByText("Under bill")).toBeVisible();
    expect(await screen.findByText("Reading the provider bills, still waiting on Amazon Bedrock")).toBeVisible();
    const bedrock = screen.getByRole("row", { name: /Amazon Bedrock/ });
    expect(within(bedrock).getByText("loading")).toBeVisible();
    expect(within(bedrock).queryByText("not connected")).not.toBeInTheDocument();
    expect(within(screen.getByRole("row", { name: /Azure/ })).getByText("not connected")).toBeVisible();
    const billed = screen.getByLabelText("Billed");
    expect(within(billed).getAllByText("$100.00")).toHaveLength(2);
    expect(within(billed).getAllByText("loading")).toHaveLength(1);

    finishBedrock(jsonResponse({ ...AZURE_REPORT, provider: "bedrock" }));

    expect(await within(billed).findByText("$150.00")).toBeVisible();
    expect(screen.queryByText(/still waiting on/)).not.toBeInTheDocument();
    expect(screen.queryByText("loading")).not.toBeInTheDocument();
  });

  it("shows why a provider is not connected in its row", async () => {
    mockProviders();
    renderPage();

    const row = await screen.findByRole("row", { name: /Amazon Bedrock.*not connected/ });
    expect(within(row).getByRole("alert")).toHaveTextContent("not authorized to perform ce:GetCostAndUsage");
  });

  it("lists Anthropic with the reason its bill cannot be read", async () => {
    mockProviders();
    renderPage();

    const row = await screen.findByRole("row", { name: /Anthropic.*not connected/ });
    expect(within(row).getByRole("alert")).toHaveTextContent("ANTHROPIC_ADMIN_KEY is not set on the proxy");
  });

  it("expands a provider into its days and flags the ones outside the bounds", async () => {
    mockProviders();
    renderPage();

    const openai = await screen.findByRole("row", { name: /OpenAI.*70\.0%/ });
    expect(within(openai).getByText("Under bill")).toBeVisible();
    expect(screen.queryByRole("row", { name: /2026-03-01/ })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Show daily rows for OpenAI" }));

    expect(within(screen.getByRole("row", { name: /2026-03-01/ })).getByText("Under bill")).toBeVisible();
    expect(within(screen.getByRole("row", { name: /2026-03-02/ })).getByText("Over bill")).toBeVisible();
  });

  it("leaves days that have not settled out of the totals and says so", async () => {
    vi.useFakeTimers({ now: new Date("2026-03-03T12:00:00Z"), toFake: ["Date"] });
    mockProviders();
    renderPage("?start=2026-03-01&end=2026-03-02&settle=2");

    expect(await screen.findByRole("status")).toHaveTextContent(
      "2026-03-02 is not included yet. Provider bills take about 2 days to finalize",
    );
    expect(await within(await screen.findByLabelText("Billed")).findByText("$80.00")).toBeVisible();
    fireEvent.click(await screen.findByRole("button", { name: "Show daily rows for OpenAI" }));
    expect(within(screen.getByRole("row", { name: /2026-03-02/ })).getByText("pending")).toBeVisible();
  });

  it("defaults to the last 30 days and switches the window from the preset", async () => {
    vi.useFakeTimers({ now: new Date("2026-03-31T12:00:00Z"), toFake: ["Date"] });
    const fetchSpy = mockProviders();
    renderPage("");

    await screen.findByLabelText("Billed");
    expect(requestedUrls(fetchSpy)[0]?.searchParams.get("start_date")).toBe("2026-03-02");
    expect(requestedUrls(fetchSpy)[0]?.searchParams.get("end_date")).toBe("2026-03-31");
    expect(screen.getByLabelText("Range")).toHaveTextContent("Last 30 days");
  });

  it("refetches with the new lower bound when the admin changes it", async () => {
    const fetchSpy = mockProviders();
    renderPage();
    await screen.findByLabelText("Billed");

    fireEvent.change(screen.getByLabelText("Alert under (ratio)"), { target: { value: "0.5" } });

    await waitFor(() => expect(requestedUrls(fetchSpy).at(-1)?.searchParams.get("threshold")).toBe("0.5"));
  });

  it("asks nothing of the proxy while the bounds are invalid", async () => {
    const fetchSpy = mockProviders();
    renderPage("?start=2026-03-05&end=2026-03-02");

    expect(await screen.findByText(/Pick a start day on or before the end day/)).toBeVisible();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("does not call the admin endpoint for a non-admin", () => {
    auth.userRole = "internal_user";
    const fetchSpy = mockProviders();
    renderPage();

    expect(screen.getByText("Provider cost reconciliation is available to proxy admins only")).toBeVisible();
    expect(fetchSpy).not.toHaveBeenCalled();
  });
});
