/* @vitest-environment jsdom */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render } from "@testing-library/react";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import HealthStatusPanel from "./HealthStatusPanel";

const mockHealthCheckComponent = vi.fn((_props: { fetchAllModelIds: () => Promise<string[]> }) => null);
vi.mock("@/components/model_dashboard/HealthCheckComponent", () => ({
  default: (props: { fetchAllModelIds: () => Promise<string[]> }) => {
    mockHealthCheckComponent(props);
    return null;
  },
}));

const deployments = Array.from({ length: 120 }, (_, index) => ({
  model_name: "gpt-4",
  litellm_params: { model: "openai/gpt-4" },
  model_info: { id: `deployment-id-${index}` },
}));

const modelListReply = (url: string) => {
  const params = new URL(url, "http://localhost").searchParams;
  const [page, size] = [Number(params.get("page")), Number(params.get("size"))];
  const body = {
    data: deployments.slice((page - 1) * size, page * size),
    total_count: deployments.length,
    current_page: page,
    total_pages: Math.ceil(deployments.length / size),
    size,
  };
  return new Response(JSON.stringify(body), { status: 200 });
};

const stubFullListDelay = (delayMs: number) =>
  vi.stubGlobal("fetch", (url: string, { signal }: RequestInit = {}) => {
    if (!url.includes("size=1000")) return Promise.resolve(modelListReply(url));
    return new Promise((resolve, reject) => {
      signal?.addEventListener("abort", () => reject(signal.reason));
      setTimeout(() => resolve(modelListReply(url)), delayMs);
    });
  });

vi.mock("@/app/(dashboard)/hooks/models/useModelCostMap", () => ({ useModelCostMap: () => ({ data: {} }) }));
vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({ useTeams: () => ({ data: [] }) }));
vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "123", userId: "admin", userRole: "Admin" }),
}));

const NuqsWrapper = withNuqsTestingAdapter();
const wrapper = ({ children }: { children: ReactNode }) => (
  <QueryClientProvider client={new QueryClient()}>
    <NuqsWrapper>{children}</NuqsWrapper>
  </QueryClientProvider>
);

describe("HealthStatusPanel", () => {
  beforeEach(() => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => {
      const controller = new AbortController();
      setTimeout(() => controller.abort(new Error("timed out")), ms);
      return controller.signal;
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  const listAllModelIds = async (afterMs: number) => {
    render(<HealthStatusPanel />, { wrapper });
    const listing = mockHealthCheckComponent.mock.lastCall?.[0].fetchAllModelIds();
    const outcome = Promise.resolve(listing).catch((error: Error) => error.message);
    await vi.advanceTimersByTimeAsync(afterMs);
    return outcome;
  };

  it("lists the deployment id of every model on the proxy, even when the full list takes 30 seconds", async () => {
    stubFullListDelay(30_000);

    expect(await listAllModelIds(30_000)).toEqual(deployments.map((deployment) => deployment.model_info.id));
  });

  it("cancels a full list request that does not answer", async () => {
    stubFullListDelay(600_000);

    expect(await listAllModelIds(120_000)).toBe("timed out");
  });
});
