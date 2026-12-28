/* @vitest-environment jsdom */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, waitFor } from "@testing-library/react";
import { withNuqsTestingAdapter } from "nuqs/adapters/testing";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import HealthStatusPanel from "./HealthStatusPanel";

const mockHealthCheckComponent = vi.fn((_props: { all_models_on_proxy?: string[] }) => null);
vi.mock("@/components/model_dashboard/HealthCheckComponent", () => ({
  default: (props: { all_models_on_proxy?: string[] }) => {
    mockHealthCheckComponent(props);
    return null;
  },
}));

const deployments = Array.from({ length: 120 }, (_, index) => ({
  model_name: "gpt-4",
  litellm_params: { model: "openai/gpt-4" },
  model_info: { id: `deployment-id-${index}` },
}));

vi.mock("@/components/networking", () => ({
  modelInfoCall: async (...args: [string, string, string, number, number]) => {
    const [page, size] = args.slice(3) as [number, number];
    return {
      data: deployments.slice((page - 1) * size, page * size),
      total_count: deployments.length,
      current_page: page,
      total_pages: Math.ceil(deployments.length / size),
      size,
    };
  },
}));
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
  it("passes the deployment id of every model on the proxy, not only the current page", async () => {
    render(<HealthStatusPanel />, { wrapper });

    await waitFor(() =>
      expect(mockHealthCheckComponent.mock.lastCall?.[0].all_models_on_proxy).toEqual(
        deployments.map((deployment) => deployment.model_info.id),
      ),
    );
  });
});
