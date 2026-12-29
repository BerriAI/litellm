/* @vitest-environment jsdom */
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { PaginationState } from "@tanstack/react-table";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import HealthCheckComponent from "./HealthCheckComponent";

const mockIndividualModelHealthCheckCall = vi.fn();
const mockLatestHealthChecksCall = vi.fn();

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));

vi.mock("../networking", () => ({
  individualModelHealthCheckCall: (...args: unknown[]) => mockIndividualModelHealthCheckCall(...args),
  latestHealthChecksCall: (...args: unknown[]) => mockLatestHealthChecksCall(...args),
}));

const getDisplayModelName = (model: { model_name?: string }) => model.model_name ?? "";

const makeModel = (id: string, name = "gpt-4") => ({
  model_name: name,
  model_info: { id },
  litellm_model_name: name,
});

interface HarnessProps {
  modelData: { data: ReturnType<typeof makeModel>[] };
  allModelsOnProxy: string[];
  fetchAllModelIds?: () => Promise<string[]>;
  rowCount?: number;
  onPageIndexChange?: (pageIndex: number) => void;
}

/** Holds pagination state so page changes exercise the real controlled wiring. */
function Harness({
  modelData,
  allModelsOnProxy,
  fetchAllModelIds = async () => allModelsOnProxy,
  rowCount = 1,
  onPageIndexChange,
}: HarnessProps) {
  const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize: 50 });

  return (
    <>
      <span data-testid="page-index">{pagination.pageIndex}</span>
      <HealthCheckComponent
        accessToken="token"
        modelData={modelData}
        fetchAllModelIds={fetchAllModelIds}
        getDisplayModelName={getDisplayModelName}
        pagination={pagination}
        onPaginationChange={(updater) => {
          setPagination((previous) => {
            const next = typeof updater === "function" ? updater(previous) : updater;
            onPageIndexChange?.(next.pageIndex);
            return next;
          });
        }}
        rowCount={rowCount}
      />
    </>
  );
}

const renderHealthCheck = async (props: HarnessProps, queryClient = new QueryClient()) => {
  const view = await act(async () =>
    render(<Harness {...props} />, {
      wrapper: ({ children }) => <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>,
    }),
  );
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
  return view;
};

const numericDateTime: Intl.DateTimeFormatOptions = {
  year: "numeric",
  month: "numeric",
  day: "numeric",
  hour: "numeric",
  minute: "numeric",
  second: "numeric",
};
const germanDateTime = new Intl.DateTimeFormat("de-DE", numericDateTime);

const germanLocaleString = function (this: Date): string {
  return germanDateTime.format(this);
};

const rowIds = (): string[] =>
  screen
    .getAllByRole("row")
    .slice(1)
    .map((row) => row.querySelector('[data-testid^="datatable-select-row-"]'))
    .filter((node): node is Element => node !== null)
    .map((node) => (node.getAttribute("data-testid") ?? "").replace("datatable-select-row-", ""));

describe("HealthCheckComponent", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(useControlPlane).mockReturnValue(null);
    mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: {} });
    mockIndividualModelHealthCheckCall.mockResolvedValue({
      healthy_count: 1,
      unhealthy_count: 0,
      healthy_endpoints: [],
      unhealthy_endpoints: [],
    });
  });

  it("should render the health check section", async () => {
    await renderHealthCheck({ modelData: { data: [makeModel("deployment-1")] }, allModelsOnProxy: ["deployment-1"] });

    expect(screen.getByText("Model Health Status")).toBeInTheDocument();
    expect(
      screen.getByText("Run health checks on individual models to verify they are working correctly"),
    ).toBeInTheDocument();
  });

  it("keeps row health checks visible but disabled in control-plane mode", async () => {
    vi.mocked(useControlPlane).mockReturnValue({} as NonNullable<ReturnType<typeof useControlPlane>>);
    await renderHealthCheck({ modelData: { data: [makeModel("deployment-1")] }, allModelsOnProxy: ["deployment-1"] });

    const rowButton = screen.getByTestId("run-health-check-btn");
    expect(rowButton).toBeDisabled();
    await userEvent.click(rowButton);
    expect(mockIndividualModelHealthCheckCall).not.toHaveBeenCalled();
  });

  it("should call individualModelHealthCheckCall with model id when run health check is triggered", async () => {
    await renderHealthCheck({
      modelData: { data: [makeModel("deployment-abc-123")] },
      allModelsOnProxy: ["deployment-abc-123"],
    });

    const runButtons = screen.getAllByTestId("run-health-check-btn");
    expect(runButtons.length).toBeGreaterThanOrEqual(1);

    await act(async () => {
      runButtons[0].click();
    });
    await act(async () => {
      await new Promise((r) => setTimeout(r, 50));
    });

    expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledWith("token", "deployment-abc-123");
    expect(mockIndividualModelHealthCheckCall).not.toHaveBeenCalledWith("token", "gpt-4");
  });

  it("should page through results with the shared pagination footer", async () => {
    const onPageIndexChange = vi.fn();
    await renderHealthCheck({
      modelData: { data: [makeModel("deployment-1")] },
      allModelsOnProxy: ["deployment-1"],
      rowCount: 75,
      onPageIndexChange,
    });

    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-50 of 75");

    const user = userEvent.setup();
    await user.click(screen.getByTestId("pagination-next"));

    expect(onPageIndexChange).toHaveBeenCalledWith(1);
    expect(screen.getByTestId("page-index")).toHaveTextContent("1");
  });

  describe("row selection drives the bulk run", () => {
    const twoModels = { data: [makeModel("id-alpha", "alpha"), makeModel("id-beta", "beta")] };
    const bothIds = ["id-alpha", "id-beta"];

    it("runs only the selected models and labels the button accordingly", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      const user = userEvent.setup();

      expect(screen.getByTestId("run-health-checks")).toHaveTextContent("Run All Checks");

      await user.click(screen.getByTestId("datatable-select-row-id-beta"));
      expect(screen.getByTestId("run-health-checks")).toHaveTextContent("Run Selected Checks");

      await act(async () => {
        screen.getByTestId("run-health-checks").click();
      });
      await act(async () => {
        await new Promise((r) => setTimeout(r, 50));
      });

      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledWith("token", "id-beta");
      expect(mockIndividualModelHealthCheckCall).not.toHaveBeenCalledWith("token", "id-alpha");
    });

    it("runs every model on the proxy when nothing is selected", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });

      await act(async () => {
        screen.getByTestId("run-health-checks").click();
      });
      await act(async () => {
        await new Promise((r) => setTimeout(r, 50));
      });

      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledWith("token", "id-alpha");
      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledWith("token", "id-beta");
    });

    describe("with more models than the concurrency limit", () => {
      const manyIds = Array.from({ length: 25 }, (_, index) => `id-${index}`);
      const manyModels = { data: manyIds.map((id) => makeModel(id)) };

      const holdHealthChecks = () => {
        const pending: (() => void)[] = [];
        mockIndividualModelHealthCheckCall.mockImplementation(
          () => new Promise((resolve) => pending.push(() => resolve({ healthy_count: 1, unhealthy_count: 0 }))),
        );
        return pending;
      };

      const checkedIds = () => mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId);

      it("checks models on other pages too, at most 10 at a time", async () => {
        const pending = holdHealthChecks();
        await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: manyIds, rowCount: 25 });
        const user = userEvent.setup();

        await user.click(screen.getByTestId("run-health-checks"));
        expect(checkedIds()).toHaveLength(10);

        await act(async () => pending[0]());
        expect(checkedIds()).toHaveLength(11);

        for (let index = 1; index < manyIds.length; index += 1) {
          await act(async () => pending[index]());
        }
        expect(checkedIds()).toEqual(manyIds);
        await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeEnabled());
      });

      it("starts every selected check at once", async () => {
        holdHealthChecks();
        await renderHealthCheck({ modelData: manyModels, allModelsOnProxy: [...manyIds, "id-other"], rowCount: 26 });
        const user = userEvent.setup();

        await user.click(screen.getByTestId("datatable-select-all"));
        await user.click(screen.getByTestId("run-health-checks"));

        expect(checkedIds().sort()).toEqual([...manyIds].sort());
      });

      it("keeps showing the run, and blocks a second one, after changing the page", async () => {
        holdHealthChecks();
        await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: [...bothIds, ...manyIds], rowCount: 120 });
        const user = userEvent.setup();

        await user.click(screen.getByTestId("run-health-checks"));
        await user.click(screen.getByTestId("pagination-next"));

        expect(screen.getByTestId("run-health-checks")).toBeDisabled();
        screen.getAllByTestId("run-health-check-btn").forEach((button) => expect(button).toBeDisabled());
      });

      it("keeps showing the run, and blocks a second one, after leaving the tab and coming back", async () => {
        const pending = holdHealthChecks();
        const queryClient = new QueryClient();
        const props = { modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 };
        const firstVisit = await renderHealthCheck(props, queryClient);
        const user = userEvent.setup();
        await user.click(screen.getByTestId("run-health-checks"));
        firstVisit.unmount();

        const stored = { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({
          latest_health_checks: { "id-alpha": stored, "id-beta": stored },
        });
        await renderHealthCheck(props, queryClient);
        expect(screen.getByTestId("run-health-checks")).toBeDisabled();

        await act(async () => pending.forEach((finish) => finish()));
        await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeEnabled());
        expect(screen.getAllByText("healthy")).toHaveLength(2);
      });

      it("blocks a second run while the model list is loading, even after leaving the tab", async () => {
        const fetchAllModelIds = vi.fn(() => new Promise<string[]>(() => {}));
        const queryClient = new QueryClient();
        const props = { modelData: twoModels, allModelsOnProxy: bothIds, fetchAllModelIds, rowCount: 2 };
        const firstVisit = await renderHealthCheck(props, queryClient);
        await userEvent.setup().click(screen.getByTestId("run-health-checks"));
        expect(screen.getByTestId("run-health-checks")).toBeDisabled();
        screen.getAllByTestId("run-health-check-btn").forEach((button) => expect(button).toBeDisabled());
        firstVisit.unmount();

        await renderHealthCheck(props, queryClient);
        expect(screen.getByTestId("run-health-checks")).toBeDisabled();
      });
    });

    it.each([
      ["the full run button", "run-health-checks", 2],
      ["a row button", "run-health-check-btn", 1],
    ])("checks each model once when %s is clicked twice at once", async (_name, testId, expectedChecks) => {
      mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      const [button] = screen.getAllByTestId(testId);

      await act(async () => {
        fireEvent.click(button);
        fireEvent.click(button);
      });

      await waitFor(() => expect(screen.getAllByTestId(testId)[0]).toBeDisabled());
      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledTimes(expectedChecks);
    });

    it("checks each selected model once when the run button is clicked twice at once", async () => {
      mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      await userEvent.setup().click(screen.getByTestId("datatable-select-row-id-beta"));

      await act(async () => {
        fireEvent.click(screen.getByTestId("run-health-checks"));
        fireEvent.click(screen.getByTestId("run-health-checks"));
      });

      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledTimes(1);
    });

    it("lets the model list request fail while the browser is offline instead of waiting", async () => {
      const fetchAllModelIds = vi.fn().mockRejectedValue(new Error("offline"));
      const props = { modelData: twoModels, allModelsOnProxy: bothIds, fetchAllModelIds, rowCount: 2 };
      await renderHealthCheck(props);
      onlineManager.setOnline(false);

      try {
        await userEvent.setup().click(screen.getByTestId("run-health-checks"));
        expect(fetchAllModelIds).toHaveBeenCalledTimes(1);
        await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeEnabled());
      } finally {
        onlineManager.setOnline(true);
      }
    });

    it("can be run again after the model list fails to load", async () => {
      const fetchAllModelIds = vi.fn().mockRejectedValueOnce(new Error("down")).mockResolvedValue(bothIds);
      const props = { modelData: twoModels, allModelsOnProxy: bothIds, fetchAllModelIds, rowCount: 2 };
      await renderHealthCheck(props);
      const user = userEvent.setup();

      await user.click(screen.getByTestId("run-health-checks"));
      expect(mockIndividualModelHealthCheckCall).not.toHaveBeenCalled();

      await user.click(screen.getByTestId("run-health-checks"));
      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledTimes(2);
    });

    const failure = { status: "unhealthy", checked_at: "2999-01-15T10:00:00Z", error_message: "down" };

    it("keeps a result that arrives while the stored results are loading", async () => {
      let finishLoading = () => {};
      mockLatestHealthChecksCall.mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finishLoading = () => resolve({ latest_health_checks: { "id-alpha": failure, "id-beta": failure } });
          }),
      );
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: ["id-alpha"], rowCount: 2 });
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      expect(await screen.findByText("healthy")).toBeInTheDocument();

      finishLoading();

      expect(await screen.findAllByText("unhealthy")).toHaveLength(1);
      expect(screen.getByText("healthy")).toBeInTheDocument();
    });

    const storedHealthy = { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };

    it.each([
      ["keeps a finished check over the older stored one it replaced", storedHealthy, "unhealthy"],
      ["shows a stored result from a later check", { ...storedHealthy, checked_at: "2024-01-15T10:05:00Z" }, "healthy"],
    ])("%s when the table reloads", async (_name, storedOnReload, shown) => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("network down"));
      const firstVisit = await renderHealthCheck(props, queryClient);
      const user = userEvent.setup();
      await user.click(screen.getByTestId("run-health-check-btn"));
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      await user.click(screen.getByTestId("run-health-check-btn"));
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      expect(mockIndividualModelHealthCheckCall).toHaveBeenCalledTimes(2);
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedOnReload } });
      await renderHealthCheck(props, queryClient);

      expect(await screen.findByText(shown)).toBeInTheDocument();
    });

    it("keeps the known results when the stored ones fail to load again", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      mockLatestHealthChecksCall.mockResolvedValueOnce({ latest_health_checks: { "id-alpha": storedHealthy } });
      const firstVisit = await renderHealthCheck(props, queryClient);
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockRejectedValueOnce(new Error("network down"));
      await renderHealthCheck(props, queryClient);

      expect(screen.getByText("healthy")).toBeInTheDocument();
    });

    it.each([
      ["in order", [0, 1]],
      ["out of order", [1, 0]],
    ])("shows the newest stored results when two reloads finish %s", async (_order, finishOrder) => {
      const queryClient = new QueryClient();
      const props = { modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 };
      const finishLoads: (() => void)[] = [];
      const responses = [
        { "id-alpha": storedHealthy, "id-beta": storedHealthy },
        { "id-alpha": failure, "id-beta": storedHealthy },
      ];
      mockLatestHealthChecksCall.mockImplementation(
        () =>
          new Promise((resolve) => {
            const response = { latest_health_checks: responses[finishLoads.length] };
            finishLoads.push(() => resolve(response));
          }),
      );
      const firstVisit = await renderHealthCheck(props, queryClient);
      firstVisit.unmount();
      await renderHealthCheck(props, queryClient);

      for (const index of finishOrder) {
        finishLoads[index]();
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });
      }

      expect(screen.getAllByText("unhealthy")).toHaveLength(1);
      expect(screen.getAllByText("healthy")).toHaveLength(1);
    });

    it.each([
      ["a row check", "run-health-check-btn"],
      ["a full run", "run-health-checks"],
    ])(
      "keeps a newly started check, and its result, over the check that the refresh after %s returns",
      async (_name, firstTrigger) => {
        const queryClient = new QueryClient();
        const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
        const firstVisit = await renderHealthCheck(props, queryClient);
        const user = userEvent.setup();
        let finishRefresh = () => {};
        mockLatestHealthChecksCall.mockImplementationOnce(
          () =>
            new Promise((resolve) => {
              finishRefresh = () => resolve({ latest_health_checks: { "id-alpha": storedHealthy } });
            }),
        );
        await user.click(screen.getByTestId(firstTrigger));
        expect(await screen.findByText("healthy")).toBeInTheDocument();

        let failCheck = () => {};
        mockIndividualModelHealthCheckCall.mockReturnValue(
          new Promise((_resolve, reject) => {
            failCheck = () => reject(new Error("network down"));
          }),
        );
        await user.click(screen.getByTestId("run-health-check-btn"));
        await act(async () => {
          finishRefresh();
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(screen.getByTestId("run-health-check-btn")).toBeDisabled();

        failCheck();
        expect(await screen.findByText("unhealthy")).toBeInTheDocument();
        firstVisit.unmount();
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
        await renderHealthCheck(props, queryClient);

        expect(screen.getByText("unhealthy")).toBeInTheDocument();
      },
    );

    it("keeps a failed check when the refresh after a full run returns the older stored one", async () => {
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("network down"));
      await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });

      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      await waitFor(() => expect(mockLatestHealthChecksCall).toHaveBeenCalledTimes(2));
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });

      expect(screen.getByText("unhealthy")).toBeInTheDocument();
    });

    it("keeps a failed check of a model on another page over its older stored one", async () => {
      const queryClient = new QueryClient();
      const props = { allModelsOnProxy: bothIds, rowCount: 2 };
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-beta": storedHealthy } });
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("network down"));
      const firstPage = await renderHealthCheck(
        { ...props, modelData: { data: [makeModel("id-alpha")] } },
        queryClient,
      );
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeEnabled());
      firstPage.unmount();

      await renderHealthCheck({ ...props, modelData: { data: [makeModel("id-beta")] } }, queryClient);

      expect(screen.getByText("unhealthy")).toBeInTheDocument();
    });

    it("keeps a passed row check when the refresh after it returns the older stored one", async () => {
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: { "id-alpha": { ...failure, checked_at: "2024-01-15T10:00:00Z" } },
      });
      await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });

      await userEvent.setup().click(screen.getByTestId("run-health-check-btn"));
      await waitFor(() => expect(mockLatestHealthChecksCall).toHaveBeenCalledTimes(2));
      await act(async () => {
        await new Promise((r) => setTimeout(r, 20));
      });

      expect(screen.getByText("healthy")).toBeInTheDocument();
    });

    it("shows a stored result after a check that started before the first history load found nothing", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      let finishLoad = () => {};
      mockLatestHealthChecksCall.mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            finishLoad = () => resolve({ latest_health_checks: {} });
          }),
      );
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      await act(async () => finishLoad());
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": failure } });
      await renderHealthCheck(props, queryClient);

      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
    });

    it("keeps a failed check after reloads that return older stored results in any order", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      const evenOlder = { ...storedHealthy, checked_at: "2024-01-15T09:00:00Z" };
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("network down"));
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-check-btn"));
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": evenOlder } });
      const secondVisit = await renderHealthCheck(props, queryClient);
      secondVisit.unmount();
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      await renderHealthCheck(props, queryClient);

      expect(screen.getByText("unhealthy")).toBeInTheDocument();
    });

    it("shows the failure of a check over a stored result that was seen while it was still running", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      let failCheck = () => {};
      mockIndividualModelHealthCheckCall.mockReturnValue(
        new Promise((_resolve, reject) => {
          failCheck = () => reject(new Error("network down"));
        }),
      );
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-check-btn"));
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      const secondVisit = await renderHealthCheck(props, queryClient);
      failCheck();
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      secondVisit.unmount();
      await renderHealthCheck(props, queryClient);

      expect(screen.getByText("unhealthy")).toBeInTheDocument();
    });

    it("keeps results across reloads until one is stored", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      firstVisit.unmount();

      const secondVisit = await renderHealthCheck(props, queryClient);
      expect(screen.getByText("healthy")).toBeInTheDocument();
      secondVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": failure } });
      await renderHealthCheck(props, queryClient);

      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
    });

    it("treats a full page selection as running everything", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      const user = userEvent.setup();

      await user.click(screen.getByTestId("datatable-select-all"));

      expect(screen.getByTestId("run-health-checks")).toHaveTextContent("Run All Checks");
    });

    it("clears the selection from the Clear Selection button", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      const user = userEvent.setup();

      expect(screen.queryByTestId("clear-health-selection")).not.toBeInTheDocument();

      await user.click(screen.getByTestId("datatable-select-row-id-alpha"));
      await user.click(screen.getByTestId("clear-health-selection"));

      expect(screen.getByTestId("datatable-select-row-id-alpha")).not.toBeChecked();
      expect(screen.getByTestId("run-health-checks")).toHaveTextContent("Run All Checks");
    });

    // The pager swaps the underlying rows, so a carried-over selection would target
    // models that are no longer on screen.
    it("wipes the selection when the page changes", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 120 });
      const user = userEvent.setup();

      await user.click(screen.getByTestId("datatable-select-row-id-alpha"));
      expect(screen.getByTestId("clear-health-selection")).toBeInTheDocument();

      await user.click(screen.getByTestId("pagination-next"));

      expect(screen.queryByTestId("clear-health-selection")).not.toBeInTheDocument();
      expect(screen.getByTestId("datatable-select-row-id-alpha")).not.toBeChecked();
    });
  });

  describe("latest_health_checks keyed by model id", () => {
    it("should show status from latest_health_checks when keys match model ids", async () => {
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: {
          "id-alpha": { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null },
          "id-beta": { status: "unhealthy", checked_at: "2024-01-15T10:05:00Z", error_message: "Connection failed" },
        },
      });

      await renderHealthCheck({
        modelData: { data: [makeModel("id-alpha"), makeModel("id-beta")] },
        allModelsOnProxy: ["id-alpha", "id-beta"],
        rowCount: 2,
      });

      expect(mockLatestHealthChecksCall).toHaveBeenCalledWith("token");
      expect(screen.getAllByText("healthy").length).toBeGreaterThanOrEqual(1);
      expect(screen.getAllByText("unhealthy").length).toBeGreaterThanOrEqual(1);
    });

    it("should skip latest_health_checks entries whose key is not a known model id", async () => {
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: {
          "current-model-id": { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null },
          "deleted-or-unknown-id": { status: "unhealthy", checked_at: "2024-01-15T10:05:00Z", error_message: "Stale" },
        },
      });

      await renderHealthCheck({
        modelData: { data: [makeModel("current-model-id")] },
        allModelsOnProxy: ["current-model-id"],
      });

      expect(screen.getByText("healthy")).toBeInTheDocument();
      expect(screen.queryByText("unhealthy")).not.toBeInTheDocument();
    });

    it("should not apply status when latest_health_checks key is model name not model id", async () => {
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: {
          "gpt-4": { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null },
        },
      });

      await renderHealthCheck({
        modelData: { data: [makeModel("model-id-123")] },
        allModelsOnProxy: ["model-id-123"],
      });

      expect(screen.queryByText("healthy")).not.toBeInTheDocument();
      expect(screen.getByText("none")).toBeInTheDocument();
    });

    it("does not count a failed stored check as the last success", async () => {
      const checkedAt = "2024-01-15T10:05:00Z";
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: {
          "id-alpha": { status: "unhealthy", checked_at: checkedAt, error_message: "Connection failed" },
        },
      });

      await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });

      expect(screen.getAllByText(new Date(checkedAt).toLocaleString())).toHaveLength(1);
    });
  });

  describe("check times on a German-locale browser", () => {
    const twoModels = { data: [makeModel("id-alpha", "alpha"), makeModel("id-beta", "beta")] };
    const bothIds = ["id-alpha", "id-beta"];
    const isoLikeLocaleString = vi.mocked(Date.prototype.toLocaleString).getMockImplementation();

    beforeEach(() => {
      vi.mocked(Date.prototype.toLocaleString).mockImplementation(germanLocaleString);
    });

    afterEach(() => {
      vi.useRealTimers();
      if (isoLikeLocaleString) {
        vi.mocked(Date.prototype.toLocaleString).mockImplementation(isoLikeLocaleString);
      }
    });

    it("sorts stored checks most-recent-first and shows them in the browser's format", async () => {
      const march = "2024-03-02T10:00:00Z";
      const june = "2024-06-01T10:00:00Z";
      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: {
          "id-alpha": { status: "healthy", checked_at: march, error_message: null },
          "id-beta": { status: "healthy", checked_at: june, error_message: null },
        },
      });
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      const user = userEvent.setup();

      expect(await screen.findAllByText(germanLocaleString.call(new Date(june)))).toHaveLength(2);

      await user.click(screen.getByTestId("sort-header-last_check"));

      expect(rowIds()).toEqual(["id-beta", "id-alpha"]);
    });

    const runBetaAlone = {
      "a single-model check": async (user: ReturnType<typeof userEvent.setup>) => {
        await user.click(screen.getAllByTestId("run-health-check-btn")[1]);
      },
      "a bulk run of the selected model": async (user: ReturnType<typeof userEvent.setup>) => {
        await user.click(screen.getByTestId("datatable-select-row-id-beta"));
        await user.click(screen.getByTestId("run-health-checks"));
      },
    };

    describe.each(Object.entries(runBetaAlone))("after %s", (_trigger, runCheck) => {
      it.each([
        ["succeeds", () => mockIndividualModelHealthCheckCall.mockResolvedValue({ unhealthy_count: 0 })],
        ["fails", () => mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("upstream down"))],
      ])("that %s, sorts the fresh check above an older stored one", async (_outcome, arrangeCheck) => {
        const now = new Date("2026-01-20T12:00:00Z");
        vi.useFakeTimers({ toFake: ["Date"] });
        vi.setSystemTime(now);
        arrangeCheck();
        mockLatestHealthChecksCall.mockResolvedValue({
          latest_health_checks: {
            "id-alpha": { status: "healthy", checked_at: "2024-06-01T10:00:00Z", error_message: null },
          },
        });
        await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
        const user = userEvent.setup();

        await runCheck(user);
        expect((await screen.findAllByText(germanLocaleString.call(now))).length).toBeGreaterThan(0);

        await user.click(screen.getByTestId("sort-header-last_check"));

        expect(rowIds()).toEqual(["id-beta", "id-alpha"]);
      });
    });
  });
});
