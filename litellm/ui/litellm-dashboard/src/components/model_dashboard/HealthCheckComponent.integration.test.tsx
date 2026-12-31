/* @vitest-environment jsdom */
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { PaginationState } from "@tanstack/react-table";
import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { toast } from "@/lib/toast";
import HealthCheckComponent from "./HealthCheckComponent";

const mockIndividualModelHealthCheckCall = vi.fn();
const mockLatestHealthChecksCall = vi.fn();

vi.mock("@/contexts/ControlPlaneContext", () => ({ useControlPlane: vi.fn(() => null) }));

vi.mock("@/lib/toast", () => ({ toast: { error: vi.fn() } }));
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
        pageModelIds={modelData.data.map(({ model_info }) => model_info.id)}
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

    describe("with models on other pages", () => {
      const otherIds = Array.from({ length: 25 }, (_, index) => `id-${index}`);
      const everyId = [...bothIds, ...otherIds];
      const props = { modelData: twoModels, allModelsOnProxy: everyId, rowCount: 120 };
      const healthy = { healthy_count: 1, unhealthy_count: 0 };

      const holdHealthChecks = () => {
        const answers: Record<string, () => void> = {};
        mockIndividualModelHealthCheckCall.mockImplementation(
          (_token, modelId) => new Promise((resolve) => (answers[modelId] = () => resolve(healthy))),
        );
        return answers;
      };
      const checkedIds = () => mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId);
      const runButton = () => screen.getByTestId("run-health-checks");
      const rowButtons = () => screen.getAllByTestId("run-health-check-btn");
      const goToNextPage = () => userEvent.setup().click(screen.getByTestId("pagination-next"));
      const leaveAndReturn = async (view: Awaited<ReturnType<typeof renderHealthCheck>>, queryClient: QueryClient) => {
        view.unmount();
        await renderHealthCheck(props, queryClient);
      };

      it("checks every model once, starting with the page on screen, with at most 10 checks open", async () => {
        const answers = holdHealthChecks();
        await renderHealthCheck(props);

        await userEvent.setup().click(runButton());
        await waitFor(() => expect(checkedIds()).toEqual(everyId.slice(0, 10)));

        for (const [index, modelId] of everyId.entries()) {
          await act(async () => answers[modelId]());
          expect(checkedIds()).toEqual(everyId.slice(0, index + 11));
        }
        await waitFor(() => expect(runButton()).toBeEnabled());
      });

      it("starts every check on the page at once, and others only while fewer than 10 are open", async () => {
        const answers = holdHealthChecks();
        const pageIds = Array.from({ length: 12 }, (_, index) => `page-${index}`);
        const data = pageIds.map((id) => makeModel(id, id));
        await renderHealthCheck({ ...props, modelData: { data }, allModelsOnProxy: [...pageIds, ...otherIds] });

        await userEvent.setup().click(runButton());
        await waitFor(() => expect(checkedIds()).toEqual(pageIds));

        await act(async () => pageIds.slice(0, 2).forEach((modelId) => answers[modelId]()));
        expect(checkedIds()).toEqual(pageIds);

        await act(async () => answers["page-2"]());
        expect(checkedIds()).toEqual([...pageIds, "id-0"]);
      });

      it("checks each model once when the page and the list repeat one and the list misses one on the page", async () => {
        const fetchAllModelIds = async () => ["id-alpha", "id-0", "id-0", "id-1"];
        const modelData = { data: ["id-alpha", "id-alpha", "id-beta"].map((id) => makeModel(id)) };
        await renderHealthCheck({ ...props, modelData, fetchAllModelIds });

        await userEvent.setup().click(runButton());

        await waitFor(() => expect(checkedIds()).toEqual([...bothIds, "id-0", "id-1"]));
      });

      it("checks the page on screen while the model list is loading, and blocks a second full run there", async () => {
        await renderHealthCheck({ ...props, fetchAllModelIds: () => new Promise<string[]>(() => {}) });

        await userEvent.setup().click(runButton());

        expect(checkedIds()).toEqual(bothIds);
        expect(await screen.findAllByText("healthy")).toHaveLength(2);
        expect(runButton()).toBeDisabled();
      });

      it("checks the page on screen and shows an error when the model list fails while offline", async () => {
        onlineManager.setOnline(false);
        try {
          await renderHealthCheck({ ...props, fetchAllModelIds: () => Promise.reject(new Error("offline")) });

          await userEvent.setup().click(runButton());

          await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1));
          expect(checkedIds()).toEqual(bothIds);
          await waitFor(() => expect(runButton()).toBeEnabled());
        } finally {
          onlineManager.setOnline(true);
        }
      });

      it("checks every model when clicked before the table has loaded", async () => {
        await renderHealthCheck({ ...props, modelData: { data: [] }, rowCount: 0 });

        await userEvent.setup().click(runButton());

        await waitFor(() => expect(checkedIds()).toEqual(everyId));
      });

      it.each([
        ["every selected model", 120, "datatable-select-all"],
        ["every model when they all fit on the page", 25, null],
      ])("starts %s at once, without the model list", async (_name, rowCount, selectAll) => {
        holdHealthChecks();
        const fetchAllModelIds = vi.fn(async () => []);
        const modelData = { data: otherIds.map((id) => makeModel(id)) };
        const pageProps = { ...props, modelData, fetchAllModelIds, rowCount };
        await renderHealthCheck(pageProps);

        if (selectAll) await userEvent.setup().click(screen.getByTestId(selectAll));
        expect(runButton()).toHaveTextContent(selectAll ? "Run Selected Checks" : "Run All Checks");
        await userEvent.setup().click(runButton());

        expect(checkedIds().sort()).toEqual([...otherIds].sort());
        expect(fetchAllModelIds).not.toHaveBeenCalled();
      });

      it("blocks a second full run on the same page, but not a selected run, until the last check answers", async () => {
        const answers = holdHealthChecks();
        await renderHealthCheck(props);
        await userEvent.setup().click(runButton());
        for (const modelId of everyId.slice(0, -1)) await act(async () => answers[modelId]());
        expect(checkedIds()).toEqual(everyId);
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });
        expect(runButton()).toBeDisabled();
        await userEvent.setup().click(screen.getByTestId("datatable-select-row-id-alpha"));
        expect(runButton()).toBeEnabled();
        await userEvent.setup().click(screen.getByTestId("datatable-select-row-id-alpha"));
        expect(runButton()).toBeDisabled();

        await act(async () => answers["id-24"]());

        await waitFor(() => expect(runButton()).toBeEnabled());
      });

      it.each(["changing the page", "leaving the tab", "a table reload"])(
        "frees every button after %s, and a new full run replaces the old one",
        async (navigation) => {
          const answers = holdHealthChecks();
          const queryClient = new QueryClient();
          const view = await renderHealthCheck(props, queryClient);
          await userEvent.setup().click(runButton());
          await waitFor(() => expect(checkedIds()).toHaveLength(10));
          expect(runButton()).toBeDisabled();
          rowButtons().forEach((button) => expect(button).toBeDisabled());

          if (navigation === "changing the page") await goToNextPage();
          if (navigation === "leaving the tab") {
            view.unmount();
            await renderHealthCheck(props, queryClient);
          }
          if (navigation === "a table reload") {
            await act(async () => view.rerender(<Harness {...props} modelData={{ data: [...twoModels.data] }} />));
          }
          await waitFor(() => expect(runButton()).toBeEnabled());
          rowButtons().forEach((button) => expect(button).toBeEnabled());

          const oldAnswers = { ...answers };
          mockIndividualModelHealthCheckCall.mockClear();
          await userEvent.setup().click(runButton());
          await waitFor(() => expect(checkedIds()).toHaveLength(10));
          await act(async () => Object.values(oldAnswers).forEach((answer) => answer()));
          expect(checkedIds()).toEqual(everyId.slice(0, 10));
          expect(runButton()).toBeDisabled();

          for (const modelId of everyId) await act(async () => answers[modelId]());
          expect(checkedIds()).toEqual(everyId);
          await waitFor(() => expect(runButton()).toBeEnabled());
        },
      );

      it("keeps the old full run going when the model list of the new one fails", async () => {
        const answers = holdHealthChecks();
        const fetchAllModelIds = vi.fn(async () => everyId);
        await renderHealthCheck({ ...props, fetchAllModelIds });
        await userEvent.setup().click(runButton());
        await waitFor(() => expect(checkedIds()).toHaveLength(10));
        await goToNextPage();
        fetchAllModelIds.mockRejectedValueOnce(new Error("down"));
        const oldAnswers = { ...answers };
        await userEvent.setup().click(runButton());
        await waitFor(() => expect(toast.error).toHaveBeenCalledTimes(1));

        await act(async () => Object.values(oldAnswers).forEach((answer) => answer()));
        for (const modelId of everyId.slice(10)) await act(async () => answers[modelId]());

        expect(new Set(checkedIds())).toEqual(new Set(everyId));
      });

      it("shows no error when the model list of a replaced full run fails", async () => {
        let failFirstList = () => {};
        const firstList = new Promise<string[]>((_, reject) => (failFirstList = () => reject(new Error("down"))));
        const fetchAllModelIds = vi.fn(async () => everyId).mockReturnValueOnce(firstList);
        await renderHealthCheck({ ...props, fetchAllModelIds });
        await userEvent.setup().click(runButton());
        await goToNextPage();
        await userEvent.setup().click(runButton());
        await waitFor(() => expect(new Set(checkedIds())).toEqual(new Set(everyId)));

        await act(async () => failFirstList());

        expect(toast.error).not.toHaveBeenCalled();
      });

      it("starts no more checks for a replaced full run when its model list arrives late", async () => {
        let finishFirstList = () => {};
        const firstList = new Promise<string[]>((resolve) => (finishFirstList = () => resolve(everyId)));
        const fetchAllModelIds = vi.fn(async () => everyId).mockReturnValueOnce(firstList);
        holdHealthChecks();
        await renderHealthCheck({ ...props, fetchAllModelIds });
        await userEvent.setup().click(runButton());
        await goToNextPage();
        mockIndividualModelHealthCheckCall.mockClear();
        await userEvent.setup().click(runButton());
        await waitFor(() => expect(checkedIds()).toHaveLength(10));

        await act(async () => finishFirstList());
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(checkedIds()).toEqual(everyId.slice(0, 10));
      });

      it("keeps blocking a second full run when stored results requested before it arrive", async () => {
        let finishLoading = () => {};
        mockLatestHealthChecksCall.mockImplementationOnce(
          () => new Promise((resolve) => (finishLoading = () => resolve({ latest_health_checks: {} }))),
        );
        holdHealthChecks();
        await renderHealthCheck(props);
        await userEvent.setup().click(runButton());

        await act(async () => finishLoading());
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });

        rowButtons().forEach((button) => expect(button).toBeDisabled());
        expect(runButton()).toBeDisabled();
      });

      it.each([
        ["Run All Checks", "run-health-checks", everyId.slice(0, 10)],
        ["a row button", "run-health-check-btn", ["id-alpha"]],
      ])("starts the checks once when %s is clicked twice at once", async (_name, testId, expected) => {
        holdHealthChecks();
        await renderHealthCheck(props);
        const [button] = screen.getAllByTestId(testId);

        await act(async () => {
          button.click();
          button.click();
        });

        await waitFor(() => expect(checkedIds()).toEqual(expected));
      });

      it("still checks every model when the page changes during a full run", async () => {
        const answers = holdHealthChecks();
        await renderHealthCheck(props);
        await userEvent.setup().click(runButton());
        await goToNextPage();

        for (const modelId of everyId) await act(async () => answers[modelId]());

        expect(checkedIds()).toEqual(everyId);
      });

      it("keeps a row check running when the full run finishes the rest of its page", async () => {
        const answers = holdHealthChecks();
        await renderHealthCheck(props);
        await userEvent.setup().click(runButton());
        await act(async () => answers["id-beta"]());
        await goToNextPage();
        await userEvent.setup().click(rowButtons()[1]);
        expect(rowButtons()[1]).toBeDisabled();
        const stored = { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-beta": stored } });
        mockLatestHealthChecksCall.mockClear();

        await act(async () => answers["id-alpha"]());

        await waitFor(() => expect(mockLatestHealthChecksCall).toHaveBeenCalled());
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });
        expect(rowButtons()[1]).toBeDisabled();
      });

      it("shows the stored results of the page once its checks end, while other pages are still checked", async () => {
        const answers = holdHealthChecks();
        await renderHealthCheck(props);
        await userEvent.setup().click(runButton());
        const stored = { status: "unhealthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": stored } });

        await act(async () => bothIds.forEach((modelId) => answers[modelId]()));

        expect(await screen.findByText("unhealthy")).toBeInTheDocument();
        expect(runButton()).toBeDisabled();
      });

      it("shows the stored result of a model from another page once the whole run ends", async () => {
        const answers = holdHealthChecks();
        const alphaPage = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"], rowCount: 2 };
        const betaPage = { modelData: { data: [makeModel("id-beta")] }, allModelsOnProxy: ["id-beta"], rowCount: 2 };
        const firstPage = { ...alphaPage, fetchAllModelIds: async () => bothIds };
        const view = await renderHealthCheck(firstPage);
        await userEvent.setup().click(runButton());
        await act(async () => answers["id-alpha"]());
        await act(async () => view.rerender(<Harness {...betaPage} />));
        const stored = { status: "unhealthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-beta": stored } });

        await act(async () => answers["id-beta"]());

        expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      });

      it("keeps a result that arrives while older stored results load, and shows those of other rows", async () => {
        const answers = holdHealthChecks();
        const firstPage = { ...props, modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: bothIds };
        const secondPage = { ...props, modelData: { data: [makeModel("id-beta"), makeModel("id-gamma")] } };
        const view = await renderHealthCheck(firstPage);
        await userEvent.setup().click(runButton());
        const stored = { status: "unhealthy", checked_at: "2099-01-15T10:00:00Z", error_message: null };
        let finishLoading = () => {};
        const loading = new Promise((resolve) => {
          finishLoading = () => resolve({ latest_health_checks: { "id-beta": stored, "id-gamma": stored } });
        });
        mockLatestHealthChecksCall.mockReturnValueOnce(loading);
        await act(async () => view.rerender(<Harness {...secondPage} />));
        await act(async () => answers["id-beta"]());
        expect(await screen.findByText("healthy")).toBeInTheDocument();
        mockLatestHealthChecksCall.mockReturnValue(new Promise(() => {}));

        await act(async () => finishLoading());

        expect(await screen.findAllByText("unhealthy")).toHaveLength(1);
        expect(screen.getByText("healthy")).toBeInTheDocument();
      });

      it("does not load stored results for the other pages of a replaced run", async () => {
        const answers = holdHealthChecks();
        const alphaPage = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"], rowCount: 2 };
        const betaPage = { modelData: { data: [makeModel("id-beta")] }, allModelsOnProxy: ["id-beta"], rowCount: 2 };
        const fetchAllModelIds = async () => bothIds;
        const view = await renderHealthCheck({ ...alphaPage, fetchAllModelIds });
        await userEvent.setup().click(runButton());
        const oldAnswers = { ...answers };
        await goToNextPage();
        await act(async () => view.rerender(<Harness {...betaPage} fetchAllModelIds={fetchAllModelIds} />));
        await userEvent.setup().click(runButton());
        const older = { status: "unhealthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-beta": older } });

        await act(async () => bothIds.forEach((modelId) => oldAnswers[modelId]()));
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(checkedIds()).toHaveLength(4);
        expect(screen.queryByText("unhealthy")).not.toBeInTheDocument();
      });

      it("frees every button after leaving the tab during a run, also when the stored results never load", async () => {
        holdHealthChecks();
        const queryClient = new QueryClient();
        const view = await renderHealthCheck(props, queryClient);
        await userEvent.setup().click(runButton());
        mockLatestHealthChecksCall.mockReturnValue(new Promise(() => {}));

        await leaveAndReturn(view, queryClient);

        expect(runButton()).toBeEnabled();
        rowButtons().forEach((button) => expect(button).toBeEnabled());
      });

      it("shows results that arrive after leaving the tab, also when they are not stored", async () => {
        const answers = holdHealthChecks();
        const queryClient = new QueryClient();
        const view = await renderHealthCheck(props, queryClient);
        await userEvent.setup().click(runButton());
        await waitFor(() => expect(checkedIds()).toHaveLength(10));
        view.unmount();
        await act(async () => answers["id-alpha"]());

        await renderHealthCheck(props, queryClient);
        expect(screen.getAllByText("healthy")).toHaveLength(1);
        rowButtons().forEach((button) => expect(button).toBeEnabled());

        await act(async () => answers["id-beta"]());
        await waitFor(() => expect(screen.getAllByText("healthy")).toHaveLength(2));
      });

      it.each(["row", "selected"])(
        "checks the model of a hung %s check again after changing the page",
        async (check) => {
          const answers = holdHealthChecks();
          await renderHealthCheck({ ...props, allModelsOnProxy: bothIds });
          if (check === "selected") await userEvent.setup().click(screen.getByTestId("datatable-select-row-id-alpha"));
          await userEvent.setup().click(check === "selected" ? runButton() : rowButtons()[0]);
          expect(rowButtons()[0]).toBeDisabled();
          const answerHungCheck = answers["id-alpha"];

          await goToNextPage();
          await userEvent.setup().click(runButton());
          await waitFor(() => expect(checkedIds()).toEqual(["id-alpha", ...bothIds]));

          await act(async () => answerHungCheck());
          expect(await screen.findByText("healthy")).toBeInTheDocument();
        },
      );

      it("keeps finished results that were not stored when the page changes", async () => {
        await renderHealthCheck(props);
        await userEvent.setup().click(rowButtons()[0]);
        expect(await screen.findByText("healthy")).toBeInTheDocument();

        await goToNextPage();

        expect(screen.getByText("healthy")).toBeInTheDocument();
      });
    });

    it("prefers stored results over shown ones, and keeps the rest, when the table reloads", async () => {
      const stored = { status: "unhealthy", checked_at: "2024-01-15T10:00:00Z", error_message: "down" };
      const view = await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 });
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      await waitFor(() => expect(screen.getAllByText("healthy")).toHaveLength(2));
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": stored } });

      const modelData = { data: [...twoModels.data] };
      await act(async () => view.rerender(<Harness modelData={modelData} allModelsOnProxy={bothIds} rowCount={2} />));

      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      expect(screen.getAllByText("healthy")).toHaveLength(1);
    });

    it("shows the stored results of the last table reload when an earlier one is still loading", async () => {
      const storedAs = (status: string) => ({ latest_health_checks: { "id-alpha": { status } } });
      const finish: (() => void)[] = [];
      const props = { allModelsOnProxy: bothIds, rowCount: 2 };
      const view = await renderHealthCheck({ ...props, modelData: twoModels });
      for (const status of ["unhealthy", "healthy"]) {
        mockLatestHealthChecksCall.mockReturnValueOnce(
          new Promise((resolve) => finish.push(() => resolve(storedAs(status)))),
        );
        await act(async () => view.rerender(<Harness {...props} modelData={{ data: [...twoModels.data] }} />));
      }

      for (const finishLoading of finish) await act(async () => finishLoading());

      expect(await screen.findByText("healthy")).toBeInTheDocument();
      expect(screen.queryByText("unhealthy")).not.toBeInTheDocument();
    });

    it("frees the row of a hung check when the table reloads", async () => {
      mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
      const props = { allModelsOnProxy: bothIds, rowCount: 2 };
      const view = await renderHealthCheck({ ...props, modelData: twoModels });
      await userEvent.setup().click(screen.getAllByTestId("run-health-check-btn")[0]);
      expect(screen.getAllByTestId("run-health-check-btn")[0]).toBeDisabled();

      await act(async () => view.rerender(<Harness {...props} modelData={{ data: [...twoModels.data] }} />));

      await waitFor(() => expect(screen.getAllByTestId("run-health-check-btn")[0]).toBeEnabled());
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
