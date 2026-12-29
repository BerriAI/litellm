/* @vitest-environment jsdom */
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import { onlineManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { PaginationState } from "@tanstack/react-table";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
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

      it.each([
        ["every model is loaded, without waiting for the model list", 25, () => new Promise<string[]>(() => {})],
        ["the model list fails to load", 120, () => Promise.reject(new Error("down"))],
      ])("checks every model on the page at once when %s", async (_name, rowCount, fetchAllModelIds) => {
        holdHealthChecks();
        const props = { modelData: manyModels, allModelsOnProxy: manyIds, fetchAllModelIds, rowCount };
        await renderHealthCheck(props);

        await userEvent.setup().click(screen.getByTestId("run-health-checks"));

        await waitFor(() => expect(checkedIds()).toEqual(manyIds));
      });

      it("keeps the limit of 10 when a model on the page is already being checked", async () => {
        holdHealthChecks();
        await renderHealthCheck({ modelData: manyModels, allModelsOnProxy: [...manyIds, "id-other"], rowCount: 26 });
        const user = userEvent.setup();

        await user.click(screen.getAllByTestId("run-health-check-btn")[0]);
        await user.click(screen.getByTestId("run-health-checks"));

        await waitFor(() => expect(checkedIds()).toEqual(manyIds.slice(0, 11)));
      });

      it("checks every model when clicked before the table has loaded", async () => {
        await renderHealthCheck({ modelData: { data: [] }, allModelsOnProxy: manyIds, rowCount: 0 });

        await userEvent.setup().click(screen.getByTestId("run-health-checks"));

        await waitFor(() => expect(checkedIds()).toEqual(manyIds));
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
        const props = { modelData: twoModels, allModelsOnProxy: bothIds, fetchAllModelIds, rowCount: 3 };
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
      const props = { modelData: twoModels, allModelsOnProxy: bothIds, fetchAllModelIds, rowCount: 3 };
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

    it("can run a selected model while a check on another page is still running", async () => {
      const queryClient = new QueryClient();
      const props = { allModelsOnProxy: bothIds, rowCount: 2 };
      const user = userEvent.setup();
      mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
      const firstPage = await renderHealthCheck(
        { ...props, modelData: { data: [makeModel("id-alpha")] } },
        queryClient,
      );
      await user.click(screen.getByTestId("datatable-select-row-id-alpha"));
      await user.click(screen.getByTestId("run-health-checks"));
      await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeDisabled());
      firstPage.unmount();

      await renderHealthCheck({ ...props, modelData: { data: [makeModel("id-beta")] } }, queryClient);
      await user.click(screen.getByTestId("datatable-select-row-id-beta"));
      await user.click(screen.getByTestId("run-health-checks"));

      expect(mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId)).toEqual([
        "id-alpha",
        "id-beta",
      ]);
    });

    it.each([
      [
        "row",
        async () => {
          fireEvent.click(screen.getByTestId("run-health-check-btn"));
        },
      ],
      [
        "selected",
        async () => {
          fireEvent.click(screen.getByTestId("datatable-select-row-id-alpha"));
          fireEvent.click(screen.getByTestId("run-health-checks"));
        },
      ],
    ])(
      "can run all from another page during a %s check, without checking that model twice",
      async (_name, runAlpha) => {
        const queryClient = new QueryClient();
        const props = { allModelsOnProxy: [...bothIds, "id-gamma"], rowCount: 3 };
        mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
        const firstPage = await renderHealthCheck(
          { ...props, modelData: { data: [makeModel("id-alpha")] } },
          queryClient,
        );
        await act(runAlpha);
        firstPage.unmount();

        await renderHealthCheck({ ...props, modelData: { data: [makeModel("id-beta")] } }, queryClient);
        await userEvent.setup().click(screen.getByTestId("run-health-checks"));

        const checkedIds = () => mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId);
        await waitFor(() => expect(checkedIds()).toEqual(["id-alpha", "id-beta", "id-gamma"]));
        expect(screen.getByTestId("run-health-checks")).toBeDisabled();
      },
    );

    describe("with a hung check", () => {
      const props = { modelData: twoModels, allModelsOnProxy: [...bothIds, "id-gamma"], rowCount: 120 };
      const checkedIds = () => mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId);
      const alphaButton = () => screen.getAllByTestId("run-health-check-btn")[0];

      const startHungCheck = async (check: string, hang = () => new Promise(() => {})) => {
        const queryClient = new QueryClient();
        mockIndividualModelHealthCheckCall.mockImplementation(hang);
        const view = await renderHealthCheck(props, queryClient);
        if (check === "selected") fireEvent.click(screen.getByTestId("datatable-select-row-id-alpha"));
        const trigger = check === "selected" ? screen.getByTestId("run-health-checks") : alphaButton();
        await act(async () => {
          fireEvent.click(trigger);
        });
        await waitFor(() => expect(alphaButton()).toBeDisabled());
        return { view, queryClient };
      };

      const comeBack = async (
        navigation: string,
        { view, queryClient }: Awaited<ReturnType<typeof startHungCheck>>,
      ) => {
        if (navigation === "leaving the tab") {
          view.unmount();
          await renderHealthCheck(props, queryClient);
          return;
        }
        await userEvent.setup().click(screen.getByTestId("pagination-next"));
        await userEvent.setup().click(screen.getByTestId("pagination-prev"));
      };

      it.each([
        ["row", "changing the page"],
        ["selected", "changing the page"],
        ["row", "leaving the tab"],
        ["selected", "leaving the tab"],
      ])("can run the row and a selection again when a %s check hangs after %s", async (check, navigation) => {
        await comeBack(navigation, await startHungCheck(check));
        const user = userEvent.setup();

        await waitFor(() => expect(alphaButton()).toBeEnabled());
        await user.click(screen.getByTestId("datatable-select-all"));
        await user.click(screen.getByTestId("run-health-checks"));
        expect(checkedIds()).toEqual(["id-alpha", ...bothIds]);
        await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeDisabled());
        expect(alphaButton()).toBeDisabled();
      });

      it("shows the last known result again after coming back", async () => {
        const stored = { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": stored } });
        const hungCheck = await startHungCheck("row");
        expect(screen.queryByText("healthy")).not.toBeInTheDocument();

        await comeBack("leaving the tab", hungCheck);

        expect(await screen.findByText("healthy")).toBeInTheDocument();
      });

      it.each(["row", "selected"])("ignores the late answer of a hung %s check that was run again", async (check) => {
        let failHungCheck = () => {};
        let finishSecondCheck = () => {};
        const hungCheck = await startHungCheck(
          check,
          () => new Promise((_, reject) => (failHungCheck = () => reject(new Error("late")))),
        );
        await comeBack("leaving the tab", hungCheck);
        mockIndividualModelHealthCheckCall.mockImplementation(
          () => new Promise((resolve) => (finishSecondCheck = () => resolve({ healthy_count: 1, unhealthy_count: 0 }))),
        );
        await userEvent.setup().click(alphaButton());

        await act(async () => failHungCheck());
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });
        expect(alphaButton()).toBeDisabled();

        await act(async () => finishSecondCheck());
        expect(await screen.findByText("healthy")).toBeInTheDocument();
      });

      it("sorts a running check ahead of an unknown result, whatever its last result was", async () => {
        const stored = (status: string) => ({ status, checked_at: "2024-01-15T10:00:00Z", error_message: null });
        mockLatestHealthChecksCall.mockResolvedValue({
          latest_health_checks: { "id-alpha": stored("unhealthy"), "id-beta": stored("unknown") },
        });
        await startHungCheck("row");

        await userEvent.setup().click(screen.getByRole("button", { name: /Health Status/ }));

        await waitFor(() => expect(rowIds()).toEqual(["id-alpha", "id-beta"]));
      });

      it("shows a newer stored result after coming back, and still tracks the hung check", async () => {
        const stored = (status: string, time: string) => ({
          latest_health_checks: { "id-alpha": { status, checked_at: `2024-01-15T${time}Z`, error_message: null } },
        });
        mockLatestHealthChecksCall.mockResolvedValue(stored("unhealthy", "10:00:00"));
        const hungCheck = await startHungCheck("row");
        mockLatestHealthChecksCall.mockResolvedValue(stored("healthy", "11:00:00"));

        await comeBack("leaving the tab", hungCheck);
        expect(await screen.findByText("healthy")).toBeInTheDocument();

        await userEvent.setup().click(screen.getByTestId("run-health-checks"));
        await waitFor(() => expect(checkedIds()).toEqual(["id-alpha", "id-beta", "id-gamma"]));
      });

      it.each(["row", "selected"])("does not load the stored failure of a replaced %s check", async (check) => {
        let answerHungCheck = () => {};
        const answer = { healthy_count: 0, unhealthy_count: 1, unhealthy_endpoints: [{ error: "late" }] };
        const hang = () => new Promise((resolve) => (answerHungCheck = () => resolve(answer)));
        await comeBack("leaving the tab", await startHungCheck(check, hang));
        mockIndividualModelHealthCheckCall.mockResolvedValue({ healthy_count: 1, unhealthy_count: 0 });
        await userEvent.setup().click(alphaButton());
        expect(await screen.findByText("healthy")).toBeInTheDocument();

        const lateFailure = { status: "unhealthy", checked_at: "2999-01-15T10:00:00Z", error_message: "late" };
        mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": lateFailure } });
        await act(async () => {
          answerHungCheck();
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(screen.getByText("healthy")).toBeInTheDocument();
      });

      it("does not check the model again in a full run after coming back", async () => {
        await comeBack("leaving the tab", await startHungCheck("row"));

        await userEvent.setup().click(screen.getByTestId("run-health-checks"));

        await waitFor(() => expect(checkedIds()).toEqual(["id-alpha", "id-beta", "id-gamma"]));
      });

      it("keeps the row blocked when the table data refreshes without leaving the page", async () => {
        const { view } = await startHungCheck("row");

        await act(async () => view.rerender(<Harness {...props} modelData={{ data: [...twoModels.data] }} />));
        await act(async () => {
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(alphaButton()).toBeDisabled();
      });
    });

    it.each(["first", "second"])(
      "shows the stored results when two loads overlap and the %s one fails",
      async (failing) => {
        const queryClient = new QueryClient();
        const modelData = () => ({ data: [makeModel("id-alpha")] });
        const props = { allModelsOnProxy: ["id-alpha"] };
        const replies: { fail: () => void; succeed: () => void }[] = [];
        mockLatestHealthChecksCall.mockImplementation(
          () =>
            new Promise((resolve, reject) =>
              replies.push({
                fail: () => reject(new Error("down")),
                succeed: () => resolve({ latest_health_checks: { "id-alpha": storedHealthy } }),
              }),
            ),
        );
        const view = await renderHealthCheck({ ...props, modelData: modelData() }, queryClient);
        await new Promise((r) => setTimeout(r, 5));
        await act(async () => view.rerender(<Harness {...props} modelData={modelData()} />));
        const [failed, succeeded] = failing === "first" ? replies : [...replies].reverse();

        await act(async () => failed.fail());
        await act(async () => succeeded.succeed());

        expect(await screen.findByText("healthy")).toBeInTheDocument();
      },
    );

    it.each([
      ["row check", "run-health-check-btn", true],
      ["row check that is not saved", "run-health-check-btn", false],
      ["full run", "run-health-checks", true],
      ["full run that is not saved", "run-health-checks", false],
    ])(
      "keeps the result of a %s when stored results requested before it arrive later",
      async (_name, trigger, isSaved) => {
        let finishLoading = () => {};
        const stored = (status: string, time: string) => ({
          latest_health_checks: { "id-alpha": { status, checked_at: `2024-01-15T${time}Z`, error_message: null } },
        });
        mockLatestHealthChecksCall
          .mockImplementationOnce(
            () => new Promise((resolve) => (finishLoading = () => resolve(stored("unhealthy", "10:00:00")))),
          )
          .mockResolvedValue(isSaved ? stored("healthy", "11:00:00") : { latest_health_checks: {} });
        await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });
        await new Promise((r) => setTimeout(r, 5));
        await userEvent.setup().click(screen.getByTestId(trigger));
        await waitFor(() => expect(mockLatestHealthChecksCall).toHaveBeenCalledTimes(2));
        expect(await screen.findByText("healthy")).toBeInTheDocument();

        await act(async () => {
          finishLoading();
          await new Promise((r) => setTimeout(r, 20));
        });

        expect(screen.getByText("healthy")).toBeInTheDocument();
      },
    );

    it.each([
      ["the first load of stored results", "table refresh", 0],
      ["the first load of stored results", "tab return", 0],
      ["the load after a finished check", "tab return", 1],
    ])("ignores %s when it arrives after a newer one from a %s", async (_name, trigger, heldLoad) => {
      const queryClient = new QueryClient();
      const modelData = () => ({ data: [makeModel("id-alpha")] });
      const props = { allModelsOnProxy: ["id-alpha"] };
      let finishHeldLoad = () => {};
      const held = new Promise((resolve) => {
        finishHeldLoad = () => resolve({ latest_health_checks: { "id-alpha": failure } });
      });
      const newest = { latest_health_checks: { "id-alpha": storedHealthy } };
      const replies = heldLoad === 0 ? [held] : [{ latest_health_checks: {} }, held];
      replies.forEach((reply) => mockLatestHealthChecksCall.mockImplementationOnce(async () => reply));
      mockLatestHealthChecksCall.mockResolvedValue(newest);
      const view = await renderHealthCheck({ ...props, modelData: modelData() }, queryClient);
      if (heldLoad === 1) await userEvent.setup().click(screen.getByTestId("run-health-check-btn"));
      await waitFor(() => expect(mockLatestHealthChecksCall).toHaveBeenCalledTimes(replies.length));
      await new Promise((r) => setTimeout(r, 5));

      if (trigger === "table refresh") {
        await act(async () => view.rerender(<Harness {...props} modelData={modelData()} />));
      } else {
        view.unmount();
        await renderHealthCheck({ ...props, modelData: modelData() }, queryClient);
      }
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      await act(async () => {
        finishHeldLoad();
        await new Promise((r) => setTimeout(r, 20));
      });

      expect(screen.getByText("healthy")).toBeInTheDocument();
    });

    it("loads the saved result at the end of a full run for a model whose page was opened before the save", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: twoModels, allModelsOnProxy: bothIds, rowCount: 2 };
      let finishBeta = () => {};
      mockIndividualModelHealthCheckCall.mockImplementation((_token, modelId) =>
        modelId === "id-alpha"
          ? Promise.resolve({ healthy_count: 1, unhealthy_count: 0 })
          : new Promise((resolve) => (finishBeta = () => resolve({ healthy_count: 1, unhealthy_count: 0 }))),
      );
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-checks"));
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      await new Promise((r) => setTimeout(r, 5));
      firstVisit.unmount();
      const oldFailure = { ...failure, checked_at: "2024-01-14T10:00:00Z" };
      mockLatestHealthChecksCall.mockResolvedValueOnce({ latest_health_checks: { "id-alpha": oldFailure } });
      await renderHealthCheck(props, queryClient);
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();

      mockLatestHealthChecksCall.mockResolvedValue({
        latest_health_checks: { "id-alpha": storedHealthy, "id-beta": storedHealthy },
      });
      await act(async () => finishBeta());

      await waitFor(() => expect(screen.getAllByText("healthy")).toHaveLength(2));
    });

    it("shows a newer stored result when the server clock is ahead of the browser", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      const aheadHealthy = { ...storedHealthy, checked_at: "2999-01-15T09:00:00Z" };
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": aheadHealthy } });
      const firstVisit = await renderHealthCheck(props, queryClient);
      expect(await screen.findByText("healthy")).toBeInTheDocument();
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": failure } });
      await renderHealthCheck(props, queryClient);

      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
    });

    it("checks the loaded page when the model list fails, and every model on the next run", async () => {
      const allIds = [...bothIds, "id-other-page"];
      const fetchAllModelIds = vi.fn().mockRejectedValueOnce(new Error("down")).mockResolvedValue(allIds);
      const props = { modelData: twoModels, allModelsOnProxy: allIds, fetchAllModelIds, rowCount: 3 };
      await renderHealthCheck(props);
      const user = userEvent.setup();

      await user.click(screen.getByTestId("run-health-checks"));
      const checkedIds = () => mockIndividualModelHealthCheckCall.mock.calls.map(([, modelId]) => modelId);
      await waitFor(() => expect(screen.getByTestId("run-health-checks")).toBeEnabled());
      expect(checkedIds()).toEqual(bothIds);
      expect(toast.error).toHaveBeenCalledWith("Health check failed");

      await user.click(screen.getByTestId("run-health-checks"));
      await waitFor(() => expect(checkedIds()).toEqual([...bothIds, ...allIds]));
    });

    const failure = { status: "unhealthy", checked_at: "2999-01-15T10:00:00Z", error_message: "down" };

    const storedHealthy = { status: "healthy", checked_at: "2024-01-15T10:00:00Z", error_message: null };

    it("shows the stored result after a run when background health checks have no cached reply", async () => {
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("503: no cached background result"));
      await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });
      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });

      await userEvent.setup().click(screen.getByTestId("run-health-checks"));

      expect(await screen.findByText("healthy")).toBeInTheDocument();
    });

    it("shows the stored result of a finished check when the table reloads", async () => {
      const queryClient = new QueryClient();
      const props = { modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] };
      mockIndividualModelHealthCheckCall.mockRejectedValue(new Error("no cached result"));
      const firstVisit = await renderHealthCheck(props, queryClient);
      await userEvent.setup().click(screen.getByTestId("run-health-check-btn"));
      expect(await screen.findByText("unhealthy")).toBeInTheDocument();
      firstVisit.unmount();

      mockLatestHealthChecksCall.mockResolvedValue({ latest_health_checks: { "id-alpha": storedHealthy } });
      await renderHealthCheck(props, queryClient);

      expect(await screen.findByText("healthy")).toBeInTheDocument();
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
      ["a row check", "run-health-check-btn"],
      ["a full run", "run-health-checks"],
    ])("keeps a newly started check running when the refresh after %s arrives", async (_name, firstTrigger) => {
      await renderHealthCheck({ modelData: { data: [makeModel("id-alpha")] }, allModelsOnProxy: ["id-alpha"] });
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

      mockIndividualModelHealthCheckCall.mockReturnValue(new Promise(() => {}));
      await user.click(screen.getByTestId("run-health-check-btn"));
      await act(async () => {
        finishRefresh();
        await new Promise((r) => setTimeout(r, 20));
      });

      expect(screen.getByTestId("run-health-check-btn")).toBeDisabled();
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
