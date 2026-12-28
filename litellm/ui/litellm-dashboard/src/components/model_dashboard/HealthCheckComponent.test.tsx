/* @vitest-environment jsdom */
import { useControlPlane } from "@/contexts/ControlPlaneContext";
import type { PaginationState } from "@tanstack/react-table";
import { act, render, screen } from "@testing-library/react";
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
  rowCount?: number;
  onPageIndexChange?: (pageIndex: number) => void;
}

/** Holds pagination state so page changes exercise the real controlled wiring. */
function Harness({ modelData, allModelsOnProxy, rowCount = 1, onPageIndexChange }: HarnessProps) {
  const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize: 50 });

  return (
    <>
      <span data-testid="page-index">{pagination.pageIndex}</span>
      <HealthCheckComponent
        accessToken="token"
        modelData={modelData}
        all_models_on_proxy={allModelsOnProxy}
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

const renderHealthCheck = async (props: HarnessProps) => {
  await act(async () => {
    render(<Harness {...props} />);
  });
  await act(async () => {
    await new Promise((r) => setTimeout(r, 0));
  });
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
    render(
      <Harness modelData={{ data: [makeModel("deployment-abc-123")] }} allModelsOnProxy={["deployment-abc-123"]} />,
    );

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
        expect(screen.getByTestId("run-health-checks")).toBeEnabled();
      });

      it("starts every selected check at once", async () => {
        holdHealthChecks();
        await renderHealthCheck({ modelData: manyModels, allModelsOnProxy: [...manyIds, "id-other"], rowCount: 26 });
        const user = userEvent.setup();

        await user.click(screen.getByTestId("datatable-select-all"));
        await user.click(screen.getByTestId("run-health-checks"));

        expect(checkedIds().sort()).toEqual([...manyIds].sort());
      });

      it("does not allow a second run after changing the page mid-run", async () => {
        holdHealthChecks();
        await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: manyIds, rowCount: 120 });
        const user = userEvent.setup();

        await user.click(screen.getByTestId("run-health-checks"));
        await user.click(screen.getByTestId("pagination-next"));

        expect(screen.getByTestId("run-health-checks")).toBeDisabled();
      });
    });

    it("cannot run all checks until the proxy's models are known", async () => {
      await renderHealthCheck({ modelData: twoModels, allModelsOnProxy: [], rowCount: 2 });
      const user = userEvent.setup();

      expect(screen.getByTestId("run-health-checks")).toBeDisabled();

      await user.click(screen.getByTestId("datatable-select-row-id-beta"));
      expect(screen.getByTestId("run-health-checks")).toBeEnabled();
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
