import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { toast } from "@/lib/toast";
import {
  cancelModelCostMapReload,
  getModelCostMapReloadStatus,
  getModelCostMapSource,
  reloadModelCostMap,
  scheduleModelCostMapReload,
} from "./networking";
import PriceDataReload from "./price_data_reload";

vi.mock("./networking", () => ({
  cancelModelCostMapReload: vi.fn(),
  getModelCostMapReloadStatus: vi.fn(),
  getModelCostMapSource: vi.fn(),
  reloadModelCostMap: vi.fn(),
  scheduleModelCostMapReload: vi.fn(),
}));

const unscheduledStatus = {
  scheduled: false,
  interval_hours: null,
  interval_minutes: null,
  last_run: null,
  next_run: null,
};
const scheduledStatus = {
  scheduled: true,
  interval_hours: 6,
  interval_minutes: null,
  last_run: null,
  next_run: "2026-01-21T00:00:00Z",
};
const scheduledInMinutesStatus = { ...scheduledStatus, interval_hours: 1, interval_minutes: 15 };
const statusFromAServerWithoutMinutes = {
  scheduled: true,
  interval_hours: 6,
  last_run: null,
  next_run: "2026-01-21T00:00:00Z",
};
const remoteSource = {
  source: "remote",
  url: "https://pricing.example.test/model_prices.json",
  is_env_forced: false,
  fallback_reason: null,
  loaded_at: null,
  source_revision: null,
  etag: null,
  model_count: 1234,
};
const provenance = {
  loaded_at: "2026-09-07T10:00:00Z",
  source_revision: "4273ec544726bf255ea920533e209e6022653bb4",
  etag: 'W/"eb8e9a53f4cc284b"',
};

describe("PriceDataReload", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getModelCostMapReloadStatus).mockResolvedValue(unscheduledStatus);
    vi.mocked(getModelCostMapSource).mockResolvedValue(remoteSource as never);
  });

  it("shows the pricing source and current reload status", async () => {
    render(<PriceDataReload accessToken="sk-test" />);

    expect(await screen.findByText("Pricing Data Source")).toBeInTheDocument();
    expect(screen.getByText("Remote")).toBeInTheDocument();
    expect(screen.getByText("1,234")).toBeInTheDocument();
    expect(screen.getByText("No periodic reload scheduled")).toBeInTheDocument();
  });

  it("names both variables that force the bundled cost map", async () => {
    vi.mocked(getModelCostMapSource).mockResolvedValue({
      ...remoteSource,
      source: "local",
      url: null,
      is_env_forced: true,
    } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    expect(await screen.findByText("LITELLM_LOCAL_MODEL_COST_MAP")).toBeInTheDocument();
    expect(screen.getByText("LITELLM_OFFLINE_MODE")).toBeInTheDocument();
  });

  it("shows which revision of the cost map is loaded when the source reports one", async () => {
    vi.mocked(getModelCostMapSource).mockResolvedValue({ ...remoteSource, ...provenance } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    expect(await screen.findByText("Source revision:")).toBeInTheDocument();
    expect(screen.getByText("4273ec544726")).toBeInTheDocument();
    expect(screen.getByText("ETag:")).toBeInTheDocument();
    expect(screen.getByText('W/"eb8e9a53f4cc284b"')).toBeInTheDocument();
    expect(screen.getByText("Loaded at:")).toBeInTheDocument();
    expect(screen.getByText(/worker that answered this request/)).toBeInTheDocument();
    expect(screen.getByText(/Last run time is the latest reload any worker recorded/)).toBeInTheDocument();
    expect(screen.getByText(new Date(provenance.loaded_at).toLocaleString())).toBeInTheDocument();
  });

  it("shows a malformed loaded_at as-is instead of Invalid Date", async () => {
    vi.mocked(getModelCostMapSource).mockResolvedValue({
      ...remoteSource,
      ...provenance,
      loaded_at: "yesterday-ish",
    } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    expect(await screen.findByText("Loaded at:")).toBeInTheDocument();
    expect(screen.getByText("yesterday-ish")).toBeInTheDocument();
    expect(screen.queryByText("Invalid Date")).not.toBeInTheDocument();
  });

  it("hides the provenance rows when the loaded map carries no stamp", async () => {
    render(<PriceDataReload accessToken="sk-test" />);

    expect(await screen.findByText("Pricing Data Source")).toBeInTheDocument();
    expect(screen.queryByText("Source revision:")).not.toBeInTheDocument();
    expect(screen.queryByText("ETag:")).not.toBeInTheDocument();
    expect(screen.queryByText("Loaded at:")).not.toBeInTheDocument();
    expect(screen.queryByText(/worker that answered this request/)).not.toBeInTheDocument();
  });

  it("confirms an immediate reload and refreshes dependent data", async () => {
    const user = userEvent.setup();
    const onReloadSuccess = vi.fn();
    vi.mocked(reloadModelCostMap).mockResolvedValue({ status: "success", models_count: 42 } as never);
    render(<PriceDataReload accessToken="sk-test" onReloadSuccess={onReloadSuccess} />);

    await user.click(screen.getByRole("button", { name: /Reload Price Data/ }));
    expect(screen.getByText("Hard Refresh Price Data")).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() => expect(reloadModelCostMap).toHaveBeenCalledWith("sk-test"));
    expect(onReloadSuccess).toHaveBeenCalledTimes(1);
    expect(toast.success).toHaveBeenCalledWith("Price data reloaded successfully! 42 models updated.");
  });

  it("shows the proxy's reason when a hard refresh fails", async () => {
    const user = userEvent.setup();
    const detail = "Failed to reload model cost map: ReadTimeout";
    vi.mocked(reloadModelCostMap).mockResolvedValue({ detail } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(screen.getByRole("button", { name: /Reload Price Data/ }));
    await user.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Failed to reload price data", {
        description: detail,
        durationMs: 15_000,
      }),
    );
  });

  it("shows the revision this worker loaded right after a reload it could not confirm", async () => {
    const user = userEvent.setup();
    vi.mocked(reloadModelCostMap).mockResolvedValue({ detail: "Could not confirm the save" } as never);
    render(<PriceDataReload accessToken="sk-test" />);
    expect(await screen.findByText("Pricing Data Source")).toBeInTheDocument();
    vi.mocked(getModelCostMapSource).mockResolvedValue({ ...remoteSource, ...provenance } as never);

    await user.click(screen.getByRole("button", { name: /Reload Price Data/ }));
    await user.click(screen.getByRole("button", { name: "Yes" }));

    expect(await screen.findByText("4273ec544726")).toBeInTheDocument();
  });

  it("keeps showing the schedule when the status read fails after a failed reload", async () => {
    const user = userEvent.setup();
    vi.mocked(getModelCostMapReloadStatus)
      .mockResolvedValueOnce(scheduledStatus)
      .mockRejectedValue(new Error("Failed to get model cost map reload status: ReadTimeout"));
    vi.mocked(reloadModelCostMap).mockResolvedValue({ detail: "Could not confirm the save" } as never);
    render(<PriceDataReload accessToken="sk-test" />);
    expect(await screen.findByRole("button", { name: /Cancel Periodic Reload/ })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Reload Price Data/ }));
    await user.click(screen.getByRole("button", { name: "Yes" }));

    await waitFor(() => expect(getModelCostMapReloadStatus).toHaveBeenCalledTimes(2));
    expect(screen.getByRole("button", { name: /Cancel Periodic Reload/ })).toBeInTheDocument();
    expect(screen.queryByText("No periodic reload scheduled")).not.toBeInTheDocument();
  });

  it("schedules periodic reloads using the selected interval", async () => {
    const user = userEvent.setup();
    vi.mocked(scheduleModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(screen.getByRole("button", { name: /Set Up Periodic Reload/ }));
    expect(screen.getByRole("dialog", { name: "Set Up Periodic Reload" })).toBeInTheDocument();
    const hours = screen.getByRole("spinbutton", { name: "Reload interval in hours" });
    await user.clear(hours);
    fireEvent.change(hours, { target: { value: "12" } });
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    await waitFor(() => expect(scheduleModelCostMapReload).toHaveBeenCalledWith("sk-test", 12));
    expect(toast.success).toHaveBeenCalledWith("Periodic reload scheduled for every 12 hours");
  });

  it("shows the proxy's reason when scheduling a periodic reload fails", async () => {
    const user = userEvent.setup();
    const detail = "Failed to schedule model cost map reload: ReadTimeout";
    vi.mocked(scheduleModelCostMapReload).mockResolvedValue({ detail } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(screen.getByRole("button", { name: /Set Up Periodic Reload/ }));
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Failed to schedule periodic reload", {
        description: detail,
        durationMs: 15_000,
      }),
    );
  });

  it.each(["-1", "1.5", "169"])("should reject an invalid periodic reload interval of %s hours", async (interval) => {
    const user = userEvent.setup();
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(screen.getByRole("button", { name: /Set Up Periodic Reload/ }));
    fireEvent.change(screen.getByRole("spinbutton"), { target: { value: interval } });
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    expect(scheduleModelCostMapReload).not.toHaveBeenCalled();
    expect(toast.fromError).toHaveBeenCalledWith("Hours must be a whole number between 1 and 168");
  });

  it.each([1, 168])("should schedule a periodic reload at the inclusive %s-hour boundary", async (interval) => {
    const user = userEvent.setup();
    vi.mocked(scheduleModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(screen.getByRole("button", { name: /Set Up Periodic Reload/ }));
    fireEvent.change(screen.getByRole("spinbutton"), { target: { value: String(interval) } });
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    await waitFor(() => expect(scheduleModelCostMapReload).toHaveBeenCalledWith("sk-test", interval));
  });

  it("cancels an active periodic reload", async () => {
    const user = userEvent.setup();
    vi.mocked(getModelCostMapReloadStatus).mockResolvedValue(scheduledStatus);
    vi.mocked(cancelModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(await screen.findByRole("button", { name: /Cancel Periodic Reload/ }));

    await waitFor(() => expect(cancelModelCostMapReload).toHaveBeenCalledWith("sk-test"));
    expect(toast.success).toHaveBeenCalledWith("Periodic reload cancelled successfully");
  });

  it("shows a schedule the proxy confirmed even when the status read after it fails", async () => {
    const user = userEvent.setup();
    vi.mocked(getModelCostMapReloadStatus)
      .mockResolvedValueOnce(unscheduledStatus)
      .mockRejectedValue(new Error("Failed to get model cost map reload status: ReadTimeout"));
    vi.mocked(scheduleModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(await screen.findByRole("button", { name: /Set Up Periodic Reload/ }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Reload interval in hours" }), {
      target: { value: "12" },
    });
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    await waitFor(() => expect(getModelCostMapReloadStatus).toHaveBeenCalledTimes(2));
    expect(screen.getByText("Scheduled every 12 hours")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Cancel Periodic Reload/ })).toBeInTheDocument();
  });

  it("shows no schedule after a cancel the proxy confirmed even when the status read after it fails", async () => {
    const user = userEvent.setup();
    vi.mocked(getModelCostMapReloadStatus)
      .mockResolvedValueOnce(scheduledStatus)
      .mockRejectedValue(new Error("Failed to get model cost map reload status: ReadTimeout"));
    vi.mocked(cancelModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(await screen.findByRole("button", { name: /Cancel Periodic Reload/ }));

    await waitFor(() => expect(getModelCostMapReloadStatus).toHaveBeenCalledTimes(2));
    expect(screen.getByText("No periodic reload scheduled")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Set Up Periodic Reload/ })).toBeInTheDocument();
  });

  it.each([
    { schedule: "an hours schedule", status: scheduledStatus, badge: "Scheduled every 6 hours" },
    { schedule: "a minutes schedule", status: scheduledInMinutesStatus, badge: "Scheduled every 15 minutes" },
    {
      schedule: "an hours schedule from a server without interval_minutes",
      status: statusFromAServerWithoutMinutes,
      badge: "Scheduled every 6 hours",
    },
  ])("names the unit of $schedule", async ({ status, badge }) => {
    vi.mocked(getModelCostMapReloadStatus).mockResolvedValue(status);
    render(<PriceDataReload accessToken="sk-test" />);
    expect(await screen.findByText(badge)).toBeInTheDocument();
  });

  it("shows a schedule set in hours after cancelling one in minutes when the status reads after them fail", async () => {
    const user = userEvent.setup();
    vi.mocked(getModelCostMapReloadStatus)
      .mockResolvedValueOnce(scheduledInMinutesStatus)
      .mockRejectedValue(new Error("Failed to get model cost map reload status: ReadTimeout"));
    vi.mocked(cancelModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    vi.mocked(scheduleModelCostMapReload).mockResolvedValue({ status: "success" } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(await screen.findByRole("button", { name: /Cancel Periodic Reload/ }));
    await user.click(await screen.findByRole("button", { name: /Set Up Periodic Reload/ }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Reload interval in hours" }), {
      target: { value: "12" },
    });
    await user.click(screen.getByRole("button", { name: "Schedule" }));

    await waitFor(() => expect(getModelCostMapReloadStatus).toHaveBeenCalledTimes(3));
    expect(screen.getByText("Scheduled every 12 hours")).toBeInTheDocument();
  });

  it("shows the proxy's reason when cancelling a periodic reload fails", async () => {
    const user = userEvent.setup();
    const detail = "Failed to cancel model cost map reload: ReadTimeout";
    vi.mocked(getModelCostMapReloadStatus).mockResolvedValue(scheduledStatus);
    vi.mocked(cancelModelCostMapReload).mockResolvedValue({ detail } as never);
    render(<PriceDataReload accessToken="sk-test" />);

    await user.click(await screen.findByRole("button", { name: /Cancel Periodic Reload/ }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Failed to cancel periodic reload", {
        description: detail,
        durationMs: 15_000,
      }),
    );
  });
});
