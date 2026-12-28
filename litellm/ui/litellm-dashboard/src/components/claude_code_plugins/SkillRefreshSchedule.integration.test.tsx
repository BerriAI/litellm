import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { apiClient } from "@/components/networking";
import { SkillRefreshSchedule } from "./SkillRefreshSchedule";
import { parseRefreshHours } from "./skill-refresh-schedule/schema";

vi.mock("@/components/networking", () => ({
  apiClient: { get: vi.fn(), post: vi.fn(), delete: vi.fn() },
}));

const unscheduled = { scheduled: false, interval_hours: null, last_run: null, next_run: null, last_result: null };
const scheduled = { scheduled: true, interval_hours: 12, last_run: null, next_run: null, last_result: null };

const renderSchedule = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <SkillRefreshSchedule accessToken="token" />
    </QueryClientProvider>,
  );

describe("SkillRefreshSchedule", () => {
  beforeEach(() => vi.clearAllMocks());

  it("accepts only whole hours from 1 to 168", () => {
    expect(["1", "168", " 24 "].map(parseRefreshHours)).toEqual([1, 168, 24]);
    expect(["0", "169", "1.5", "-2", "", "six"].map(parseRefreshHours)).toEqual([null, null, null, null, null, null]);
  });

  it("schedules the entered interval and then offers to cancel it", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(unscheduled);
    vi.mocked(apiClient.post).mockResolvedValue(scheduled);
    vi.mocked(apiClient.delete).mockResolvedValue(unscheduled);
    renderSchedule();

    expect(await screen.findByText("Automatic refresh is off")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Turn off" })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Refresh every (hours)"), { target: { value: "12" } });
    await userEvent.click(screen.getByRole("button", { name: "Schedule" }));

    expect(apiClient.post).toHaveBeenCalledWith("/skill-hub/refresh-schedule", {
      accessToken: "token",
      body: { interval_hours: 12 },
    });
    expect(await screen.findByText(/Refreshing every 12h/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Turn off" }));
    expect(apiClient.delete).toHaveBeenCalledWith("/skill-hub/refresh-schedule", { accessToken: "token" });
    expect(await screen.findByText("Automatic refresh is off")).toBeInTheDocument();
  });

  it("shows the saved interval in the field so Schedule does not replace it with the default", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(scheduled);
    vi.mocked(apiClient.post).mockResolvedValue(scheduled);
    renderSchedule();
    await screen.findByText(/Refreshing every 12h/);

    expect(screen.getByLabelText("Refresh every (hours)")).toHaveValue("12");
    await userEvent.click(screen.getByRole("button", { name: "Schedule" }));

    expect(apiClient.post).toHaveBeenCalledWith("/skill-hub/refresh-schedule", {
      accessToken: "token",
      body: { interval_hours: 12 },
    });
  });

  it("saves once when Schedule is clicked again right after the first click", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(unscheduled);
    vi.mocked(apiClient.post).mockResolvedValue(scheduled);
    renderSchedule();
    await screen.findByText("Automatic refresh is off");

    const schedule = screen.getByRole("button", { name: "Schedule" });
    fireEvent.click(schedule);
    fireEvent.click(schedule);

    expect(await screen.findByText(/Refreshing every 12h/)).toBeInTheDocument();
    expect(apiClient.post).toHaveBeenCalledTimes(1);
  });

  it("does not send an interval the proxy would reject", async () => {
    vi.mocked(apiClient.get).mockResolvedValue(unscheduled);
    renderSchedule();
    await screen.findByText("Automatic refresh is off");

    fireEvent.change(screen.getByLabelText("Refresh every (hours)"), { target: { value: "200" } });

    expect(screen.getByRole("button", { name: "Schedule" })).toBeDisabled();
  });

  it("lists the skills the last run could not refresh, with the reason for each", async () => {
    vi.mocked(apiClient.get).mockResolvedValue({
      ...scheduled,
      last_result: {
        refreshed: ["alpha"],
        unchanged: ["beta", "gamma"],
        skipped: [{ name: "secret-ops", reason: "Unable to download the repository" }],
      },
    });
    renderSchedule();

    expect(await screen.findByText("Last result: 1 refreshed, 2 unchanged, 1 not refreshed")).toBeInTheDocument();
    expect(screen.getByText("secret-ops: Unable to download the repository")).toBeInTheDocument();
  });
});
