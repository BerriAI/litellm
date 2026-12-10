import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { teamSpendByUserCall, type TeamUserSpendResponse } from "@/components/networking";
import { shouldRetry } from "@/contexts/ReactQueryProvider";
import { ApiError } from "@/lib/http/client";

import TeamUserSpendCard from "./TeamUserSpendCard";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  teamSpendByUserCall: vi.fn(),
}));

const renderCard = (client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } })) => {
  return render(
    <QueryClientProvider client={client}>
      <TeamUserSpendCard
        accessToken="sk-test"
        startTime={new Date("2026-09-01T00:00:00Z")}
        endTime={new Date("2026-09-30T00:00:00Z")}
        teamIds={["team-alpha"]}
      />
    </QueryClientProvider>,
  );
};

const rootPolicyClient = () =>
  new QueryClient({ defaultOptions: { queries: { retry: shouldRetry, retryDelay: 0, gcTime: 0 } } });

const timeoutError = new ApiError("Spend per user took longer than 30s. Pick a shorter date range", 503, null);

const aliceSpend: TeamUserSpendResponse = {
  start_date: "2026-09-01",
  end_date: "2026-09-30",
  results: [
    {
      team_id: "team-alpha",
      team_alias: "Team Alpha",
      user_id: "alice",
      user_email: "alice@example.com",
      user_alias: null,
      spend: 0.5,
      prompt_tokens: 10,
      completion_tokens: 5,
      total_tokens: 15,
      api_requests: 3,
      successful_requests: 2,
      failed_requests: 1,
    },
  ],
};

const emptySpend: TeamUserSpendResponse = { ...aliceSpend, results: [] };

const renderCardWhoseRefreshFailed = async (cached: TeamUserSpendResponse, cachedText: string) => {
  const client = rootPolicyClient();
  vi.mocked(teamSpendByUserCall).mockResolvedValueOnce(cached).mockRejectedValueOnce(timeoutError);
  renderCard(client);
  await screen.findByText(cachedText);
  await client.refetchQueries();
  return client;
};

describe("TeamUserSpendCard", () => {
  beforeEach(() => {
    vi.mocked(teamSpendByUserCall).mockReset();
  });

  it("shows the server's error instead of an empty table when the request fails", async () => {
    const timeoutMessage = "Spend per user took longer than 30s. Pick a shorter date range or fewer teams";
    vi.mocked(teamSpendByUserCall).mockRejectedValueOnce(new Error(timeoutMessage));

    renderCard();

    expect(await screen.findByText(timeoutMessage)).toBeInTheDocument();
    expect(screen.queryByText("No user spend in this range")).not.toBeInTheDocument();
  });

  it("sends the request once when the server times out, under the dashboard's root retry policy", async () => {
    const timeoutMessage = "Spend per user took longer than 30s. Pick a shorter date range";
    vi.mocked(teamSpendByUserCall).mockRejectedValue(new ApiError(timeoutMessage, 503, null));

    renderCard(new QueryClient({ defaultOptions: { queries: { retry: shouldRetry, retryDelay: 0, gcTime: 0 } } }));

    expect(await screen.findByText(timeoutMessage)).toBeInTheDocument();
    expect(teamSpendByUserCall).toHaveBeenCalledTimes(1);
  });

  it("recovers from a failed read with one click on Retry", async () => {
    const user = userEvent.setup();
    vi.mocked(teamSpendByUserCall).mockRejectedValueOnce(timeoutError).mockResolvedValueOnce(aliceSpend);

    renderCard(rootPolicyClient());

    expect(await screen.findByText(timeoutError.message)).toBeInTheDocument();
    expect(teamSpendByUserCall).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByText("alice@example.com")).toBeInTheDocument();
    expect(teamSpendByUserCall).toHaveBeenCalledTimes(2);
  });

  it("shows loading instead of the error while a retry runs after a refresh of an empty result failed", async () => {
    const user = userEvent.setup();
    const retried = Promise.withResolvers<TeamUserSpendResponse>();
    await renderCardWhoseRefreshFailed(emptySpend, "No user spend in this range");
    vi.mocked(teamSpendByUserCall).mockReturnValue(retried.promise);

    expect(await screen.findByText(timeoutError.message)).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry" }));

    expect(await screen.findByText("Loading…")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();
    expect(screen.queryByText(timeoutError.message)).not.toBeInTheDocument();
    expect(teamSpendByUserCall).toHaveBeenCalledTimes(3);

    retried.resolve(aliceSpend);
    expect(await screen.findByText("alice@example.com")).toBeInTheDocument();
  });

  it("sends one read when two Retry clicks land before the card shows loading", async () => {
    const retried = Promise.withResolvers<TeamUserSpendResponse>();
    await renderCardWhoseRefreshFailed(emptySpend, "No user spend in this range");
    vi.mocked(teamSpendByUserCall).mockReturnValue(retried.promise);

    const retry = await screen.findByRole("button", { name: "Retry" });
    fireEvent.click(retry);
    fireEvent.click(retry);

    expect(await screen.findByText("Loading…")).toBeInTheDocument();
    expect(teamSpendByUserCall).toHaveBeenCalledTimes(3);

    retried.resolve(aliceSpend);
    expect(await screen.findByText("alice@example.com")).toBeInTheDocument();
  });

  it("keeps cached rows on screen while a refresh runs after an earlier refresh failed", async () => {
    const refreshed = Promise.withResolvers<TeamUserSpendResponse>();
    const client = await renderCardWhoseRefreshFailed(aliceSpend, "alice@example.com");
    vi.mocked(teamSpendByUserCall).mockReturnValue(refreshed.promise);

    const refresh = client.refetchQueries();

    await expect(screen.findByText("Loading…", undefined, { timeout: 250 })).rejects.toThrow();
    expect(screen.getByText("alice@example.com")).toBeInTheDocument();

    refreshed.resolve(aliceSpend);
    await refresh;
  });

  it("keeps the empty message on screen while a refresh of an empty result runs", async () => {
    const client = rootPolicyClient();
    const refreshed = Promise.withResolvers<TeamUserSpendResponse>();
    vi.mocked(teamSpendByUserCall).mockResolvedValueOnce(emptySpend).mockReturnValue(refreshed.promise);

    renderCard(client);
    expect(await screen.findByText("No user spend in this range")).toBeInTheDocument();
    const refresh = client.refetchQueries();

    await expect(screen.findByText("Loading…", undefined, { timeout: 250 })).rejects.toThrow();
    expect(screen.getByText("No user spend in this range")).toBeInTheDocument();

    refreshed.resolve(emptySpend);
    await refresh;
  });
});
