import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import React from "react";
import { describe, expect, it, vi } from "vitest";

import { teamSpendByUserCall, type TeamUserSpendResponse } from "@/components/networking";

import TeamUserSpendCard from "./TeamUserSpendCard";

vi.mock("@/components/networking", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/components/networking")>()),
  teamSpendByUserCall: vi.fn(),
}));

const renderCard = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, gcTime: 0 } } });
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

describe("TeamUserSpendCard", () => {
  it("shows the server's error instead of an empty table when the request fails", async () => {
    const timeoutMessage = "Spend per user took longer than 30s. Pick a shorter date range or fewer teams";
    vi.mocked(teamSpendByUserCall).mockRejectedValueOnce(new Error(timeoutMessage));

    renderCard();

    expect(await screen.findByText(timeoutMessage)).toBeInTheDocument();
    expect(screen.queryByText("No user spend in this range")).not.toBeInTheDocument();
  });

  it.each([
    ["says when older usage shows under the key owners", true, 1],
    ["says nothing about older usage when every day is named", false, 0],
  ])("%s", async (_title, olderUsageByKeyOwner, notes) => {
    const response: TeamUserSpendResponse = {
      start_date: "2026-09-01",
      end_date: "2026-09-30",
      results: [],
      older_usage_by_key_owner: olderUsageByKeyOwner,
    };
    vi.mocked(teamSpendByUserCall).mockResolvedValueOnce(response);

    renderCard();

    expect(await screen.findByText("No user spend in this range")).toBeInTheDocument();
    expect(screen.queryAllByText(/^Reading the spend logs of older days took too long\./)).toHaveLength(notes);
  });
});
