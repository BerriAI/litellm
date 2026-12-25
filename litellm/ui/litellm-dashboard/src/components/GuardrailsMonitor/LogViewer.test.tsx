import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders, screen, testQueryClient, waitFor, within } from "../../../tests/test-utils";
import type { LogEntry as SpendLogEntry } from "@/components/logs/types";
import { LogViewer } from "./LogViewer";
import { toast } from "@/lib/toast";

vi.mock("@/components/networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/networking")>();
  return { ...actual, uiSpendLogsCall: vi.fn() };
});

vi.mock("@/components/logs/detail", () => ({
  LogDetailsDrawer: function LogDetailsDrawerMock({
    open,
    logEntry,
  }: {
    open: boolean;
    logEntry?: { request_id: string } | null;
  }) {
    return (
      <div data-testid="log-details-drawer" data-log-id={logEntry?.request_id ?? ""}>
        {open ? "open" : "closed"}
      </div>
    );
  },
}));

import { uiSpendLogsCall } from "@/components/networking";

const spendLog = (overrides: Partial<SpendLogEntry>): SpendLogEntry => ({
  request_id: "req-1",
  api_key: "key-1",
  team_id: "team-1",
  model: "gpt-4o",
  model_id: "model-1",
  call_type: "acompletion",
  spend: 0.01,
  total_tokens: 10,
  prompt_tokens: 5,
  completion_tokens: 5,
  startTime: "2026-09-02T09:50:13Z",
  endTime: "2026-09-02T09:50:14Z",
  cache_hit: "false",
  messages: [],
  response: {},
  ...overrides,
});

const guardrailLog = {
  id: "provider-victim",
  timestamp: "2026-09-02 09:50:13",
  action: "passed" as const,
  input_snippet: "victim prompt",
};

describe("GuardrailsMonitor LogViewer drawer", () => {
  beforeEach(() => {
    vi.mocked(uiSpendLogsCall).mockReset();
    testQueryClient.clear();
  });

  it("opens the row whose request_id is the clicked log id even when a newer row carries that id as its call id", async () => {
    vi.mocked(uiSpendLogsCall).mockResolvedValue({
      data: [
        spendLog({ request_id: "provider-attacker", litellm_call_id: "provider-victim" }),
        spendLog({ request_id: "provider-victim", litellm_call_id: "call-victim" }),
      ],
      total: 2,
    });

    renderWithProviders(<LogViewer logs={[guardrailLog]} accessToken="sk-test" />);
    await userEvent.click(screen.getByText("victim prompt"));

    await waitFor(() => {
      expect(screen.getByTestId("log-details-drawer")).toHaveAttribute("data-log-id", "provider-victim");
    });
    expect(vi.mocked(uiSpendLogsCall)).toHaveBeenCalledWith(
      expect.objectContaining({ params: { request_id: "provider-victim" } }),
    );
  });

  it("falls back to the first returned row when none carries the clicked id as its request_id", async () => {
    vi.mocked(uiSpendLogsCall).mockResolvedValue({
      data: [spendLog({ request_id: "provider-other", litellm_call_id: "provider-victim" })],
      total: 1,
    });

    renderWithProviders(<LogViewer logs={[guardrailLog]} accessToken="sk-test" />);
    await userEvent.click(screen.getByText("victim prompt"));

    await waitFor(() => {
      expect(screen.getByTestId("log-details-drawer")).toHaveAttribute("data-log-id", "provider-other");
    });
  });
});

describe("GuardrailsMonitor LogViewer failed lookups", () => {
  beforeEach(() => {
    vi.mocked(uiSpendLogsCall).mockReset();
    testQueryClient.clear();
  });

  it("tells the user why a clicked log could not load instead of opening nothing", async () => {
    const fromError = vi.spyOn(toast, "fromError");
    const failure = new Error("Spend log lookup by litellm_call_id took longer than 30s");
    vi.mocked(uiSpendLogsCall).mockRejectedValue(failure);

    renderWithProviders(<LogViewer logs={[guardrailLog]} accessToken="sk-test" />);
    await userEvent.click(screen.getByText("victim prompt"));

    await waitFor(() => {
      expect(fromError).toHaveBeenCalledWith(failure);
    });
  });

  it("asks for a clicked log that failed only once, since each retry repeats a slow read", async () => {
    const defaults = testQueryClient.getDefaultOptions();
    testQueryClient.setDefaultOptions({ ...defaults, queries: { ...defaults.queries, retry: 3, retryDelay: 0 } });
    const fromError = vi.spyOn(toast, "fromError");
    vi.mocked(uiSpendLogsCall).mockRejectedValue(new Error("Spend logs took longer than 30s"));
    try {
      renderWithProviders(<LogViewer logs={[guardrailLog]} accessToken="sk-test" />);
      await userEvent.click(screen.getByText("victim prompt"));

      await waitFor(() => {
        expect(fromError).toHaveBeenCalled();
      });
      expect(vi.mocked(uiSpendLogsCall)).toHaveBeenCalledTimes(1);
    } finally {
      testQueryClient.setDefaultOptions(defaults);
    }
  });
});

describe("GuardrailsMonitor LogViewer not_run rows", () => {
  it("renders a not_run log as a neutral Not run badge instead of a pass or failure", () => {
    renderWithProviders(
      <LogViewer logs={[{ ...guardrailLog, action: "not_run", input_snippet: "system prompt only" }]} />,
    );

    const row = screen.getByRole("button", { name: /system prompt only/ });
    expect(within(row).getByText("Not run")).toHaveClass("text-muted-foreground");
    expect(within(row).queryByText("Passed")).not.toBeInTheDocument();
    expect(within(row).queryByText("Blocked")).not.toBeInTheDocument();
  });
});

describe("GuardrailsMonitor LogViewer paging", () => {
  const passedLogs = Array.from({ length: 60 }, (_, index) => ({
    ...guardrailLog,
    id: `run-${index + 1}`,
    input_snippet: `prompt ${index + 1}`,
  }));
  const shownPrompts = () => screen.getAllByText(/^prompt \d+$/).length;
  const pagination = { page: 1, pageSize: 50, onPageChange: vi.fn(), onPageSizeChange: vi.fn() };

  it("keeps the Sample buttons and cuts the list to the sample when no pagination is passed", async () => {
    const user = userEvent.setup();
    renderWithProviders(<LogViewer logs={passedLogs} totalLogs={60} />);

    expect(shownPrompts()).toBe(10);
    expect(screen.queryByRole("button", { name: "Go to next page" })).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "50" }));
    expect(shownPrompts()).toBe(50);
  });

  it("keeps the page controls when a page comes back empty but the range still has runs", () => {
    renderWithProviders(<LogViewer logs={[]} totalLogs={120} pagination={pagination} />);

    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 51-100 of 120");
    expect(screen.getByRole("button", { name: "Go to previous page" })).toBeEnabled();
  });

  it("shows no page controls when the range has no runs", () => {
    renderWithProviders(<LogViewer logs={[]} totalLogs={0} pagination={pagination} />);

    expect(screen.queryByTestId("pagination-range")).not.toBeInTheDocument();
  });
});
