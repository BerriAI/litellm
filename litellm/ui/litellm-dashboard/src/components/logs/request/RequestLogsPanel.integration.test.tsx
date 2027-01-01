import { QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import moment from "moment";
import { parseAsString, useQueryStates } from "nuqs";
import { NuqsTestingAdapter, type UrlUpdateEvent } from "nuqs/adapters/testing";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { render, renderWithProviders, testQueryClient } from "../../../../tests/test-utils";
import type { LogEntry } from "../types";
import RequestLogsPanel from "./RequestLogsPanel";
import { downloadCsv } from "@/app/(dashboard)/usage/_components/components/EntityUsage/teamUserSpend";

vi.mock("@/app/(dashboard)/usage/_components/components/EntityUsage/teamUserSpend", () => ({
  downloadCsv: vi.fn(),
}));

vi.mock("../../networking", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../../networking")>();
  return {
    ...actual,
    uiSpendLogsCall: vi.fn(),
    keyInfoV1Call: vi.fn().mockResolvedValue({ info: {} }),
  };
});

vi.mock("@/components/key_team_helpers/filter_helpers", () => ({
  fetchAllTeams: vi.fn().mockResolvedValue([]),
}));

vi.mock("../../templates/key_info_view", () => ({
  default: function KeyInfoViewMock({ onClose }: { onClose: () => void }) {
    const [, setActivity] = useQueryStates({
      detail_tab: parseAsString,
      activity_from: parseAsString,
      activity_to: parseAsString,
    });
    return (
      <div>
        <button
          onClick={() =>
            void setActivity({ detail_tab: "activity", activity_from: "2026-11-01", activity_to: "2026-11-02" })
          }
        >
          Select activity
        </button>
        <button onClick={onClose}>Back to logs</button>
      </div>
    );
  },
}));

vi.mock("../detail", () => ({
  LogDetailsDrawer: function LogDetailsDrawerMock({
    open,
    logEntry,
    sessionId,
    onClose,
    allLogs = [],
    onSelectLog,
  }: {
    open: boolean;
    logEntry?: { request_id: string } | null;
    sessionId?: string | null;
    onClose: () => void;
    allLogs?: { request_id: string }[];
    onSelectLog?: (log: { request_id: string }) => void;
  }) {
    const nextLog = allLogs.find((log) => log.request_id !== logEntry?.request_id);
    return (
      <div data-testid="log-details-drawer" data-log-id={logEntry?.request_id ?? ""} data-session-id={sessionId ?? ""}>
        {open ? "open" : "closed"}
        <button type="button" onClick={onClose}>
          close-drawer
        </button>
        <button type="button" onClick={() => nextLog && onSelectLog?.(nextLog)}>
          select-next-log
        </button>
      </div>
    );
  },
}));

const debounce = vi.hoisted(() => ({ settled: null as string | null }));

vi.mock("@tanstack/react-pacer/debouncer", () => ({
  useDebouncedValue: vi.fn((value: unknown) => [debounce.settled ?? value, { cancel: vi.fn(), flush: vi.fn() }]),
}));

import { useDebouncedValue } from "@tanstack/react-pacer/debouncer";
import { DEBOUNCE_WAIT_MS } from "@/utils/debounceConstants";
import { uiSpendLogsCall } from "../../networking";

const logEntry = (overrides: Partial<LogEntry>): LogEntry => ({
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
  startTime: "2026-07-07T09:50:13Z",
  endTime: "2026-07-07T09:50:14Z",
  cache_hit: "false",
  messages: [],
  response: {},
  ...overrides,
});

const respondWith = (data: LogEntry[]) =>
  vi.mocked(uiSpendLogsCall).mockResolvedValue({
    data,
    total: data.length,
    page: 1,
    page_size: 50,
    total_pages: 1,
  });

const defaultProps = {
  accessToken: "test-token",
  token: "test-token",
  userRole: "Admin",
  userID: "user-1",
  isActive: true,
};

const row = (requestId: string) => document.querySelector(`[data-row-id="${requestId}"]`);
const lastCall = () => vi.mocked(uiSpendLogsCall).mock.calls.at(-1)?.[0];

const onUrlUpdate = vi.fn<(event: UrlUpdateEvent) => void>();
const renderPanel = (searchParams?: string) =>
  renderWithProviders(<RequestLogsPanel {...defaultProps} />, { searchParams, onUrlUpdate });

const renderPanelWithHistory = () => {
  const stack = [""];
  const handleUrlUpdate = (event: UrlUpdateEvent) => {
    onUrlUpdate(event);
    if (event.options.history === "push") {
      stack.push(event.queryString);
    } else {
      stack[stack.length - 1] = event.queryString;
    }
  };
  const tree = (searchParams: string) => (
    <NuqsTestingAdapter searchParams={searchParams} onUrlUpdate={handleUrlUpdate} hasMemory>
      <QueryClientProvider client={testQueryClient}>
        <RequestLogsPanel {...defaultProps} />
      </QueryClientProvider>
    </NuqsTestingAdapter>
  );
  const view = render(tree(""));
  return {
    goBack: () => {
      const current = stack[stack.length - 1] ?? "";
      stack.pop();
      const target = stack[stack.length - 1] ?? "";
      view.rerender(tree(current));
      view.rerender(tree(target));
    },
  };
};
const urlParams = () => onUrlUpdate.mock.calls.at(-1)?.[0].searchParams ?? new URLSearchParams();
const historyModes = () => onUrlUpdate.mock.calls.map(([event]) => event.options.history);

describe("RequestLogsPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.clear();
    testQueryClient.clear();
    respondWith([]);
    debounce.settled = null;
  });

  it("disables export for empty results and enables it when logs arrive", async () => {
    const view = renderPanel();
    expect(screen.getByRole("button", { name: "Export" })).toBeDisabled();
    view.unmount();
    testQueryClient.clear();
    respondWith([logEntry({})]);
    renderPanel();
    await waitFor(() => expect(screen.getByRole("button", { name: "Export" })).toBeEnabled());
  });

  it("exports all pages with the active search instead of only visible rows", async () => {
    respondWith([logEntry({ request_id: "visible" })]);
    renderPanel();
    await waitFor(() => expect(screen.getByRole("button", { name: "Export" })).toBeEnabled());
    fireEvent.change(screen.getByPlaceholderText("Search logs by ID…"), { target: { value: "needle" } });
    await waitFor(() => expect(lastCall()?.params?.search).toBe("needle"));
    const tableOptions = lastCall()!;
    vi.mocked(uiSpendLogsCall)
      .mockResolvedValueOnce({ data: [logEntry({ request_id: "first-page" })], total_pages: 2 })
      .mockResolvedValueOnce({ data: [logEntry({ request_id: "second-page" })], total_pages: 2 });
    fireEvent.click(screen.getByRole("button", { name: "Export" }));
    await waitFor(() => expect(downloadCsv).toHaveBeenCalledTimes(1));
    expect(lastCall()).toMatchObject({
      page: 2,
      params: { ...tableOptions.params, group_by_session: false, session_cursor: undefined },
    });
    const csv = vi.mocked(downloadCsv).mock.calls[0][0];
    expect(csv).toContain("first-page");
    expect(csv).toContain("second-page");
    expect(csv).not.toContain("visible");
  });

  it("clears another key's tab and dates on open and clears the selected activity on close", async () => {
    respondWith([logEntry({ metadata: { user_api_key: "key-1" } })]);
    renderPanel("?tab=requests&detail_tab=activity&activity_from=2026-10-01&activity_to=2026-10-02");

    fireEvent.click(await screen.findByRole("button", { name: "key-1" }));
    expect(await screen.findByRole("button", { name: "Back to logs" })).toBeInTheDocument();
    await waitFor(() => expect(urlParams().toString()).toBe("tab=requests"));

    fireEvent.click(screen.getByRole("button", { name: "Select activity" }));
    await waitFor(() => expect(urlParams().get("activity_from")).toBe("2026-11-01"));
    fireEvent.click(screen.getByRole("button", { name: "Back to logs" }));
    await waitFor(() => expect(urlParams().toString()).toBe("tab=requests"));
    expect(await screen.findByRole("button", { name: "key-1" })).toBeInTheDocument();
  });

  describe("server-grouped session pagination (#38060)", () => {
    it("requests session-grouped pages of 25 rows by default without a cursor", async () => {
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      expect(lastCall()?.params?.group_by_session).toBe(true);
      expect(lastCall()?.params?.session_cursor).toBeUndefined();
      expect(lastCall()?.page_size).toBe(25);
    });

    it("offers the same page sizes as the other tables", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-a" })]);
      renderPanel();

      await waitFor(() => expect(row("req-a")).not.toBeNull());
      await user.click(screen.getByTestId("pagination-page-size"));

      const options = within(await screen.findByRole("listbox")).getAllByRole("option");
      expect(options.map((option) => option.textContent)).toEqual(["25", "50", "100"]);
    });

    it("counts the rendered rows in the footer instead of the server's session total", async () => {
      const lastPage = {
        data: [logEntry({ request_id: "req-a" }), logEntry({ request_id: "req-b" }), logEntry({ request_id: "req-c" })],
        total: 40,
        page: 1,
        page_size: 25,
        total_pages: 2,
        next_session_cursor: null,
        has_more: false,
      };
      vi.mocked(uiSpendLogsCall).mockResolvedValue(lastPage);
      renderPanel();

      await waitFor(() => expect(row("req-a")).not.toBeNull());
      expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-3 of 3");
      expect(screen.getByTestId("pagination-next")).toBeDisabled();
    });

    it("keeps Next enabled from the server total while more session pages remain", async () => {
      const firstPage = {
        data: Array.from({ length: 25 }, (_, index) => logEntry({ request_id: `req-${index}` })),
        total: 80,
        page: 1,
        page_size: 25,
        total_pages: 4,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      };
      vi.mocked(uiSpendLogsCall).mockResolvedValue(firstPage);
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-25 of 80");
      expect(screen.getByTestId("pagination-next")).toBeEnabled();
    });

    it("renders every row the server returns without client-side collapsing", async () => {
      respondWith([
        logEntry({ request_id: "req-a", session_id: "sess-1", session_total_count: 3 }),
        logEntry({ request_id: "req-b", session_id: "sess-1", session_total_count: 3 }),
        logEntry({ request_id: "req-c", session_id: "sess-1", session_total_count: 3 }),
      ]);
      renderPanel();

      await waitFor(() => expect(row("req-a")).not.toBeNull());
      expect(row("req-b")).not.toBeNull();
      expect(row("req-c")).not.toBeNull();
    });

    it("shows the session's call count on the server-picked representative row", async () => {
      respondWith([
        logEntry({
          request_id: "req-llm",
          call_type: "acompletion",
          session_id: "sess-1",
          session_total_count: 3,
          session_llm_count: 2,
          mcp_tool_call_count: 1,
        }),
      ]);
      renderPanel();

      await waitFor(() => expect(row("req-llm")).not.toBeNull());
      expect(within(row("req-llm") as HTMLElement).getByText("3")).toBeInTheDocument();
    });

    it("passes the server keyset cursor when navigating to the next page", async () => {
      const firstPage = Array.from({ length: 50 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      vi.mocked(uiSpendLogsCall).mockResolvedValue({
        data: firstPage,
        total: 80,
        page: 1,
        page_size: 50,
        total_pages: 2,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      });
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      fireEvent.click(screen.getByTestId("pagination-next"));

      await waitFor(() => {
        const call = lastCall();
        expect(call?.params?.session_cursor).toBe("2026-07-07 09:50:13|key-1|sess-1");
        expect(call?.page).toBe(2);
      });
    });

    it("jumps straight to the last page without a cursor when the last-page button is clicked", async () => {
      const firstPage = Array.from({ length: 25 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      const lastPage = Array.from({ length: 10 }, (_, index) => logEntry({ request_id: `req-last-${index}` }));
      vi.mocked(uiSpendLogsCall).mockImplementation(async ({ page }) =>
        page === 3
          ? {
              data: lastPage,
              total: 60,
              page: 3,
              page_size: 25,
              total_pages: 3,
              next_session_cursor: null,
              has_more: false,
            }
          : {
              data: firstPage,
              total: 60,
              page: 1,
              page_size: 25,
              total_pages: 3,
              next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
              has_more: true,
            },
      );
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 3");
      fireEvent.click(screen.getByTestId("pagination-last"));

      await waitFor(() => expect(row("req-last-0")).not.toBeNull());
      expect(lastCall()?.page).toBe(3);
      expect(lastCall()?.params?.session_cursor).toBeUndefined();
      expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 3 of 3");
      expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 51-60 of 60");
      expect(vi.mocked(uiSpendLogsCall).mock.calls.filter(([options]) => options.page === 2)).toHaveLength(0);
    });

    it("drops the cursor and returns to the first page when a filter changes", async () => {
      const firstPage = Array.from({ length: 50 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      vi.mocked(uiSpendLogsCall).mockResolvedValue({
        data: firstPage,
        total: 80,
        page: 1,
        page_size: 50,
        total_pages: 2,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      });
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      fireEvent.click(screen.getByTestId("pagination-next"));
      await waitFor(() => expect(lastCall()?.page).toBe(2));

      fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "req-elsewhere" } });

      await waitFor(() => {
        const call = lastCall();
        expect(call?.page).toBe(1);
        expect(call?.params?.session_cursor).toBeUndefined();
      });
    });

    it("ignores another next click while the next page is still fetching", async () => {
      const firstPage = Array.from({ length: 50 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      const firstResponse = {
        data: firstPage,
        total: 150,
        page: 1,
        page_size: 50,
        total_pages: 3,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      };
      vi.mocked(uiSpendLogsCall)
        .mockResolvedValueOnce(firstResponse)
        .mockImplementation(() => new Promise(() => {}));
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      fireEvent.click(screen.getByTestId("pagination-next"));
      await waitFor(() => expect(lastCall()?.page).toBe(2));

      fireEvent.click(screen.getByTestId("pagination-next"));

      expect(lastCall()?.page).toBe(2);
      expect(vi.mocked(uiSpendLogsCall).mock.calls.filter(([options]) => options.page === 3)).toHaveLength(0);
    });

    it("still moves to the next page while a live-tail refetch of the current page is in flight", async () => {
      const firstPage = Array.from({ length: 50 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      const firstResponse = {
        data: firstPage,
        total: 150,
        page: 1,
        page_size: 50,
        total_pages: 3,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      };
      vi.mocked(uiSpendLogsCall)
        .mockResolvedValueOnce(firstResponse)
        .mockImplementation(() => new Promise(() => {}));
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      void testQueryClient.refetchQueries({ queryKey: ["logs", "table"] });
      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalledTimes(2));

      fireEvent.click(screen.getByTestId("pagination-next"));

      await waitFor(() => {
        const call = lastCall();
        expect(call?.page).toBe(2);
        expect(call?.params?.session_cursor).toBe("2026-07-07 09:50:13|key-1|sess-1");
      });
    });

    it("drops the cursor and returns to the first page when Custom Range is toggled", async () => {
      const user = userEvent.setup();
      const firstPage = Array.from({ length: 50 }, (_, index) => logEntry({ request_id: `req-${index}` }));
      vi.mocked(uiSpendLogsCall).mockResolvedValue({
        data: firstPage,
        total: 80,
        page: 1,
        page_size: 50,
        total_pages: 2,
        next_session_cursor: "2026-07-07 09:50:13|key-1|sess-1",
        has_more: true,
      });
      renderPanel();

      await waitFor(() => expect(row("req-0")).not.toBeNull());
      fireEvent.click(screen.getByTestId("pagination-next"));
      await waitFor(() => expect(lastCall()?.page).toBe(2));

      await user.click(screen.getByRole("button", { name: /Last 24 Hours/i }));
      await user.click(await screen.findByRole("button", { name: "Custom Range" }));

      await waitFor(() => {
        const call = lastCall();
        expect(call?.page).toBe(1);
        expect(call?.params?.session_cursor).toBeUndefined();
      });
    });

    it("leaves single-call rows untouched", async () => {
      respondWith([
        logEntry({ request_id: "req-solo-a", session_id: "sess-a", session_total_count: 1 }),
        logEntry({ request_id: "req-solo-b" }),
      ]);
      renderPanel();

      await waitFor(() => expect(row("req-solo-a")).not.toBeNull());
      expect(row("req-solo-b")).not.toBeNull();
    });
  });

  describe("search by any id (LIT-3981, LIT-4741)", () => {
    it("sends the typed id to the server as search on the first page instead of filtering the loaded rows", async () => {
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());

      fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "req-on-another-page" } });

      await waitFor(() => {
        const call = lastCall();
        if (!call) throw new Error("uiSpendLogsCall was not called");
        expect(call.params?.search).toBe("req-on-another-page");
        expect(call.page).toBe(1);
      });
      expect(lastCall()?.params?.request_id).toBeUndefined();
      expect(lastCall()?.params?.session_cursor).toBeUndefined();
    });

    it("sends the debounced value to the server while the box shows what is being typed", async () => {
      debounce.settled = "settled-id";
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());

      fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "still-typing" } });

      expect(screen.getByTestId("datatable-search")).toHaveValue("still-typing");
      await waitFor(() =>
        expect(useDebouncedValue).toHaveBeenLastCalledWith("still-typing", { wait: DEBOUNCE_WAIT_MS }),
      );
      await waitFor(() => expect(lastCall()?.params?.search).toBe("settled-id"));
      const sentLiveValue = vi
        .mocked(uiSpendLogsCall)
        .mock.calls.some(([options]) => options.params?.search === "still-typing");
      expect(sentLiveValue).toBe(false);
    });

    it("shows a Search chip whose remove button clears the box and restores the unsearched listing", async () => {
      const user = userEvent.setup();
      vi.mocked(uiSpendLogsCall).mockImplementation(async ({ params }) => {
        const data =
          params?.search === "sess-42"
            ? [logEntry({ request_id: "req-sess", session_id: "sess-42" })]
            : [logEntry({ request_id: "req-initial" })];
        return { data, total: data.length, page: 1, page_size: 50, total_pages: 1 };
      });
      renderPanel();

      await waitFor(() => expect(row("req-initial")).not.toBeNull());
      fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "sess-42" } });
      await waitFor(() => expect(row("req-sess")).not.toBeNull());
      expect(row("req-initial")).toBeNull();
      expect(screen.getByTestId("filter-chip-search")).toHaveTextContent("Search:sess-42");

      await user.click(screen.getByRole("button", { name: "Remove Search filter" }));

      expect(screen.getByTestId("datatable-search")).toHaveValue("");
      await waitFor(() => expect(row("req-initial")).not.toBeNull());
      expect(row("req-sess")).toBeNull();
    });
  });

  describe("time range", () => {
    it("displays request times in the zone selected in the toolbar", async () => {
      vi.stubEnv("TZ", "America/Chicago");
      try {
        respondWith([logEntry({ startTime: "2026-12-05T10:30:00Z" })]);
        renderPanel();
        expect(await screen.findByText("Dec 5, 04:30:00")).toBeInTheDocument();
        fireEvent.change(screen.getByRole("combobox", { name: "Time zone" }), { target: { value: "UTC" } });
        expect(screen.getByText("Dec 5, 10:30:00 UTC")).toBeInTheDocument();
      } finally {
        vi.unstubAllEnvs();
      }
    });

    it("requests a ~15 minute window when Last 15 Minutes is picked", async () => {
      const user = userEvent.setup();
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      await user.click(screen.getByRole("button", { name: /Last 24 Hours/i }));
      await user.click(await screen.findByRole("button", { name: "Last 15 Minutes" }));

      const windowSeconds = () => {
        const call = lastCall();
        if (!call) throw new Error("no call");
        return moment
          .utc(call.end_date, "YYYY-MM-DD HH:mm:ss")
          .diff(moment.utc(call.start_date, "YYYY-MM-DD HH:mm:ss"), "seconds");
      };

      await waitFor(() => expect(windowSeconds()).toBeGreaterThanOrEqual(15 * 60));
      expect(windowSeconds()).toBeLessThanOrEqual(16 * 60);
    });

    it("restores the default 24 hour window when filters are reset", async () => {
      const user = userEvent.setup();
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      await user.click(screen.getByRole("button", { name: /Last 24 Hours/i }));
      await user.click(await screen.findByRole("button", { name: "Last 15 Minutes" }));
      expect(await screen.findByRole("button", { name: /Last 15 Minutes/i })).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Reset Filters" }));

      expect(await screen.findByRole("button", { name: /Last 24 Hours/i })).toBeInTheDocument();

      await user.click(screen.getByTestId("datatable-refresh"));

      await waitFor(() => {
        const call = lastCall();
        if (!call) throw new Error("no call");
        const diff = moment
          .utc(call.end_date, "YYYY-MM-DD HH:mm:ss")
          .diff(moment.utc(call.start_date, "YYYY-MM-DD HH:mm:ss"), "seconds");
        expect(diff).toBeGreaterThanOrEqual(24 * 60 * 60);
      });
    });
  });

  describe("shareable log links (?log_id=)", () => {
    const drawer = () => screen.getByTestId("log-details-drawer");

    it("clicking a row writes ?log_id=<request_id> to the URL and opens the drawer", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-1" })]);
      renderPanel();

      await waitFor(() => expect(row("req-1")).not.toBeNull());
      await user.click(within(row("req-1") as HTMLElement).getByText("gpt-4o"));

      await waitFor(() => expect(urlParams().get("log_id")).toBe("req-1"));
      expect(historyModes()).toEqual(["push"]);
      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "req-1");
    });

    it("opens the drawer from a focused row and exposes its accessible name", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-keyboard" })]);
      renderPanel();

      const requestRow = await screen.findByRole("row", { name: "Open request req-keyboard" });
      requestRow.focus();
      expect(requestRow).toHaveFocus();
      await user.keyboard("{Enter}");

      await waitFor(() => expect(drawer()).toHaveAttribute("data-log-id", "req-keyboard"));
      expect(urlParams().get("log_id")).toBe("req-keyboard");
    });

    it("opens a multi-request session from its focused row and exposes its accessible name", async () => {
      const user = userEvent.setup();
      respondWith([
        logEntry({ request_id: "req-session-keyboard", session_id: "sess-keyboard", session_total_count: 3 }),
      ]);
      renderPanel();

      const sessionRow = await screen.findByRole("row", { name: "Open session sess-keyboard" });
      sessionRow.focus();
      expect(sessionRow).toHaveFocus();
      await user.keyboard("{Enter}");

      await waitFor(() => expect(drawer()).toHaveAttribute("data-session-id", "sess-keyboard"));
      expect(urlParams().get("log_id")).toBe("req-session-keyboard");
    });

    it("opens the drawer on load when ?log_id= matches a log in the loaded page", async () => {
      respondWith([logEntry({ request_id: "req-1" }), logEntry({ request_id: "req-2" })]);
      renderPanel("?log_id=req-2");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "req-2");
    });

    it("fetches the log by request_id and opens the drawer when it is not in the loaded page", async () => {
      vi.mocked(uiSpendLogsCall).mockImplementation(async ({ params }) =>
        params?.request_id === "req-old"
          ? { data: [logEntry({ request_id: "req-old" })], total: 1, page: 1, page_size: 1, total_pages: 1 }
          : { data: [], total: 0, page: 1, page_size: 50, total_pages: 0 },
      );
      renderPanel("?log_id=req-old");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "req-old");

      const byIdCall = vi
        .mocked(uiSpendLogsCall)
        .mock.calls.find(([options]) => options.params?.request_id === "req-old")?.[0];
      if (!byIdCall) throw new Error("expected a by-id uiSpendLogsCall");
      expect(byIdCall.page).toBe(1);
      expect(byIdCall.page_size).toBe(1);
      expect(byIdCall.params?.group_by_session).toBeUndefined();
    });

    it("opens the drawer when ?log_id= is the log's litellm_call_id rather than its request_id", async () => {
      respondWith([logEntry({ request_id: "chatcmpl-provider", litellm_call_id: "call-1" })]);
      renderPanel("?log_id=call-1");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "chatcmpl-provider");
    });

    it("fetches by litellm_call_id and opens the drawer when that log is not in the loaded page", async () => {
      vi.mocked(uiSpendLogsCall).mockImplementation(async ({ params }) =>
        params?.request_id === "call-old"
          ? {
              data: [logEntry({ request_id: "chatcmpl-old", litellm_call_id: "call-old" })],
              total: 1,
              page: 1,
              page_size: 1,
              total_pages: 1,
            }
          : { data: [], total: 0, page: 1, page_size: 50, total_pages: 0 },
      );
      renderPanel("?log_id=call-old");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "chatcmpl-old");
    });

    it("opens the exact request_id row when another log in the page carries that id as its litellm_call_id", async () => {
      respondWith([
        logEntry({ request_id: "chatcmpl-other", litellm_call_id: "victim-req" }),
        logEntry({ request_id: "victim-req", litellm_call_id: "victim-call" }),
      ]);
      renderPanel("?log_id=victim-req");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-log-id", "victim-req");
    });

    it("closing the drawer removes ?log_id= from the URL and closes the drawer", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-1" })]);
      renderPanel();

      await waitFor(() => expect(row("req-1")).not.toBeNull());
      await user.click(row("req-1") as HTMLElement);
      await waitFor(() => expect(drawer()).toHaveTextContent("open"));

      await user.click(screen.getByRole("button", { name: "close-drawer" }));

      await waitFor(() => expect(urlParams().get("log_id")).toBeNull());
      await waitFor(() => expect(drawer()).toHaveTextContent("closed"));
    });

    it("switching logs inside the drawer replaces the URL, so back closes the drawer in one step", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-1" }), logEntry({ request_id: "req-2" })]);
      const { goBack } = renderPanelWithHistory();

      await waitFor(() => expect(row("req-1")).not.toBeNull());
      await user.click(row("req-1") as HTMLElement);
      await waitFor(() => expect(drawer()).toHaveAttribute("data-log-id", "req-1"));

      await user.click(screen.getByRole("button", { name: "select-next-log" }));
      await waitFor(() => expect(drawer()).toHaveAttribute("data-log-id", "req-2"));
      expect(urlParams().get("log_id")).toBe("req-2");
      expect(historyModes()).toEqual(["push", "replace"]);

      goBack();
      await waitFor(() => expect(drawer()).toHaveTextContent("closed"));
      expect(drawer()).toHaveAttribute("data-log-id", "");
    });

    it("clicking a session id writes ?session_id= and ?log_id= and opens the session drawer", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-solo", session_id: "sess-solo", session_total_count: 1 })]);
      renderPanel();

      await waitFor(() => expect(row("req-solo")).not.toBeNull());
      await user.click(within(row("req-solo") as HTMLElement).getByText("sess-solo"));

      await waitFor(() => expect(urlParams().get("session_id")).toBe("sess-solo"));
      expect(urlParams().get("log_id")).toBe("req-solo");
      expect(historyModes()).toEqual(["push"]);
      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-session-id", "sess-solo");
    });

    it("clicking a log row clears a lingering ?session_id= so the drawer shows the clicked log", async () => {
      const user = userEvent.setup();
      respondWith([
        logEntry({ request_id: "req-a", session_id: "sess-a", session_total_count: 1 }),
        logEntry({ request_id: "req-b" }),
      ]);
      renderPanel();

      await waitFor(() => expect(row("req-a")).not.toBeNull());
      await user.click(within(row("req-a") as HTMLElement).getByText("sess-a"));
      await waitFor(() => expect(urlParams().get("session_id")).toBe("sess-a"));

      await user.click(row("req-b") as HTMLElement);

      await waitFor(() => expect(urlParams().get("log_id")).toBe("req-b"));
      expect(urlParams().get("session_id")).toBeNull();
      await waitFor(() => {
        expect(drawer()).toHaveAttribute("data-log-id", "req-b");
      });
      expect(drawer()).toHaveAttribute("data-session-id", "");
    });

    it("closing a drawer opened via a session id clears both params", async () => {
      const user = userEvent.setup();
      respondWith([logEntry({ request_id: "req-solo", session_id: "sess-solo", session_total_count: 1 })]);
      renderPanel();

      await waitFor(() => expect(row("req-solo")).not.toBeNull());
      await user.click(within(row("req-solo") as HTMLElement).getByText("sess-solo"));
      await waitFor(() => expect(drawer()).toHaveTextContent("open"));

      await user.click(screen.getByRole("button", { name: "close-drawer" }));

      await waitFor(() => expect(drawer()).toHaveTextContent("closed"));
      expect(urlParams().get("session_id")).toBeNull();
      expect(urlParams().get("log_id")).toBeNull();
    });

    it("opens a deep-linked multi-call session log in session mode", async () => {
      respondWith([logEntry({ request_id: "req-llm", session_id: "sess-1", session_total_count: 3 })]);
      renderPanel("?log_id=req-llm");

      await waitFor(() => {
        expect(drawer()).toHaveTextContent("open");
      });
      expect(drawer()).toHaveAttribute("data-session-id", "sess-1");
      expect(drawer()).toHaveAttribute("data-log-id", "req-llm");
    });

    it("clicking a multi-call session's row writes ?session_id= alongside ?log_id=", async () => {
      const user = userEvent.setup();
      respondWith([
        logEntry({ request_id: "req-llm", session_id: "sess-1", session_total_count: 3 }),
        logEntry({ request_id: "req-llm-2", session_id: "sess-1", session_total_count: 3 }),
      ]);
      renderPanel();

      await waitFor(() => expect(row("req-llm")).not.toBeNull());
      await user.click(row("req-llm") as HTMLElement);

      await waitFor(() => expect(urlParams().get("session_id")).toBe("sess-1"));
      expect(urlParams().get("log_id")).toBe("req-llm");
      await waitFor(() => expect(drawer()).toHaveAttribute("data-session-id", "sess-1"));
    });

    it("selecting another log while a session view is open keeps the session open", async () => {
      const user = userEvent.setup();
      respondWith([
        logEntry({ request_id: "req-llm", session_id: "sess-1", session_total_count: 3 }),
        logEntry({ request_id: "req-unenriched" }),
      ]);
      renderPanel("?log_id=req-llm");

      await waitFor(() => expect(drawer()).toHaveAttribute("data-session-id", "sess-1"));

      await user.click(screen.getByRole("button", { name: "select-next-log" }));

      await waitFor(() => expect(drawer()).toHaveAttribute("data-log-id", "req-unenriched"));
      expect(urlParams().get("session_id")).toBe("sess-1");
      expect(drawer()).toHaveAttribute("data-session-id", "sess-1");
    });
  });

  describe("hide health checks", () => {
    const toggle = () => screen.getByRole("switch", { name: "Hide Health Checks" });

    it("defaults to showing health checks and refetches without them from page 1 when toggled on", async () => {
      const user = userEvent.setup();
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      expect(lastCall()?.params?.exclude_internal_health_checks).toBe(false);
      expect(toggle()).not.toBeChecked();

      await user.click(toggle());

      await waitFor(() => expect(lastCall()?.params?.exclude_internal_health_checks).toBe(true));
      expect(lastCall()?.page).toBe(1);
      expect(toggle()).toBeChecked();
      expect(sessionStorage.getItem("excludeInternalHealthChecks")).toBe("true");
    });

    it("restores the persisted toggle from sessionStorage", async () => {
      sessionStorage.setItem("excludeInternalHealthChecks", "true");
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      expect(lastCall()?.params?.exclude_internal_health_checks).toBe(true);
      expect(toggle()).toBeChecked();
    });

    it("falls back to showing health checks when the persisted value is malformed", async () => {
      sessionStorage.setItem("excludeInternalHealthChecks", "{not json");
      renderPanel();

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      expect(lastCall()?.params?.exclude_internal_health_checks).toBe(false);
      expect(toggle()).not.toBeChecked();
    });
  });

  describe("live tail", () => {
    it("shows the refresh status on the first page and hides it when live tail is disabled", async () => {
      const user = userEvent.setup();
      renderPanel();

      expect(await screen.findByText("Refreshing every 15s")).toBeInTheDocument();

      await user.click(screen.getByRole("switch", { name: "Live Tail" }));

      expect(screen.queryByText("Refreshing every 15s")).not.toBeInTheDocument();
    });
  });

  it("a failed logs request says so instead of showing an empty table", async () => {
    vi.mocked(uiSpendLogsCall).mockRejectedValue(new Error("Request timed out after 30s"));
    renderPanel();
    const alert = await screen.findByRole("alert", {}, { timeout: 3000 });
    expect(alert).toHaveTextContent("Failed to load");
    expect(alert).toHaveTextContent("Request timed out after 30s");
    expect(screen.getByRole("button", { name: "Retry" })).toBeEnabled();
  });

  describe("URL filter prefill", () => {
    it("hydrates user_id, status, and exact UTC window from URL without clobbering saved live tail preference", async () => {
      const user = userEvent.setup();
      sessionStorage.setItem("isLiveTail", "true");
      respondWith([]);
      renderPanel(
        "?user_id=user-tech1-alice&start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-20T23%3A59%3A59.999Z&status=failure",
      );

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      const call = lastCall();
      expect(call?.start_date).toBe("2026-12-20 00:00:00");
      expect(call?.end_date).toBe("2026-12-20 23:59:59.999");
      expect(call?.params?.user_id).toBe("user-tech1-alice");
      expect(call?.params?.status_filter).toBe("failure");
      expect(call?.params?.group_by_session).toBe(true);
      expect(screen.getByRole("switch", { name: "Live Tail" })).not.toBeChecked();
      expect(sessionStorage.getItem("isLiveTail")).toBe("true");
      expect(screen.getByTestId("filter-chip-user_id")).toHaveTextContent("user-tech1-alice");
      expect(screen.getByTestId("filter-chip-status")).toHaveTextContent("failure");
      expect(await screen.findByText("No matching requests")).toBeInTheDocument();

      await user.click(screen.getByRole("button", { name: "Reset Filters" }));

      await waitFor(() => {
        const lastUpdate = onUrlUpdate.mock.calls.at(-1)?.[0];
        expect(lastUpdate?.queryString).toBe("");
      });
      await waitFor(() => {
        const resetCall = lastCall();
        expect(resetCall?.params?.user_id).toBeUndefined();
        expect(resetCall?.params?.status_filter).toBeUndefined();
      });
      expect(screen.getByRole("switch", { name: "Live Tail" })).toBeChecked();
    });

    it("removes cleared filter chips from the URL so reload does not restore them", async () => {
      const user = userEvent.setup();
      respondWith([]);
      renderPanel(
        "?user_id=user-tech1-alice&start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-20T23%3A59%3A59.999Z&status=failure",
      );

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      const statusChip = screen.getByTestId("filter-chip-status");
      await user.click(within(statusChip).getByRole("button"));

      await waitFor(() => {
        expect(urlParams().get("status")).toBeNull();
      });
      expect(urlParams().get("user_id")).toBe("user-tech1-alice");
      expect(urlParams().get("start_time")).toBe("2026-12-20T00:00:00Z");
      expect(urlParams().get("end_time")).toBe("2026-12-20T23:59:59.999Z");
    });

    it("normalizes browser-local custom date edits on a URL window to ISO instants and keeps plain /logs URL clean", async () => {
      const user = userEvent.setup();
      respondWith([]);
      const { unmount } = renderPanel("?start_time=2026-12-20T00%3A00%3A00Z&end_time=2026-12-20T23%3A59%3A59.999Z");

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      await user.selectOptions(screen.getByLabelText("Time zone"), "local");

      const startInput = screen.getByLabelText(/Start Time/i);
      const endInput = screen.getByLabelText(/End Time/i);
      fireEvent.change(startInput, { target: { value: "2026-12-22T09:00" } });
      expect(screen.getByLabelText(/Start Time/i)).toBeInTheDocument();
      expect(screen.getByLabelText(/End Time/i)).toBeInTheDocument();
      fireEvent.change(startInput, { target: { value: "2026-12-20T09:00" } });
      fireEvent.change(endInput, { target: { value: "2026-12-20T17:30" } });

      const expectedStart = new Date("2026-12-20T09:00").toISOString().replace(/\.000Z$/, "Z");
      const expectedEnd = new Date("2026-12-20T17:30").toISOString().replace(/\.000Z$/, "Z");

      await waitFor(() => {
        expect(urlParams().get("start_time")).toBe(expectedStart);
      });
      expect(urlParams().get("end_time")).toBe(expectedEnd);

      const savedQuery = `?${urlParams().toString()}`;
      unmount();
      vi.mocked(uiSpendLogsCall).mockClear();

      const { unmount: unmountRestored } = renderPanel(savedQuery);

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      const restoredCall = lastCall();
      expect(restoredCall?.start_date).toBe(expectedStart.slice(0, 19).replace("T", " "));
      expect(restoredCall?.end_date).toBe(expectedEnd.slice(0, 19).replace("T", " "));
      unmountRestored();

      onUrlUpdate.mockClear();
      renderPanel();
      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      await user.click(screen.getByRole("button", { name: /Last 24 Hours/i }));
      await user.click(screen.getByRole("button", { name: "Custom Range" }));
      expect(onUrlUpdate).not.toHaveBeenCalled();
    });

    it("ignores invalid status and reversed time window params", async () => {
      respondWith([]);
      renderPanel(
        "?user_id=user-tech1-alice&start_time=2026-12-21T00%3A00%3A00Z&end_time=2026-12-20T00%3A00%3A00Z&status=bogus",
      );

      await waitFor(() => expect(uiSpendLogsCall).toHaveBeenCalled());
      const call = lastCall();
      expect(call?.params?.user_id).toBe("user-tech1-alice");
      expect(call?.params?.status_filter).toBeUndefined();
      expect(call?.start_date).not.toBe("2026-12-21 00:00:00");
    });
  });
});
