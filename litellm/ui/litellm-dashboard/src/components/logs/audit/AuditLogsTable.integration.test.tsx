import type { ColumnFiltersState, PaginationState } from "@tanstack/react-table";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { I18nextProvider } from "react-i18next";
import { describe, expect, it, vi } from "vitest";
import i18n from "@/i18n/i18n";
import zh from "@/i18n/locales/zh-CN.json";

import { AuditLogsTable } from "./AuditLogsTable";
import type { AuditLogEntry } from "./AuditLogsTableColumns";

const ROWS: AuditLogEntry[] = [
  {
    id: "log-1",
    updated_at: "2026-07-20T12:00:00Z",
    changed_by: "default_user_id",
    changed_by_api_key: "sk-hash-abc",
    action: "created",
    table_name: "LiteLLM_TeamTable",
    object_id: "team-obj-123",
    before_value: {},
    updated_values: { foo: "bar" },
  },
  {
    id: "log-2",
    updated_at: "2026-07-20T11:00:00Z",
    changed_by: "user-42",
    changed_by_api_key: "sk-hash-def",
    action: "deleted",
    table_name: "LiteLLM_UserTable",
    object_id: "user-obj-456",
    before_value: { a: 1 },
    updated_values: {},
  },
];

const FIRST_PAGE: PaginationState = { pageIndex: 0, pageSize: 50 };

function renderTable(overrides: Partial<React.ComponentProps<typeof AuditLogsTable>> = {}, locale = i18n) {
  const props: React.ComponentProps<typeof AuditLogsTable> = {
    data: ROWS,
    rowCount: ROWS.length,
    isLoading: false,
    isRefreshing: false,
    pagination: FIRST_PAGE,
    onPaginationChange: vi.fn(),
    columnFilters: [],
    onColumnFiltersChange: vi.fn(),
    onRefresh: vi.fn(),
    onViewLog: vi.fn(),
    ...overrides,
  };
  render(
    <I18nextProvider i18n={locale}>
      <AuditLogsTable {...props} />
    </I18nextProvider>,
  );
  return props;
}

describe("AuditLogsTable", () => {
  it("localizes known action badges without changing raw audit entries or unknown actions", async () => {
    const locale = i18n.cloneInstance({ forkResourceStore: true });
    locale.addResourceBundle("zh-CN", "translation", zh);
    await locale.changeLanguage("zh-CN");
    const updated = { ...ROWS[1], action: "updated" };
    const unknown = { ...ROWS[1], id: "log-3", action: "custom_action", object_id: "custom-object" };
    const blocked = { ...ROWS[0], id: "log-4", action: "blocked" };
    const unblocked = { ...ROWS[0], id: "log-5", action: "unblocked" };
    const data = [ROWS[0], updated, unknown, blocked, unblocked];
    const props = renderTable({ data, rowCount: data.length }, locale);

    expect(screen.getByText("已创建")).toBeInTheDocument();
    expect(screen.getAllByText(/7月\d+日 \d{2}:\d{2}:00/)).toHaveLength(data.length);
    expect(screen.getByText("已更新")).toBeInTheDocument();
    expect(screen.getByText("custom_action")).toBeInTheDocument();
    expect(screen.getByText("已封禁")).toBeInTheDocument();
    expect(screen.getByText("已解除封禁")).toBeInTheDocument();
    await userEvent.click(screen.getByText(updated.object_id));
    expect(props.onViewLog).toHaveBeenCalledWith(updated);
  });

  it("renders each audit column with the migrated shared cells", () => {
    renderTable();

    // Action -> StatusBadge with a capitalized label
    expect(screen.getByText("Created")).toBeInTheDocument();
    expect(screen.getByText("Deleted")).toBeInTheDocument();
    // Table name -> display mapping
    expect(screen.getByText("Teams")).toBeInTheDocument();
    expect(screen.getByText("Users")).toBeInTheDocument();
    // Changed By -> DefaultProxyAdminTag (default_user_id becomes a labeled tag; other ids stay raw)
    expect(screen.getByText("Default Proxy Admin")).toBeInTheDocument();
    expect(screen.getByText("user-42")).toBeInTheDocument();
    // Object ID + API key hash
    expect(screen.getByText("team-obj-123")).toBeInTheDocument();
    expect(screen.getByText("sk-hash-abc")).toBeInTheDocument();
  });

  it("opens the detail drawer from a plain cell and exposes the accessible row name", async () => {
    const user = userEvent.setup();
    const props = renderTable();
    const row = screen.getByRole("row", { name: "Open audit log Created team-obj-123" });

    await user.click(within(row).getAllByRole("cell")[0]);

    expect(props.onViewLog).toHaveBeenCalledTimes(1);
    expect(props.onViewLog).toHaveBeenCalledWith(ROWS[0]);
  });

  it("opens the audit detail drawer when Enter is pressed on the focused row", async () => {
    const user = userEvent.setup();
    const props = renderTable();
    const row = screen.getByRole("row", { name: "Open audit log Created team-obj-123" });

    row.focus();
    expect(row).toHaveFocus();
    await user.keyboard("{Enter}");

    expect(props.onViewLog).toHaveBeenCalledTimes(1);
    expect(props.onViewLog).toHaveBeenCalledWith(ROWS[0]);
  });

  it("drives the shared footer from the server rowCount and reports page changes", async () => {
    const user = userEvent.setup();
    const onPaginationChange = vi.fn();
    renderTable({ rowCount: 120, onPaginationChange });

    // ceil(120 / 50) = 3 pages, proving rowCount (not data length) feeds the footer
    expect(screen.getByTestId("pagination-page")).toHaveTextContent("Page 1 of 3");

    await user.click(screen.getByTestId("pagination-next"));
    expect(onPaginationChange).toHaveBeenCalledTimes(1);
  });

  it("shows skeleton rows while loading and no data rows", () => {
    renderTable({ isLoading: true, data: [] });

    expect(screen.getAllByTestId("skeleton-row").length).toBeGreaterThan(0);
    expect(screen.queryByText("No audit logs yet")).not.toBeInTheDocument();
  });

  it("uses a distinct empty state for unfiltered vs filtered-empty results", () => {
    const { unmount } = render(
      <AuditLogsTable
        data={[]}
        rowCount={0}
        isLoading={false}
        isRefreshing={false}
        pagination={FIRST_PAGE}
        onPaginationChange={vi.fn()}
        columnFilters={[]}
        onColumnFiltersChange={vi.fn()}
        onRefresh={vi.fn()}
        onViewLog={vi.fn()}
      />,
    );
    expect(screen.getByText("No audit logs yet")).toBeInTheDocument();
    unmount();

    renderTable({ data: [], rowCount: 0, columnFilters: [{ id: "action", value: "created" }] });
    expect(screen.getByText("No matching audit logs")).toBeInTheDocument();
  });

  it("renders the toolbar search box from the search props and forwards typed input", () => {
    const onSearchChange = vi.fn();
    renderTable({ searchValue: "team-", onSearchChange });

    const input = screen.getByPlaceholderText("Search audit logs by ID…");
    expect(input).toHaveValue("team-");

    fireEvent.change(input, { target: { value: "team-7" } });
    expect(onSearchChange).toHaveBeenCalledWith("team-7");
  });

  it("treats an active search as a filter for the empty state", () => {
    const emptySearchResult = { data: [], rowCount: 0, searchValue: "zzz", onSearchChange: vi.fn() };
    renderTable(emptySearchResult);

    expect(screen.getByText("No matching audit logs")).toBeInTheDocument();
  });

  it("renders active filter chips with human-readable labels", () => {
    const filters: ColumnFiltersState = [{ id: "action", value: "created" }];
    renderTable({ columnFilters: filters });

    const chip = screen.getByTestId("filter-chip-action");
    expect(chip).toHaveTextContent("Action:");
    expect(chip).toHaveTextContent("Created");
  });

  it("commits a text filter through the filter drawer and reports it to the parent", async () => {
    const user = userEvent.setup();
    const onColumnFiltersChange = vi.fn();
    renderTable({ onColumnFiltersChange });

    await user.click(screen.getByTestId("datatable-filters-trigger"));
    fireEvent.change(await screen.findByPlaceholderText("Enter object ID…"), { target: { value: "obj-9" } });
    await user.click(screen.getByTestId("filter-drawer-apply"));

    expect(onColumnFiltersChange).toHaveBeenCalledTimes(1);
    const arg = onColumnFiltersChange.mock.calls[0][0];
    const committed = typeof arg === "function" ? arg([]) : arg;
    expect(committed).toEqual([{ id: "object_id", value: "obj-9" }]);
  });

  it("shows the human label on both filter triggers while unfiltered", async () => {
    const user = userEvent.setup();
    renderTable();

    await user.click(screen.getByTestId("datatable-filters-trigger"));
    const [action, table] = await screen.findAllByRole("combobox");

    expect(action).toHaveTextContent("All Actions");
    expect(table).toHaveTextContent("All Tables");
  });

  it("shows the human label on the filter triggers for an applied filter", async () => {
    const user = userEvent.setup();
    renderTable({
      columnFilters: [
        { id: "action", value: "created" },
        { id: "table_name", value: "LiteLLM_TeamTable" },
      ],
    });

    await user.click(screen.getByTestId("datatable-filters-trigger"));
    const [action, table] = await screen.findAllByRole("combobox");

    expect(action).toHaveTextContent("Created");
    expect(table).toHaveTextContent("Teams");
  });
});
