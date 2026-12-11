import { DirectionProvider } from "@base-ui/react/direction-provider";
import type { ColumnDef, ExpandedState, OnChangeFn, PaginationState, VisibilityState } from "@tanstack/react-table";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { DataTable } from "./DataTable";
import { DataTableMultiSortHeader, DataTableSortHeader } from "./DataTableSortHeader";
import { DataTableViewOptions } from "./DataTableViewOptions";
import { chooseSelectOption } from "../../../../tests/test-utils";

interface Person {
  id: string;
  name: string;
  email: string;
  flagged?: boolean;
}

function person(id: string, name: string, flagged = false): Person {
  return { id, name, email: `${name.toLowerCase()}@x.io`, flagged };
}

const names = (): (string | null)[] => screen.getAllByTestId("name-cell").map((el) => el.textContent);

const heightClassesOf = (el: HTMLElement | undefined): string[] =>
  (el?.className ?? "")
    .split(/\s+/)
    .filter((cls) => cls.startsWith("h-"))
    .sort();

const nameCellColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const filterableColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    meta: { title: "Name" },
    filterFn: (row, columnId, value) => row.getValue<string>(columnId) === value,
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const headerCycleColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: ({ column }) => <DataTableSortHeader column={column} title="Name" variant="header-cycle" />,
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const dropdownSortColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: ({ column }) => <DataTableSortHeader column={column} title="Name" variant="dropdown-tristate" />,
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const multiSortColumns: ColumnDef<Person, unknown>[] = [
  {
    id: "spend",
    accessorKey: "name",
    header: ({ table }) => (
      <DataTableMultiSortHeader
        table={table}
        fields={[
          { id: "spend", label: "Spend" },
          { id: "max_budget", label: "Budget" },
        ]}
      />
    ),
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const nameEmailColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
  {
    accessorKey: "email",
    header: "Email",
    cell: ({ row }) => <span>{row.original.email}</span>,
  },
];

const pinnedColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
    meta: { pinned: "left" },
  },
  {
    accessorKey: "email",
    header: "Email",
    cell: ({ row }) => <span>{row.original.email}</span>,
  },
];

const rowClickColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
  {
    id: "actions",
    header: "Actions",
    cell: () => (
      <div>
        <button data-testid="row-button">Act</button>
        <a href="#" data-testid="row-link" onClick={(event) => event.preventDefault()}>
          Link
        </a>
        <input type="checkbox" data-testid="row-checkbox" aria-label="row checkbox" />
        <div data-row-click-exempt data-testid="row-click-exempt">
          Exempt
        </div>
      </div>
    ),
  },
];

const expansionColumns: ColumnDef<Person, unknown>[] = [
  {
    id: "expander",
    header: "",
    cell: ({ row }) => (
      <button data-testid={`expand-${row.id}`} onClick={() => row.toggleExpanded()}>
        toggle
      </button>
    ),
  },
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
];

const numericColumns: ColumnDef<Person, unknown>[] = [
  {
    accessorKey: "name",
    header: "Name",
    cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
  },
  {
    id: "spend",
    header: ({ column }) => <DataTableSortHeader column={column} title="Spend" />,
    meta: { numeric: true },
    cell: () => <span>$1.50</span>,
  },
];

const CHARLIE_ALICE_BOB: Person[] = [person("c", "Charlie"), person("a", "Alice"), person("b", "Bob")];

describe("DataTable numeric columns", () => {
  it("aligns the header and cells of a numeric column to the reading end", () => {
    render(<DataTable data={[person("a", "Alice")]} columns={numericColumns} sortingMode="client" />);

    expect(screen.getByRole("columnheader", { name: "Spend" })).toHaveClass("text-end", "tabular-nums");
    expect(screen.getByRole("cell", { name: "$1.50" })).toHaveClass("text-end", "tabular-nums");
    expect(screen.getByRole("columnheader", { name: "Name" })).not.toHaveClass("text-end");
    expect(screen.getByRole("cell", { name: "Alice" })).not.toHaveClass("text-end");
  });
});

describe("DataTable sorting", () => {
  it("client mode reorders rows when the sort header is clicked", async () => {
    const user = userEvent.setup();
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={headerCycleColumns} sortingMode="client" />);

    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
    await user.click(screen.getByTestId("sort-header-name"));
    expect(names()).toEqual(["Alice", "Bob", "Charlie"]);
  });

  it("server mode fires the callback but never reorders locally", async () => {
    const user = userEvent.setup();
    const onSortingChange = vi.fn();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={headerCycleColumns}
        sortingMode="server"
        sorting={[{ id: "name", desc: false }]}
        onSortingChange={onSortingChange}
      />,
    );

    // sorting state says ascending, but server mode must render data as given
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
    await user.click(screen.getByTestId("sort-header-name"));
    expect(onSortingChange).toHaveBeenCalledTimes(1);
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
  });

  it("dropdown-tristate variant sorts ascending, descending, then resets", async () => {
    const user = userEvent.setup();
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={dropdownSortColumns} sortingMode="client" />);

    await chooseSelectOption(user, screen.getByTestId("sort-trigger-name"), "Ascending", "menuitem");
    expect(names()).toEqual(["Alice", "Bob", "Charlie"]);

    await chooseSelectOption(user, screen.getByTestId("sort-trigger-name"), "Descending", "menuitem");
    expect(names()).toEqual(["Charlie", "Bob", "Alice"]);

    await chooseSelectOption(user, screen.getByTestId("sort-trigger-name"), "Reset", "menuitem");
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
  });

  it("multi-sort header emits the chosen field id (not the column id) as the sort key", async () => {
    const user = userEvent.setup();
    const onSortingChange = vi.fn();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={multiSortColumns}
        sortingMode="server"
        sorting={[]}
        onSortingChange={onSortingChange}
      />,
    );

    await chooseSelectOption(user, screen.getByTestId("sort-trigger-spend"), "Budget descending", "menuitem");
    expect(onSortingChange).toHaveBeenLastCalledWith([{ id: "max_budget", desc: true }]);

    await chooseSelectOption(user, screen.getByTestId("sort-trigger-spend"), "Spend ascending", "menuitem");
    expect(onSortingChange).toHaveBeenLastCalledWith([{ id: "spend", desc: false }]);
  });

  it("multi-sort header reflects the active field and direction, and Reset clears it", async () => {
    const user = userEvent.setup();
    const onSortingChange = vi.fn();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={multiSortColumns}
        sortingMode="server"
        sorting={[{ id: "max_budget", desc: true }]}
        onSortingChange={onSortingChange}
      />,
    );

    await user.click(screen.getByTestId("sort-trigger-spend"));
    // The header trigger shows the active (descending) indicator while sorted by a field it owns.
    expect(screen.getByTestId("sort-trigger-spend").querySelector("[data-sort-indicator='desc']")).not.toBeNull();

    await user.click(await screen.findByText("Reset"));
    expect(onSortingChange).toHaveBeenLastCalledWith([]);
  });
});

describe("DataTable error state", () => {
  it("shows the failure and a Retry button instead of the empty state when the fetch failed", async () => {
    const onRetry = vi.fn();
    render(
      <DataTable
        data={[]}
        columns={numericColumns}
        isError
        errorMessage="Request timed out after 30s"
        onRetry={onRetry}
        noDataMessage="No people"
      />,
    );
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent("Failed to load");
    expect(alert).toHaveTextContent("Request timed out after 30s");
    expect(screen.queryByText("No people")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Retry" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("keeps showing rows it already has when a refetch fails", () => {
    render(<DataTable data={[person("a", "Alice")]} columns={numericColumns} isError />);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByText("Alice")).toBeInTheDocument();
  });
});

describe("DataTable layout", () => {
  it("widens an RTL column when its resize handle is dragged left", () => {
    const columns: ColumnDef<Person>[] = [{ accessorKey: "name", header: "Name", size: 160 }];
    render(
      <DirectionProvider direction="rtl">
        <DataTable data={CHARLIE_ALICE_BOB} columns={columns} enableColumnResizing />
      </DirectionProvider>,
    );
    const column = screen.getByRole("columnheader", { name: "Name" });

    fireEvent.mouseDown(screen.getByTestId("column-resizer-name"), { clientX: 500 });
    fireEvent.mouseMove(document, { clientX: 460 });
    fireEvent.mouseUp(document, { clientX: 460 });

    expect(column).toHaveStyle({ width: "200px" });
  });

  it("stretches the table to fill the container when resizing is on, so hidden columns leave no right-side gap", () => {
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} enableColumnResizing />);

    // width pins the natural column total (horizontal scroll on overflow); minWidth:100% fills the gap on underflow.
    expect(screen.getByRole("table")).toHaveStyle({ minWidth: "100%" });
  });
});

describe("DataTable pagination", () => {
  const fivePeople: Person[] = Array.from({ length: 5 }, (_, i) => person(String(i), `P${i}`));

  it("client mode slices rows and advances pages", async () => {
    const user = userEvent.setup();
    render(<DataTable data={fivePeople} columns={nameCellColumns} paginationMode="client" pageSizeOptions={[2]} />);

    expect(names()).toEqual(["P0", "P1"]);
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-2 of 5");

    await user.click(screen.getByTestId("pagination-next"));
    expect(names()).toEqual(["P2", "P3"]);
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 3-4 of 5");
  });

  it("server mode shows X-Y of Z from rowCount and does NOT slice the given rows", async () => {
    const user = userEvent.setup();
    const onPaginationChange = vi.fn();
    const pageSlice: Person[] = [person("10", "P10"), person("11", "P11"), person("12", "P12")];
    render(
      <DataTable
        data={pageSlice}
        columns={nameCellColumns}
        paginationMode="server"
        pagination={{ pageIndex: 1, pageSize: 10 }}
        rowCount={25}
        onPaginationChange={onPaginationChange}
      />,
    );

    expect(names()).toEqual(["P10", "P11", "P12"]);
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 11-20 of 25");

    await user.click(screen.getByTestId("pagination-next"));
    expect(onPaginationChange).toHaveBeenCalledTimes(1);
  });

  type ServerPageHarnessProps = {
    rowCount: number;
    isLoading?: boolean;
    isError?: boolean;
    initialPageIndex: number;
    onChange: (next: PaginationState) => void;
  };

  function ServerPageHarness({
    rowCount,
    isLoading = false,
    isError = false,
    initialPageIndex,
    onChange,
  }: ServerPageHarnessProps) {
    const [pagination, setPagination] = useState<PaginationState>({ pageIndex: initialPageIndex, pageSize: 10 });
    const handleChange: OnChangeFn<PaginationState> = (updater) => {
      const next = typeof updater === "function" ? updater(pagination) : updater;
      onChange(next);
      setPagination(next);
    };
    return (
      <DataTable
        data={[]}
        columns={nameCellColumns}
        paginationMode="server"
        pagination={pagination}
        onPaginationChange={handleChange}
        rowCount={rowCount}
        isLoading={isLoading}
        isError={isError}
      />
    );
  }

  it("server mode snaps to the last page when rowCount no longer reaches the current page", async () => {
    const onChange = vi.fn();
    render(<ServerPageHarness rowCount={15} initialPageIndex={2} onChange={onChange} />);

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ pageIndex: 1, pageSize: 10 }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 11-15 of 15");
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-next")).toBeDisabled();
  });

  it("server mode falls back to the first page when rowCount drops to zero", async () => {
    const onChange = vi.fn();
    render(<ServerPageHarness rowCount={0} initialPageIndex={2} onChange={onChange} />);

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ pageIndex: 0, pageSize: 10 }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("pagination-range")).toHaveTextContent("No results");
    expect(screen.getByText("Page 1 of 1")).toBeInTheDocument();
    expect(screen.getByTestId("pagination-first")).toBeDisabled();
    expect(screen.getByTestId("pagination-prev")).toBeDisabled();
  });

  it("server mode leaves the page index alone while loading and clamps once the response lands", async () => {
    const onChange = vi.fn();
    const { rerender } = render(<ServerPageHarness rowCount={0} isLoading initialPageIndex={2} onChange={onChange} />);

    expect(screen.getByText("Page 3 of 1")).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onChange).not.toHaveBeenCalled();

    rerender(<ServerPageHarness rowCount={15} initialPageIndex={2} onChange={onChange} />);

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ pageIndex: 1, pageSize: 10 }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
  });

  it("server mode keeps a deep-linked page when the fetch failed, instead of snapping to page 1 on rowCount 0", async () => {
    const onChange = vi.fn();
    render(<ServerPageHarness rowCount={0} isError initialPageIndex={2} onChange={onChange} />);

    expect(screen.getByText("Page 3 of 1")).toBeInTheDocument();
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onChange).not.toHaveBeenCalled();
  });

  type ClientPageHarnessProps = {
    data: Person[];
    isLoading?: boolean;
    initialPageIndex: number;
    onChange: (next: PaginationState) => void;
  };

  function ClientPageHarness({ data, isLoading = false, initialPageIndex, onChange }: ClientPageHarnessProps) {
    const [pagination, setPagination] = useState<PaginationState>({ pageIndex: initialPageIndex, pageSize: 2 });
    const handleChange: OnChangeFn<PaginationState> = (updater) => {
      const next = typeof updater === "function" ? updater(pagination) : updater;
      onChange(next);
      setPagination(next);
    };
    return (
      <DataTable
        data={data}
        columns={nameCellColumns}
        paginationMode="client"
        pageSizeOptions={[2]}
        pagination={pagination}
        onPaginationChange={handleChange}
        isLoading={isLoading}
      />
    );
  }

  it("client mode keeps a controlled page when rows arrive after loading and when they are refetched", async () => {
    const onChange = vi.fn();
    const { rerender } = render(<ClientPageHarness data={[]} isLoading initialPageIndex={1} onChange={onChange} />);

    rerender(<ClientPageHarness data={fivePeople} initialPageIndex={1} onChange={onChange} />);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(names()).toEqual(["P2", "P3"]);

    rerender(<ClientPageHarness data={[...fivePeople]} initialPageIndex={1} onChange={onChange} />);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(names()).toEqual(["P2", "P3"]);
    expect(onChange).not.toHaveBeenCalled();
  });

  it("client mode snaps a controlled page past the end back to the last page", async () => {
    const onChange = vi.fn();
    render(<ClientPageHarness data={fivePeople} initialPageIndex={5} onChange={onChange} />);

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ pageIndex: 2, pageSize: 2 }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(names()).toEqual(["P4"]);
  });

  it("client mode leaves a controlled page alone while there are no rows to page through", async () => {
    const onChange = vi.fn();
    render(<ClientPageHarness data={[]} initialPageIndex={3} onChange={onChange} />);

    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onChange).not.toHaveBeenCalled();
  });

  it("client mode without a controlled page still returns to the first page when the rows change", async () => {
    const user = userEvent.setup();
    const { rerender } = render(
      <DataTable data={fivePeople} columns={nameCellColumns} paginationMode="client" pageSizeOptions={[2]} />,
    );

    await user.click(screen.getByTestId("pagination-next"));
    expect(names()).toEqual(["P2", "P3"]);

    rerender(
      <DataTable data={[...fivePeople]} columns={nameCellColumns} paginationMode="client" pageSizeOptions={[2]} />,
    );
    await waitFor(() => expect(names()).toEqual(["P0", "P1"]));
  });

  it("server mode resumes clamping once the error clears and a real rowCount arrives", async () => {
    const onChange = vi.fn();
    const { rerender } = render(<ServerPageHarness rowCount={0} isError initialPageIndex={2} onChange={onChange} />);

    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(onChange).not.toHaveBeenCalled();

    rerender(<ServerPageHarness rowCount={15} initialPageIndex={2} onChange={onChange} />);

    await waitFor(() => expect(onChange).toHaveBeenCalledWith({ pageIndex: 1, pageSize: 10 }));
    expect(onChange).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Page 2 of 2")).toBeInTheDocument();
  });
});

describe("DataTable filtering", () => {
  it("client mode filters rows by columnFilters", () => {
    const { rerender } = render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={filterableColumns}
        filterMode="client"
        columnFilters={[]}
        onColumnFiltersChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);

    rerender(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={filterableColumns}
        filterMode="client"
        columnFilters={[{ id: "name", value: "Alice" }]}
        onColumnFiltersChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Alice"]);
  });

  it("client global filter matches substrings across columns", () => {
    const { rerender } = render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameEmailColumns}
        filterMode="client"
        globalFilter=""
        onGlobalFilterChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);

    rerender(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameEmailColumns}
        filterMode="client"
        globalFilter="ali"
        onGlobalFilterChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Alice"]);
  });

  it("client global filter searches an opted-in column even when the first row has no value", () => {
    const nicknameColumns: ColumnDef<Person, unknown>[] = [
      ...nameEmailColumns,
      {
        id: "nickname",
        accessorFn: (row) => (row.id === "b" ? "Bobby" : undefined),
        enableGlobalFilter: true,
        header: "Nickname",
      },
    ];
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nicknameColumns}
        filterMode="client"
        globalFilter="bobby"
        onGlobalFilterChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Bob"]);
  });

  it("server mode never filters locally even when columnFilters is set", () => {
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={filterableColumns}
        filterMode="server"
        columnFilters={[{ id: "name", value: "Alice" }]}
        onColumnFiltersChange={vi.fn()}
      />,
    );
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
  });
});

describe("DataTable loading", () => {
  it("renders skeleton rows while loading and real rows once loaded", () => {
    const { rerender } = render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} isLoading />);
    expect(screen.getAllByTestId("skeleton-row").length).toBeGreaterThan(0);
    expect(screen.queryByTestId("name-cell")).not.toBeInTheDocument();

    rerender(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} />);
    expect(screen.queryAllByTestId("skeleton-row")).toHaveLength(0);
    expect(names()).toEqual(["Charlie", "Alice", "Bob"]);
  });

  it("gives compact skeleton rows the same height as loaded rows so loading does not shrink the table", () => {
    const { rerender } = render(
      <DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} size="compact" isLoading />,
    );
    const skeletonHeight = heightClassesOf(screen.getAllByRole("row").at(-1));

    rerender(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} size="compact" />);
    const loadedHeight = heightClassesOf(screen.getByRole("row", { name: /Charlie/ }));

    expect(loadedHeight).not.toEqual([]);
    expect(skeletonHeight).toEqual(loadedHeight);
  });

  it("does not force the compact height on default-size skeleton rows", () => {
    const { rerender } = render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} isLoading />);
    const skeletonHeight = heightClassesOf(screen.getAllByRole("row").at(-1));

    rerender(<DataTable data={CHARLIE_ALICE_BOB} columns={nameCellColumns} size="compact" isLoading />);
    expect(heightClassesOf(screen.getAllByRole("row").at(-1))).not.toEqual(skeletonHeight);
  });

  it("varies skeleton shape and width per column instead of one fixed bar", () => {
    const columns: ColumnDef<Person, unknown>[] = [
      { accessorKey: "name", header: "Name", meta: { skeleton: "twoLine" }, cell: () => null },
      { accessorKey: "email", header: "Email", cell: () => null },
    ];
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={columns} isLoading />);

    const firstRow = screen.getAllByTestId("skeleton-row").at(0);
    expect(firstRow).toBeDefined();
    const bars = Array.from(firstRow?.querySelectorAll('[data-slot="skeleton"]') ?? []);

    // twoLine column contributes a main + sub bar (2); the text column contributes 1
    expect(bars).toHaveLength(3);
    // per-column widths differ instead of every cell sharing one fixed width
    expect(new Set(bars.map((bar) => bar.className)).size).toBeGreaterThan(1);
  });

  it("renders shape-specific skeletons for badge, chips, and meter columns", () => {
    const columns: ColumnDef<Person, unknown>[] = [
      { id: "badge", header: "Badge", meta: { skeleton: "badge" }, cell: () => null },
      { id: "chips", header: "Chips", meta: { skeleton: "chips" }, cell: () => null },
      { id: "meter", header: "Meter", meta: { skeleton: "meter" }, cell: () => null },
    ];
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={columns} isLoading />);

    const firstRow = screen.getAllByTestId("skeleton-row").at(0);
    const cells = Array.from(firstRow?.querySelectorAll("td") ?? []);
    const barsIn = (cell: Element | undefined) => cell?.querySelectorAll('[data-slot="skeleton"]').length ?? 0;

    // badge = a single pill, chips = three pills, meter = value bar + track bar
    expect(barsIn(cells[0])).toBe(1);
    expect(cells[0]?.querySelector('[data-slot="skeleton"]')?.className).toContain("rounded-full");
    expect(barsIn(cells[1])).toBe(3);
    expect(barsIn(cells[2])).toBe(2);
  });

  it("uses a column's renderSkeleton override when provided", () => {
    const columns: ColumnDef<Person, unknown>[] = [
      {
        id: "custom",
        header: "Custom",
        meta: { renderSkeleton: () => <div data-testid="custom-skeleton">loading</div> },
        cell: () => null,
      },
    ];
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={columns} isLoading />);
    expect(screen.getAllByTestId("custom-skeleton").length).toBeGreaterThan(0);
  });
});

describe("DataTable column visibility", () => {
  it("hides a column when toggled off in the view-options menu", async () => {
    const user = userEvent.setup();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameEmailColumns}
        toolbar={(table) => <DataTableViewOptions table={table} />}
      />,
    );

    expect(screen.getByRole("columnheader", { name: "Email" })).toBeInTheDocument();
    await user.click(screen.getByTestId("view-options-trigger"));
    await user.click(await screen.findByTestId("view-option-email"));
    await waitFor(() => expect(screen.queryByRole("columnheader", { name: "Email" })).not.toBeInTheDocument());

    await user.click(screen.getByTestId("view-option-email"));
    expect(await screen.findByRole("columnheader", { name: "Email" })).toBeInTheDocument();
  });

  it("omits columns that opt out of hiding from the menu", async () => {
    const user = userEvent.setup();
    const columns: ColumnDef<Person, unknown>[] = [
      {
        accessorKey: "name",
        header: "Name",
        enableHiding: false,
        cell: ({ row }) => <span data-testid="name-cell">{row.original.name}</span>,
      },
      {
        accessorKey: "email",
        header: "Email",
        cell: ({ row }) => <span>{row.original.email}</span>,
      },
    ];
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={columns}
        toolbar={(table) => <DataTableViewOptions table={table} />}
      />,
    );

    await user.click(screen.getByTestId("view-options-trigger"));
    expect(await screen.findByTestId("view-option-email")).toBeInTheDocument();
    expect(screen.queryByTestId("view-option-name")).not.toBeInTheDocument();
  });

  it("uncontrolled mode seeds hidden columns from defaultColumnVisibility and still toggles internally", async () => {
    const user = userEvent.setup();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameEmailColumns}
        defaultColumnVisibility={{ email: false }}
        toolbar={(table) => <DataTableViewOptions table={table} />}
      />,
    );

    expect(screen.queryByRole("columnheader", { name: "Email" })).not.toBeInTheDocument();
    await user.click(screen.getByTestId("view-options-trigger"));
    await user.click(await screen.findByTestId("view-option-email"));
    expect(await screen.findByRole("columnheader", { name: "Email" })).toBeInTheDocument();
  });

  it("controlled mode hides columns from the prop and reports toggles without changing them locally", async () => {
    const user = userEvent.setup();
    const onColumnVisibilityChange = vi.fn<OnChangeFn<VisibilityState>>();
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameEmailColumns}
        columnVisibility={{ email: false }}
        onColumnVisibilityChange={onColumnVisibilityChange}
        toolbar={(table) => <DataTableViewOptions table={table} />}
      />,
    );

    expect(screen.queryByRole("columnheader", { name: "Email" })).not.toBeInTheDocument();
    await user.click(screen.getByTestId("view-options-trigger"));
    await user.click(await screen.findByTestId("view-option-email"));

    expect(onColumnVisibilityChange).toHaveBeenCalledTimes(1);
    const updater = onColumnVisibilityChange.mock.calls[0]?.[0];
    const next = typeof updater === "function" ? updater({ email: false }) : updater;
    expect(next).toEqual({ email: true });
    expect(screen.queryByRole("columnheader", { name: "Email" })).not.toBeInTheDocument();
  });

  it("controlled mode reveals the column once the parent applies the reported change", async () => {
    const user = userEvent.setup();
    const Harness = () => {
      const [columnVisibility, setColumnVisibility] = useState<VisibilityState>({ email: false });
      return (
        <DataTable
          data={CHARLIE_ALICE_BOB}
          columns={nameEmailColumns}
          columnVisibility={columnVisibility}
          onColumnVisibilityChange={setColumnVisibility}
          toolbar={(table) => <DataTableViewOptions table={table} />}
        />
      );
    };
    render(<Harness />);

    expect(screen.queryByRole("columnheader", { name: "Email" })).not.toBeInTheDocument();
    await user.click(screen.getByTestId("view-options-trigger"));
    await user.click(await screen.findByTestId("view-option-email"));
    expect(await screen.findByRole("columnheader", { name: "Email" })).toBeInTheDocument();
  });
});

describe("DataTable pinned columns", () => {
  it("applies sticky positioning to a pinned column only", () => {
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={pinnedColumns} />);

    expect(screen.getByRole("columnheader", { name: "Name" })).toHaveStyle("position: sticky; inset-inline-start: 0px");
    expect(screen.getByRole("columnheader", { name: "Email" })).not.toHaveStyle({ position: "sticky" });
  });
});

describe("DataTable row activation", () => {
  it("fires onRowClick exactly once from a plain cell but not from interactive elements", async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={rowClickColumns}
        onRowClick={onRowClick}
        getRowLabel={(row) => `Open person ${row.name}`}
      />,
    );

    await user.click(screen.getByTestId("name-cell"));
    expect(onRowClick).toHaveBeenCalledTimes(1);
    expect(onRowClick).toHaveBeenCalledWith(expect.objectContaining({ id: "a" }));

    await user.click(screen.getByTestId("row-button"));
    expect(onRowClick).toHaveBeenCalledTimes(1);

    await user.click(screen.getByTestId("row-link"));
    expect(onRowClick).toHaveBeenCalledTimes(1);

    await user.click(screen.getByTestId("row-checkbox"));
    expect(onRowClick).toHaveBeenCalledTimes(1);

    await user.click(screen.getByTestId("row-click-exempt"));
    expect(onRowClick).toHaveBeenCalledTimes(1);
  });

  it("keeps a drag-selection inside a cell instead of opening the row", async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={rowClickColumns}
        onRowClick={onRowClick}
        getRowLabel={(row) => `Open person ${row.name}`}
      />,
    );
    const cell = screen.getByTestId("name-cell");

    await user.pointer([
      { keys: "[MouseLeft>]", target: cell, offset: 0 },
      { target: cell, offset: 5 },
      { keys: "[/MouseLeft]", target: cell, offset: 5 },
    ]);

    expect(window.getSelection()?.toString()).toBe("Alice");
    expect(onRowClick).not.toHaveBeenCalled();
  });

  it("activates a focused row with Enter and Space and exposes its accessible label", async () => {
    const user = userEvent.setup();
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={rowClickColumns}
        onRowClick={onRowClick}
        getRowLabel={(row) => `Open person ${row.name}`}
      />,
    );

    const row = screen.getByRole("row", { name: "Open person Alice" });
    expect(row).toHaveAttribute("tabindex", "0");
    row.focus();
    expect(row).toHaveFocus();

    await user.keyboard("{Enter}");
    expect(onRowClick).toHaveBeenCalledTimes(1);
    expect(onRowClick).toHaveBeenCalledWith(expect.objectContaining({ id: "a" }));

    await user.keyboard(" ");
    expect(onRowClick).toHaveBeenCalledTimes(2);
  });

  it("does not activate the row when Enter starts on an inner button", () => {
    const onRowClick = vi.fn();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={rowClickColumns}
        onRowClick={onRowClick}
        getRowLabel={(row) => `Open person ${row.name}`}
      />,
    );

    fireEvent.keyDown(screen.getByTestId("row-button"), { key: "Enter", code: "Enter" });

    expect(onRowClick).not.toHaveBeenCalled();
  });

  it("keeps rows without row activation unfocusable, unlabeled, and inactive", async () => {
    const user = userEvent.setup();
    render(<DataTable data={[person("a", "Alice")]} columns={rowClickColumns} />);

    const row = screen.getByText("Alice").closest("tr");
    expect(row).not.toHaveAttribute("tabindex");
    expect(row).not.toHaveAttribute("aria-label");

    await user.click(screen.getByText("Alice"));
    fireEvent.keyDown(row as HTMLTableRowElement, { key: "Enter", code: "Enter" });
    expect(row).not.toHaveFocus();
  });
});

describe("DataTable expansion", () => {
  const subComponent = ({ row }: { row: { original: Person } }) => (
    <div data-testid="sub-row">details for {row.original.name}</div>
  );

  it("toggles the sub-row in uncontrolled mode", async () => {
    const user = userEvent.setup();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={expansionColumns}
        getRowId={(row) => row.id}
        getRowCanExpand={() => true}
        renderSubComponent={subComponent}
      />,
    );

    expect(screen.queryByTestId("sub-row")).not.toBeInTheDocument();
    await user.click(screen.getByTestId("expand-a"));
    expect(screen.getByTestId("sub-row")).toBeInTheDocument();
    await user.click(screen.getByTestId("expand-a"));
    expect(screen.queryByTestId("sub-row")).not.toBeInTheDocument();
  });

  it("toggles the sub-row in controlled mode driven by parent state", async () => {
    const user = userEvent.setup();
    const Harness = () => {
      const [expanded, setExpanded] = useState<ExpandedState>({});
      return (
        <DataTable
          data={[person("a", "Alice")]}
          columns={expansionColumns}
          getRowId={(row) => row.id}
          expanded={expanded}
          onExpandedChange={setExpanded}
          getRowCanExpand={() => true}
          renderSubComponent={subComponent}
        />
      );
    };
    render(<Harness />);

    expect(screen.queryByTestId("sub-row")).not.toBeInTheDocument();
    await user.click(screen.getByTestId("expand-a"));
    expect(screen.getByTestId("sub-row")).toBeInTheDocument();
    await user.click(screen.getByTestId("expand-a"));
    expect(screen.queryByTestId("sub-row")).not.toBeInTheDocument();
  });

  it("stays collapsed in controlled mode when the parent ignores the change", async () => {
    const user = userEvent.setup();
    const onExpandedChange = vi.fn();
    render(
      <DataTable
        data={[person("a", "Alice")]}
        columns={expansionColumns}
        getRowId={(row) => row.id}
        expanded={{}}
        onExpandedChange={onExpandedChange}
        getRowCanExpand={() => true}
        renderSubComponent={subComponent}
      />,
    );

    await user.click(screen.getByTestId("expand-a"));
    expect(onExpandedChange).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("sub-row")).not.toBeInTheDocument();
  });
});

describe("DataTable row styling and footer", () => {
  it("applies rowClassName to the matching row only", () => {
    const data = [person("a", "Alice", true), person("b", "Bob", false)];
    render(
      <DataTable
        data={data}
        columns={nameCellColumns}
        getRowId={(row) => row.id}
        rowClassName={(row) => (row.original.flagged ? "flagged-row" : "")}
      />,
    );

    expect(screen.getByRole("row", { name: /Alice/ })).toHaveClass("flagged-row");
    expect(screen.getByRole("row", { name: /Bob/ })).not.toHaveClass("flagged-row");
  });

  it("renders the footer slot inside a tfoot element", () => {
    render(
      <DataTable
        data={CHARLIE_ALICE_BOB}
        columns={nameCellColumns}
        footer={() => (
          <tr data-testid="footer-row">
            <td>Total: 3</td>
          </tr>
        )}
      />,
    );

    const rowGroups = screen.getAllByRole("rowgroup");
    expect(within(rowGroups.at(-1) as HTMLElement).getByText("Total: 3")).toBeInTheDocument();
  });
});

describe("DataTable layout", () => {
  it("exposes resize handles with stable selectors only when resizing is enabled", () => {
    const { rerender } = render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameEmailColumns} enableColumnResizing />);
    expect(screen.getByTestId("column-resizer-name")).toBeInTheDocument();
    expect(screen.getByTestId("column-resizer-email")).toBeInTheDocument();

    rerender(<DataTable data={CHARLIE_ALICE_BOB} columns={nameEmailColumns} />);
    expect(screen.queryByTestId("column-resizer-name")).not.toBeInTheDocument();
  });

  it("makes the header sticky and constrains body height when maxBodyHeight is set", () => {
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameEmailColumns} maxBodyHeight={240} />);
    const scroller = screen.getByTestId("data-table-scroller");
    expect(scroller).toHaveStyle({ maxHeight: "240px" });
    expect(scroller).toHaveClass("overflow-auto");
    expect(scroller).toHaveClass("[&_[data-slot=table-container]]:overflow-visible");
    expect(screen.getByTestId("data-table-head")).toHaveClass("sticky", "bg-background");
  });

  it("leaves the default layout untouched when neither height mode is set", () => {
    render(<DataTable data={CHARLIE_ALICE_BOB} columns={nameEmailColumns} />);
    const scroller = screen.getByTestId("data-table-scroller");

    expect(scroller).toHaveClass("overflow-x-auto");
    expect(scroller).not.toHaveClass("min-h-0");
    expect(scroller).toHaveStyle({ maxHeight: "" });
    expect(screen.getByTestId("data-table-frame")).not.toHaveClass("flex-col");
    expect(screen.getByTestId("data-table-head")).not.toHaveClass("sticky", "bg-background");
  });
});
