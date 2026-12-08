import { OnChangeFn, PaginationState } from "@tanstack/react-table";
import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";

import { ModelData } from "@/components/model_dashboard/types";

import { renderWithProviders } from "../../../../../tests/test-utils";
import { AllModelsTable } from "./AllModelsTable";

const makeModel = (overrides: Partial<ModelData> = {}): ModelData =>
  ({
    model_name: "gpt-4-public",
    litellm_model_name: "openai/gpt-4",
    provider: "openai",
    input_cost: "30",
    output_cost: "60",
    max_tokens: 8192,
    max_input_tokens: 8192,
    litellm_params: { model: "openai/gpt-4" },
    cleanedLitellmParams: {},
    ...overrides,
    model_info: {
      id: "model-1",
      created_at: "2024-01-02T00:00:00Z",
      updated_at: "2024-03-04T00:00:00Z",
      created_by: "alice",
      team_id: "team-1",
      db_model: true,
      access_groups: null,
      ...(overrides.model_info ?? {}),
    },
  }) as ModelData;

const baseProps = {
  data: [makeModel()],
  rowCount: 1,
  isLoading: false,
  isRefreshing: false,
  onRefresh: vi.fn(),
  sorting: [],
  onSortingChange: vi.fn(),
  pagination: { pageIndex: 0, pageSize: 50 },
  onPaginationChange: vi.fn(),
  columnFilters: [],
  onColumnFiltersChange: vi.fn(),
  onResetFilters: vi.fn(),
  searchValue: "",
  onSearchChange: vi.fn(),
  teamOptions: [
    { value: "personal", label: "Personal" },
    { value: "team-1", label: "Engineering" },
  ],
  selectedTeamValue: "personal",
  onTeamChange: vi.fn(),
  isLoadingTeams: false,
  viewMode: "current_team" as const,
  onViewModeChange: vi.fn(),
  onOpenModelSettings: vi.fn(),
  availableModelGroups: ["gpt-4", "gpt-3.5-turbo"],
  availableModelAccessGroups: ["sales-team"],
  userRole: "Admin",
  userID: "alice",
  isViewOnly: false,
  onModelIdClick: vi.fn(),
  onTeamIdClick: vi.fn(),
  onDeleteClick: vi.fn(),
  onTogglePauseClick: vi.fn(),
  pausingModelId: null,
};

describe("AllModelsTable pagination", () => {
  it("offers 100 rows per page and pages the server query by that size", async () => {
    const user = userEvent.setup();
    const onPageSizeChange = vi.fn();

    function Harness() {
      const [pagination, setPagination] = useState<PaginationState>({ pageIndex: 0, pageSize: 50 });
      const handlePaginationChange: OnChangeFn<PaginationState> = (updater) => {
        const next = typeof updater === "function" ? updater(pagination) : updater;
        onPageSizeChange(next.pageSize);
        setPagination(next);
      };
      return (
        <AllModelsTable
          {...baseProps}
          rowCount={226}
          pagination={pagination}
          onPaginationChange={handlePaginationChange}
        />
      );
    }

    renderWithProviders(<Harness />);

    await user.click(screen.getByTestId("pagination-page-size"));
    await user.click(await screen.findByRole("option", { name: "100" }));

    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-100 of 226");
    expect(onPageSizeChange).toHaveBeenLastCalledWith(100);
  });
});
