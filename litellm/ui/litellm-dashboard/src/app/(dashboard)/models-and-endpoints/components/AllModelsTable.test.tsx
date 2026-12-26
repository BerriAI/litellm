import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ModelData } from "@/components/model_dashboard/types";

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
      created_by: "operator",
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
  premiumUser: true,
  onModelIdClick: vi.fn(),
  onTeamIdClick: vi.fn(),
  onDeleteClick: vi.fn(),
  onTogglePauseClick: vi.fn(),
  pausingModelId: null,
};

const row = (modelId: string): HTMLElement => {
  const element = document.querySelector(`[data-row-id="${modelId}"]`);
  if (!(element instanceof HTMLElement)) {
    throw new Error(`row ${modelId} not rendered`);
  }
  return element;
};

describe("AllModelsTable", () => {
  it("keeps operational columns visible and makes metadata available through Columns", async () => {
    const user = userEvent.setup();
    render(<AllModelsTable {...baseProps} />);

    for (const header of ["Model Information", "Credentials", "Updated At", "Costs", "Actions"]) {
      expect(screen.getByRole("columnheader", { name: new RegExp(header, "i") })).toBeInTheDocument();
    }

    expect(screen.queryByRole("columnheader", { name: /^status$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: /^source$/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: /^model id$/i })).not.toBeInTheDocument();
    expect(screen.queryByText("DB Model")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^source$/i }));

    expect(await screen.findByRole("columnheader", { name: /^source$/i })).toBeInTheDocument();
    expect(await screen.findByText("DB Model")).toBeInTheDocument();
  });

  it("reports the routing status picked in the Filters drawer", async () => {
    const user = userEvent.setup();
    const onColumnFiltersChange = vi.fn();
    render(<AllModelsTable {...baseProps} onColumnFiltersChange={onColumnFiltersChange} />);

    await user.click(screen.getByTestId("datatable-filters-trigger"));
    await user.click(screen.getByRole("combobox", { name: /filter by status/i }));
    expect(await screen.findByRole("option", { name: "All", exact: true })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "All Statuses" })).not.toBeInTheDocument();
    await user.click(await screen.findByRole("option", { name: "Paused" }));
    await user.click(screen.getByTestId("filter-drawer-apply"));

    const updater = onColumnFiltersChange.mock.calls.at(-1)?.[0];
    const next = typeof updater === "function" ? updater([]) : updater;
    expect(next).toEqual([{ id: "model_info_blocked", value: "paused" }]);
  });

  it("opens the model detail from the model ID cell", async () => {
    const user = userEvent.setup();
    const onModelIdClick = vi.fn();
    render(<AllModelsTable {...baseProps} onModelIdClick={onModelIdClick} />);

    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^model id$/i }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByTestId("model-id-model-1"));

    expect(onModelIdClick).toHaveBeenCalledWith("model-1");
  });

  it("opens the model detail from its name without showing the ID column", async () => {
    const user = userEvent.setup();
    const onModelIdClick = vi.fn();
    render(<AllModelsTable {...baseProps} onModelIdClick={onModelIdClick} />);

    await user.click(screen.getByRole("button", { name: "gpt-4-public" }));

    expect(onModelIdClick).toHaveBeenCalledWith("model-1");
  });

  it("should display the model metadata logo for a gateway-routed model", () => {
    const logoUrl = "https://cdn.example.com/gateway.svg";
    render(
      <AllModelsTable
        {...baseProps}
        data={[
          makeModel({
            model_info: { ...baseProps.data[0].model_info, logo_url: logoUrl },
          }),
        ]}
      />,
    );

    expect(screen.getByRole("img", { name: "openai logo" })).toHaveAttribute("src", logoUrl);
  });

  it("opens the team detail from the team ID cell", async () => {
    const user = userEvent.setup();
    const onTeamIdClick = vi.fn();
    render(<AllModelsTable {...baseProps} onTeamIdClick={onTeamIdClick} />);

    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^team id$/i }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByTestId("model-team-id-model-1"));

    expect(onTeamIdClick).toHaveBeenCalledWith("team-1");
  });

  it("shows a dash when the model has no team", async () => {
    const user = userEvent.setup();
    render(
      <AllModelsTable {...baseProps} data={[makeModel({ model_info: { team_id: "" } as ModelData["model_info"] })]} />,
    );

    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^team id$/i }));
    await user.keyboard("{Escape}");
    expect(within(row("model-1")).getByText("-")).toBeInTheDocument();
    expect(screen.queryByTestId("model-team-id-model-1")).not.toBeInTheDocument();
  });

  it("renders the model name over the litellm model name", () => {
    render(<AllModelsTable {...baseProps} />);

    const cell = screen.getByTestId("model-information-model-1");
    expect(within(cell).getByText("gpt-4-public")).toBeInTheDocument();
    expect(within(cell).getByText("openai/gpt-4")).toBeInTheDocument();
  });

  it("renders a reusable credential by name and falls back to Manual", () => {
    const { rerender } = render(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ litellm_params: { model: "openai/gpt-4", litellm_credential_name: "openai-prod" } })]}
      />,
    );
    expect(screen.getByText("openai-prod")).toBeInTheDocument();
    expect(screen.queryByText("Manual")).not.toBeInTheDocument();

    rerender(<AllModelsTable {...baseProps} data={[makeModel()]} />);
    expect(screen.getByText("Manual")).toBeInTheDocument();
  });

  it("renders the credential's display name with its credential name beneath", () => {
    render(
      <AllModelsTable
        {...baseProps}
        credentialLabels={new Map([["openai-prod", "Prod OpenAI"]])}
        data={[makeModel({ litellm_params: { model: "openai/gpt-4", litellm_credential_name: "openai-prod" } })]}
      />,
    );
    expect(screen.getByText("Prod OpenAI")).toBeInTheDocument();
    expect(screen.getByText("openai-prod")).toBeInTheDocument();
  });

  it("tells apart a credential whose label is another credential's name", () => {
    render(
      <AllModelsTable
        {...baseProps}
        credentialLabels={
          new Map([
            ["openai-prod", "openai-staging"],
            ["openai-staging", "openai-staging"],
          ])
        }
        data={[
          makeModel({ litellm_params: { model: "openai/gpt-4", litellm_credential_name: "openai-prod" } }),
          makeModel({
            model_name: "gpt-4-staging",
            model_info: { id: "staging-id", db_model: true } as ModelData["model_info"],
            litellm_params: { model: "openai/gpt-4", litellm_credential_name: "openai-staging" },
          }),
        ]}
      />,
    );
    expect(screen.getAllByText("openai-staging")).toHaveLength(2);
    expect(screen.getByText("openai-prod")).toBeInTheDocument();
  });

  it("shows 'Defined in config' for a config model and the creator for a DB model", async () => {
    const user = userEvent.setup();
    const { rerender } = render(<AllModelsTable {...baseProps} />);
    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^created by$/i }));
    await user.keyboard("{Escape}");
    expect(screen.getByText("operator")).toBeInTheDocument();

    rerender(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ model_info: { db_model: false } as ModelData["model_info"] })]}
      />,
    );
    expect(screen.getByText("Defined in config")).toBeInTheDocument();
  });

  describe("creator of a DB model whose audit fields are absent", () => {
    const withoutAuditFields = makeModel({
      model_info: { created_by: undefined, created_at: undefined } as ModelData["model_info"],
    });

    const showCreatedByColumn = async () => {
      const user = userEvent.setup();
      await user.click(screen.getByRole("button", { name: /columns/i }));
      await user.click(await screen.findByRole("menuitemcheckbox", { name: /^created by$/i }));
      await user.keyboard("{Escape}");
    };

    it("says the creator is an Enterprise feature on an unlicensed proxy", async () => {
      render(<AllModelsTable {...baseProps} premiumUser={false} data={[withoutAuditFields]} />);
      await showCreatedByColumn();

      expect(screen.getByText("Enterprise feature")).toBeInTheDocument();
      expect(screen.queryByText("Unknown")).not.toBeInTheDocument();
      expect(screen.queryByText("Unknown date")).not.toBeInTheDocument();
    });

    it("shows the creator the proxy returned even when the session still says unlicensed", async () => {
      const withCreator = makeModel({
        model_info: { created_by: "admin@example.com", created_at: undefined } as ModelData["model_info"],
      });
      render(<AllModelsTable {...baseProps} premiumUser={false} data={[withCreator]} />);
      await showCreatedByColumn();

      expect(screen.getByText("admin@example.com")).toBeInTheDocument();
      expect(screen.queryByText("Enterprise feature")).not.toBeInTheDocument();
    });

    it("still reads as unknown on a licensed proxy", async () => {
      render(<AllModelsTable {...baseProps} data={[withoutAuditFields]} />);
      await showCreatedByColumn();

      expect(screen.getByText("Unknown")).toBeInTheDocument();
      expect(screen.getByText("Unknown date")).toBeInTheDocument();
      expect(screen.queryByText("Enterprise feature")).not.toBeInTheDocument();
    });
  });

  it("renders input and output costs and a dash when both are missing", () => {
    const { rerender } = render(<AllModelsTable {...baseProps} />);
    expect(screen.getByText("$30")).toBeInTheDocument();
    expect(screen.getByText("$60")).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: /\$30/ })).toHaveClass("text-right");
    expect(screen.getByRole("columnheader", { name: /costs/i })).toHaveClass("text-right");

    rerender(<AllModelsTable {...baseProps} data={[makeModel({ input_cost: null, output_cost: null })]} />);
    expect(screen.queryByText(/^\$/)).not.toBeInTheDocument();
  });

  it("renders the per-second rate instead of $0.00 token costs for a video model priced per second", () => {
    const { rerender } = render(
      <AllModelsTable
        {...baseProps}
        data={[
          makeModel({
            input_cost: "0.00",
            output_cost: "0.00",
            output_cost_per_second: 0.4,
          }),
        ]}
      />,
    );
    expect(screen.getByText("$0.40/s")).toBeInTheDocument();
    expect(screen.queryByText("$0.00")).not.toBeInTheDocument();

    rerender(
      <AllModelsTable
        {...baseProps}
        data={[
          makeModel({
            input_cost: "0.60",
            output_cost: "0.00",
            output_cost_per_second: 0.015,
          }),
        ]}
      />,
    );
    expect(screen.getByText("$0.60")).toBeInTheDocument();
    expect(screen.getByText("$0.015/s")).toBeInTheDocument();
    expect(screen.queryByText("$0.00")).not.toBeInTheDocument();
  });

  it("renders the input per-second rate for an audio model priced only per second of input", () => {
    const { rerender } = render(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ input_cost: null, output_cost: null, input_cost_per_second: 0.000075 })]}
      />,
    );
    expect(screen.getByRole("cell", { name: "IN$0.000075/s" })).toBeInTheDocument();

    const withZeroOutputRate = {
      input_cost: "0.00",
      output_cost: "0.00",
      input_cost_per_second: 0.0001,
      output_cost_per_second: 0,
    };
    rerender(<AllModelsTable {...baseProps} data={[makeModel(withZeroOutputRate)]} />);
    expect(screen.getByRole("cell", { name: "IN$0.0001/sOUT$0.00/s" })).toBeInTheDocument();
  });

  it("renders the row of a model whose input per-second rate has more leading zeros than a number can show", () => {
    render(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ input_cost: null, output_cost: null, input_cost_per_second: 1e-98 })]}
      />,
    );
    expect(screen.getByRole("cell", { name: `IN$0.${"0".repeat(97)}1/s` })).toBeInTheDocument();
  });

  it("renders one input price for a model with both a token price and an input per-second rate", () => {
    render(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ input_cost: "2.50", output_cost: "10.00", input_cost_per_second: 0.0001 })]}
      />,
    );
    expect(screen.getByRole("cell", { name: "IN$2.50OUT$10.00" })).toBeInTheDocument();
  });

  it("keeps a zero output token price next to an input per-second rate", () => {
    render(
      <AllModelsTable
        {...baseProps}
        data={[makeModel({ input_cost: "0.00", output_cost: "0.00", input_cost_per_second: 0.0001 })]}
      />,
    );
    expect(screen.getByRole("cell", { name: "OUT$0.00IN$0.0001/s" })).toBeInTheDocument();
  });

  it("renders only the output per-second rate of a transcription model, the one it is billed", () => {
    const pricedBothWays = {
      input_cost: "0.00",
      output_cost: "0.00",
      input_cost_per_second: 0.0001,
      output_cost_per_second: 0.0002,
    };
    const transcription = { mode: "audio_transcription" } as ModelData["model_info"];
    const { rerender } = render(
      <AllModelsTable {...baseProps} data={[makeModel({ ...pricedBothWays, model_info: transcription })]} />,
    );
    expect(screen.getByRole("cell", { name: "OUT$0.0002/s" })).toBeInTheDocument();

    rerender(<AllModelsTable {...baseProps} data={[makeModel(pricedBothWays)]} />);
    expect(screen.getByRole("cell", { name: "OUT$0.0002/s" })).toBeInTheDocument();

    const realtime = { mode: "realtime" } as ModelData["model_info"];
    rerender(<AllModelsTable {...baseProps} data={[makeModel({ ...pricedBothWays, model_info: realtime })]} />);
    expect(screen.getByRole("cell", { name: "IN$0.0001/sOUT$0.0002/s" })).toBeInTheDocument();
  });

  it("collapses extra access groups behind a +N more badge", async () => {
    const user = userEvent.setup();
    render(
      <AllModelsTable
        {...baseProps}
        data={[
          makeModel({
            model_info: { access_groups: ["sales-team", "eng-team", "growth"] } as ModelData["model_info"],
          }),
        ]}
      />,
    );

    await user.click(screen.getByRole("button", { name: /columns/i }));
    await user.click(await screen.findByRole("menuitemcheckbox", { name: /^model access group$/i }));
    await user.keyboard("{Escape}");
    expect(screen.getByText("sales-team")).toBeInTheDocument();
    expect(screen.getByText("+2 more")).toBeInTheDocument();
  });

  it("renders the toolbar divider centered rather than stretched to the top of the row", () => {
    const { container } = render(<AllModelsTable {...baseProps} />);

    const separators = container.querySelectorAll('[data-slot="separator"][data-orientation="vertical"]');
    expect(separators).toHaveLength(1);
    expect(separators[0].className).not.toMatch(/self-stretch/);
    expect(separators[0].className).toContain("data-vertical:self-center");
  });

  describe("pause / resume", () => {
    it("renders the toggle on for an active DB model and off for a blocked one", () => {
      const { rerender } = render(<AllModelsTable {...baseProps} />);
      expect(screen.getByTestId("model-pause-toggle-model-1")).toBeChecked();

      rerender(
        <AllModelsTable
          {...baseProps}
          data={[makeModel({ model_info: { blocked: true } as ModelData["model_info"] })]}
        />,
      );
      expect(screen.getByTestId("model-pause-toggle-model-1")).not.toBeChecked();
    });

    it("pauses an active model and resumes a blocked one", async () => {
      const user = userEvent.setup();
      const onTogglePauseClick = vi.fn();
      const { rerender } = render(<AllModelsTable {...baseProps} onTogglePauseClick={onTogglePauseClick} />);

      await user.click(screen.getByTestId("model-pause-toggle-model-1"));
      expect(onTogglePauseClick).toHaveBeenCalledWith("model-1", true);

      onTogglePauseClick.mockClear();
      rerender(
        <AllModelsTable
          {...baseProps}
          onTogglePauseClick={onTogglePauseClick}
          data={[makeModel({ model_info: { blocked: true } as ModelData["model_info"] })]}
        />,
      );

      await user.click(screen.getByTestId("model-pause-toggle-model-1"));
      expect(onTogglePauseClick).toHaveBeenCalledWith("model-1", false);
    });

    it("does not let a non-admin toggle a model", async () => {
      const user = userEvent.setup();
      const onTogglePauseClick = vi.fn();
      render(<AllModelsTable {...baseProps} userRole="Internal User" onTogglePauseClick={onTogglePauseClick} />);

      const toggle = screen.getByTestId("model-pause-toggle-model-1");
      expect(toggle).toHaveAttribute("data-disabled");
      await user.click(toggle);
      expect(onTogglePauseClick).not.toHaveBeenCalled();
    });

    it("does not let a view-only admin toggle a model", async () => {
      const user = userEvent.setup();
      const onTogglePauseClick = vi.fn();
      render(<AllModelsTable {...baseProps} isViewOnly onTogglePauseClick={onTogglePauseClick} />);

      const toggle = screen.getByTestId("model-pause-toggle-model-1");
      expect(toggle).toHaveAttribute("data-disabled");
      await user.click(toggle);
      expect(onTogglePauseClick).not.toHaveBeenCalled();
    });

    it("does not let anyone toggle a config model", async () => {
      const user = userEvent.setup();
      const onTogglePauseClick = vi.fn();
      render(
        <AllModelsTable
          {...baseProps}
          onTogglePauseClick={onTogglePauseClick}
          data={[makeModel({ model_info: { db_model: false } as ModelData["model_info"] })]}
        />,
      );

      const toggle = screen.getByTestId("model-pause-toggle-model-1");
      expect(toggle).toHaveAttribute("data-disabled");
      await user.click(toggle);
      expect(onTogglePauseClick).not.toHaveBeenCalled();
    });

    it("replaces the toggle with a pending indicator while a PATCH is in flight", () => {
      render(<AllModelsTable {...baseProps} pausingModelId="model-1" />);

      expect(screen.getByTestId("model-pause-pending-model-1")).toBeInTheDocument();
      expect(screen.queryByTestId("model-pause-toggle-model-1")).not.toBeInTheDocument();
    });
  });

  describe("delete", () => {
    it("lets an admin delete a DB model", async () => {
      const user = userEvent.setup();
      const onDeleteClick = vi.fn();
      render(<AllModelsTable {...baseProps} userID="someone-else" onDeleteClick={onDeleteClick} />);

      await user.click(screen.getByTestId("model-delete-model-1"));
      expect(onDeleteClick).toHaveBeenCalledWith("model-1");
    });

    it("lets the creator delete their own DB model", async () => {
      const user = userEvent.setup();
      const onDeleteClick = vi.fn();
      render(
        <AllModelsTable {...baseProps} userRole="Internal User" userID="operator" onDeleteClick={onDeleteClick} />,
      );

      await user.click(screen.getByTestId("model-delete-model-1"));
      expect(onDeleteClick).toHaveBeenCalledWith("model-1");
    });

    it("blocks deleting a model the user did not create", async () => {
      const user = userEvent.setup();
      const onDeleteClick = vi.fn();
      render(<AllModelsTable {...baseProps} userRole="Internal User" userID="bob" onDeleteClick={onDeleteClick} />);

      const deleteButton = screen.getByTestId("model-delete-model-1");
      expect(deleteButton).toBeDisabled();
      await user.click(deleteButton);
      expect(onDeleteClick).not.toHaveBeenCalled();
    });

    it("blocks a view-only admin from deleting a DB model they created", async () => {
      const user = userEvent.setup();
      const onDeleteClick = vi.fn();
      render(<AllModelsTable {...baseProps} isViewOnly onDeleteClick={onDeleteClick} />);

      const deleteButton = screen.getByTestId("model-delete-model-1");
      expect(deleteButton).toBeDisabled();
      await user.click(deleteButton);
      expect(onDeleteClick).not.toHaveBeenCalled();
    });

    it("blocks deleting a config model", async () => {
      const user = userEvent.setup();
      const onDeleteClick = vi.fn();
      render(
        <AllModelsTable
          {...baseProps}
          onDeleteClick={onDeleteClick}
          data={[makeModel({ model_info: { db_model: false } as ModelData["model_info"] })]}
        />,
      );

      const deleteButton = screen.getByTestId("model-delete-model-1");
      expect(deleteButton).toBeDisabled();
      await user.click(deleteButton);
      expect(onDeleteClick).not.toHaveBeenCalled();
    });
  });

  describe("toolbar", () => {
    it("wires search, refresh, team, view and model settings", async () => {
      const user = userEvent.setup();
      const onSearchChange = vi.fn();
      const onRefresh = vi.fn();
      const onOpenModelSettings = vi.fn();
      render(
        <AllModelsTable
          {...baseProps}
          onSearchChange={onSearchChange}
          onRefresh={onRefresh}
          onOpenModelSettings={onOpenModelSettings}
        />,
      );

      fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "gpt" } });
      expect(onSearchChange).toHaveBeenCalled();

      await user.click(screen.getByTestId("datatable-refresh"));
      expect(onRefresh).toHaveBeenCalled();

      await user.click(screen.getByTestId("models-settings-trigger"));
      expect(onOpenModelSettings).toHaveBeenCalled();

      expect(screen.getByTestId("models-team-select")).toHaveTextContent("Personal");
      expect(screen.getByTestId("models-view-select")).toHaveTextContent("Current Team Models");
    });

    it("switches the current team", async () => {
      const user = userEvent.setup();
      const onTeamChange = vi.fn();
      render(<AllModelsTable {...baseProps} onTeamChange={onTeamChange} />);

      await user.click(screen.getByTestId("models-team-select"));
      await user.click(await screen.findByRole("option", { name: "Engineering" }));

      expect(onTeamChange).toHaveBeenCalledWith("team-1");
    });

    it("truncates long team options instead of clipping them at the popup edge", async () => {
      const user = userEvent.setup();
      const longLabel = "db29687d-0ca2-4bbe-a0f1-9c5f0f7c2a11";
      render(
        <AllModelsTable
          {...baseProps}
          teamOptions={[
            { value: "personal", label: "Personal" },
            { value: "team-long", label: longLabel },
          ]}
        />,
      );

      await user.click(screen.getByTestId("models-team-select"));

      const option = await screen.findByRole("option", { name: longLabel });
      const label = option.querySelector("[data-slot='select-item-label']");

      expect(label).not.toBeNull();
      expect(label).toHaveClass("truncate");
      expect(label).toHaveAttribute("title", longLabel);
      expect(option).toHaveClass("[&>div]:min-w-0");
    });

    it("runs the full reset from the filter drawer", async () => {
      const user = userEvent.setup();
      const onResetFilters = vi.fn();
      render(<AllModelsTable {...baseProps} onResetFilters={onResetFilters} />);

      await user.click(screen.getByTestId("datatable-filters-trigger"));
      await user.click(await screen.findByTestId("filter-drawer-reset"));

      expect(onResetFilters).toHaveBeenCalled();
    });

    it("renders active filters as removable chips", async () => {
      const user = userEvent.setup();
      const onColumnFiltersChange = vi.fn();
      render(
        <AllModelsTable
          {...baseProps}
          columnFilters={[{ id: "model_name", value: "wildcard" }]}
          onColumnFiltersChange={onColumnFiltersChange}
        />,
      );

      const chip = screen.getByTestId("filter-chip-model_name");
      expect(chip).toHaveTextContent("Public Model Name");
      expect(chip).toHaveTextContent("Wildcard Models (*)");

      await user.click(screen.getByTestId("filter-chip-remove-model_name"));
      expect(onColumnFiltersChange).toHaveBeenCalled();
    });
  });

  it("shows the server row count in the pagination footer", () => {
    render(<AllModelsTable {...baseProps} rowCount={137} />);

    expect(screen.getByTestId("pagination-range")).toHaveTextContent("Showing 1-50 of 137");
  });

  it("shows the empty state when there are no models", () => {
    render(<AllModelsTable {...baseProps} data={[]} rowCount={0} />);

    expect(screen.getByText("No models found")).toBeInTheDocument();
  });
});
