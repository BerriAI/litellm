import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { beforeEach, describe, expect, it, vi, type Mock } from "vitest";

vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useInfiniteTeams: () => ({
    data: {
      pages: [
        {
          teams: [
            { team_id: "team-alpha", team_alias: "Alpha" },
            { team_id: "team-beta", team_alias: "Beta" },
          ],
        },
      ],
    },
    fetchNextPage: vi.fn(),
    hasNextPage: false,
    isFetchingNextPage: false,
    isLoading: false,
  }),
}));

vi.mock("@/components/ModelSelect/ModelSelect", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/components/ModelSelect/ModelSelect")>();
  return {
    MODEL_SENTINEL_OPTIONS: actual.MODEL_SENTINEL_OPTIONS,
    ModelSelect: ({ onChange }: { onChange: (values: string[]) => void }) => (
      <button type="button" onClick={() => onChange(["all-proxy-models"])}>
        set-models
      </button>
    ),
  };
});

import { toast } from "@/lib/toast";

import { DefaultUserSettingsForm } from "./DefaultUserSettingsForm";
import type { InternalUserSettings } from "./mapper";

const POSSIBLE_UI_ROLES = {
  internal_user: { ui_label: "Internal User", description: "create and view own keys" },
  internal_user_viewer: { ui_label: "Internal Viewer", description: "view own keys" },
  proxy_admin: { ui_label: "Admin", description: "all permissions" },
};

const SETTINGS: InternalUserSettings = {
  values: {
    user_role: "internal_user",
    max_budget: 100,
    budget_duration: "30d",
    tpm_limit: 2400,
    rpm_limit: 60,
    max_parallel_requests: 5,
    models: ["gpt-5.2"],
    teams: [{ team_id: "team-alpha", max_budget_in_team: 25, user_role: "user" }],
  },
  field_schema: {},
};

const SAVED_BODY = {
  user_role: "internal_user",
  max_budget: 100,
  budget_duration: "30d",
  tpm_limit: 2400,
  rpm_limit: 60,
  max_parallel_requests: 5,
  models: ["gpt-5.2"],
  model_max_budget: null,
  teams: [{ team_id: "team-alpha", max_budget_in_team: 25, user_role: "user" }],
};

const renderForm = (overrides?: {
  fetchSettings?: Mock;
  updateSettings?: Mock;
  possibleUIRoles?: typeof POSSIBLE_UI_ROLES | null;
}) => {
  const fetchSettings = overrides?.fetchSettings ?? vi.fn().mockResolvedValue(SETTINGS);
  const updateSettings = overrides?.updateSettings ?? vi.fn().mockResolvedValue(undefined);
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });

  render(
    <QueryClientProvider client={queryClient}>
      <DefaultUserSettingsForm
        possibleUIRoles={overrides?.possibleUIRoles === undefined ? POSSIBLE_UI_ROLES : overrides.possibleUIRoles}
        fetchSettings={fetchSettings}
        updateSettings={updateSettings}
      />
    </QueryClientProvider>,
  );

  return { fetchSettings, updateSettings };
};

const saveButton = async () => await screen.findByRole("button", { name: "Save Changes" });

const viewRow = (label: string, value: string) =>
  screen.getByText((_content, element) => element?.textContent === `${label}${value}`);

const enterEditMode = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
};

describe("DefaultUserSettingsForm", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("labels the configured role even when available roles have not loaded", async () => {
    renderForm({
      possibleUIRoles: null,
      fetchSettings: vi.fn().mockResolvedValue({
        ...SETTINGS,
        values: { ...SETTINGS.values, user_role: "internal_user_viewer" },
      }),
    });

    expect(await screen.findByText("Internal User Viewer")).toBeInTheDocument();
  });

  it("shows a read-only summary until Edit Settings is clicked", async () => {
    renderForm();

    expect(await screen.findByText("Internal User")).toBeInTheDocument();
    expect(screen.getByText("100")).toBeInTheDocument();
    expect(viewRow("TPM Limit", "2400")).toBeInTheDocument();
    expect(viewRow("RPM Limit", "60")).toBeInTheDocument();
    expect(screen.getByText("5")).toBeInTheDocument();
    expect(screen.getByText("monthly")).toBeInTheDocument();
    expect(screen.getByText("gpt-5.2")).toBeInTheDocument();
    expect(screen.getByText(/team-alpha/)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Changes" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("Max Budget (USD)")).not.toBeInTheDocument();
  });

  it("labels model sentinels in the read-only summary", async () => {
    renderForm({
      fetchSettings: vi
        .fn()
        .mockResolvedValue({ ...SETTINGS, values: { ...SETTINGS.values, models: ["all-proxy-models"] } }),
    });

    expect(await screen.findByText("All Proxy Models")).toBeInTheDocument();
  });

  it("disables Save until the loaded settings are edited", async () => {
    const user = userEvent.setup();
    renderForm();

    await enterEditMode(user);

    expect(await saveButton()).toBeDisabled();
  });

  it("shows an error instead of the form when the settings cannot be loaded", async () => {
    renderForm({ fetchSettings: vi.fn().mockRejectedValue(new Error("nope")) });

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not load the default user settings.");
    expect(screen.queryByRole("button", { name: "Edit Settings" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Changes" })).not.toBeInTheDocument();
  });

  it("sends every field on save, not only the edited one", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.type(screen.getByLabelText("Max Budget (USD)"), "250");
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, max_budget: 250 });
  });

  it("keeps per-model budgets the form has no field for when the other settings are saved", async () => {
    const user = userEvent.setup();
    const perModelBudgets = { "gpt-5.2": { max_budget: 10, budget_duration: "30d" } };
    const { updateSettings } = renderForm({
      fetchSettings: vi
        .fn()
        .mockResolvedValue({ ...SETTINGS, values: { ...SETTINGS.values, model_max_budget: perModelBudgets } }),
    });

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.type(screen.getByLabelText("Max Budget (USD)"), "250");
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, max_budget: 250, model_max_budget: perModelBudgets });
  });

  it("saves a sub-cent budget the browser would veto under a 0.01 step", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    const budget: HTMLInputElement = await screen.findByLabelText("Max Budget (USD)");
    await user.clear(budget);
    await user.type(budget, "0.001");

    const teamBudget: HTMLInputElement = screen.getByLabelText("Max Budget in Team (USD)");
    await user.clear(teamBudget);
    await user.type(teamBudget, "0.002");

    // jsdom never blocks the submit itself, so assert the constraint the real browser
    // enforces before handleSubmit ever runs
    expect(budget.checkValidity()).toBe(true);
    expect(teamBudget.checkValidity()).toBe(true);

    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({
      ...SAVED_BODY,
      max_budget: 0.001,
      teams: [{ team_id: "team-alpha", max_budget_in_team: 0.002, user_role: "user" }],
    });
  });

  it.each([
    { typed: "10", sent: 10 },
    { typed: "0", sent: 0 },
    { typed: "", sent: null },
  ])("saves a default max parallel requests of '$typed' as $sent", async ({ typed, sent }) => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    const maxParallelRequests = screen.getByRole("spinbutton", { name: "Max Parallel Requests" });
    expect(maxParallelRequests).toHaveValue(5);
    fireEvent.change(maxParallelRequests, { target: { value: typed } });
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, max_parallel_requests: sent }));
  });

  it.each([
    { tpm: "5000", rpm: "100", sentTpm: 5000, sentRpm: 100 },
    { tpm: "", rpm: "", sentTpm: null, sentRpm: null },
  ])("saves default TPM '$tpm' and RPM '$rpm' as $sentTpm and $sentRpm", async ({ tpm, rpm, sentTpm, sentRpm }) => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    const tpmLimit = screen.getByRole("spinbutton", { name: "TPM Limit" });
    const rpmLimit = screen.getByRole("spinbutton", { name: "RPM Limit" });
    expect(tpmLimit).toHaveValue(2400);
    expect(rpmLimit).toHaveValue(60);
    fireEvent.change(tpmLimit, { target: { value: tpm } });
    fireEvent.change(rpmLimit, { target: { value: rpm } });
    await user.click(await saveButton());

    await waitFor(() =>
      expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, tpm_limit: sentTpm, rpm_limit: sentRpm }),
    );
  });

  it("clears an emptied budget with null", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, max_budget: null });
  });

  it("sends the models selection through unchanged, sentinel values included", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.click(await screen.findByRole("button", { name: "set-models" }));
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, models: ["all-proxy-models"] });
  });

  it("saves a team that was picked from the searchable list", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.click(await screen.findByRole("button", { name: "Add Team" }));
    await user.click(screen.getAllByLabelText("Team")[1]);
    await user.click(await screen.findByText("Beta"));
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({
      ...SAVED_BODY,
      teams: [
        { team_id: "team-alpha", max_budget_in_team: 25, user_role: "user" },
        { team_id: "team-beta", max_budget_in_team: null, user_role: "user" },
      ],
    });
  });

  it("never turns a team id typed into the picker into a saved team", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.click(await screen.findByRole("button", { name: "Add Team" }));
    await user.type(screen.getAllByLabelText("Team")[1], "team-alhpa");
    await user.keyboard("{Escape}");
    await user.click(await saveButton());

    expect(await screen.findByText("Select a team")).toBeInTheDocument();
    expect(screen.getAllByLabelText("Team")[1]).toHaveValue("");
    expect(updateSettings).not.toHaveBeenCalled();
  });

  it("blocks saving the same default team twice", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.click(await screen.findByRole("button", { name: "Add Team" }));
    await user.click(screen.getAllByLabelText("Team")[1]);
    await user.click(await screen.findByText("Alpha"));
    await user.click(await saveButton());

    expect(await screen.findByText("This team is already listed")).toBeInTheDocument();
    expect(updateSettings).not.toHaveBeenCalled();
  });

  it("drops a removed team row from the saved settings", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.click(await screen.findByRole("button", { name: "Remove" }));
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(updateSettings).toHaveBeenCalledWith({ ...SAVED_BODY, teams: null });
  });

  it("returns to the read-only view showing the new values after a successful save", async () => {
    const user = userEvent.setup();
    const updated = { ...SETTINGS, values: { ...SETTINGS.values, max_budget: 250 } };
    const { updateSettings } = renderForm({
      fetchSettings: vi.fn().mockResolvedValueOnce(SETTINGS).mockResolvedValue(updated),
    });

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.type(screen.getByLabelText("Max Budget (USD)"), "250");
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    expect(await screen.findByRole("button", { name: "Edit Settings" })).toBeInTheDocument();
    expect(await screen.findByText("250")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Changes" })).not.toBeInTheDocument();
    expect(toast.success).toHaveBeenCalledWith("Default user settings updated successfully");

    await enterEditMode(user);
    expect(await saveButton()).toBeDisabled();
  });

  it("keeps the edit and surfaces the backend error when the save fails", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm({
      updateSettings: vi.fn().mockRejectedValue(new Error("Team(s) not found: team-alhpa.")),
    });

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.type(screen.getByLabelText("Max Budget (USD)"), "250");
    await user.click(await saveButton());

    await waitFor(() => expect(updateSettings).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith("Team(s) not found: team-alhpa."));
    expect(await saveButton()).toBeEnabled();
    expect(screen.getByLabelText("Max Budget (USD)")).toHaveValue(250);
  });

  it("discards edits and returns to the read-only view when Cancel is pressed", async () => {
    const user = userEvent.setup();
    const { updateSettings } = renderForm();

    await enterEditMode(user);
    await user.clear(await screen.findByLabelText("Max Budget (USD)"));
    await user.type(screen.getByLabelText("Max Budget (USD)"), "250");
    await user.click(screen.getByRole("button", { name: "Cancel" }));

    expect(await screen.findByRole("button", { name: "Edit Settings" })).toBeInTheDocument();
    expect(screen.getByText("100")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Changes" })).not.toBeInTheDocument();
    expect(updateSettings).not.toHaveBeenCalled();

    await enterEditMode(user);
    expect(screen.getByLabelText("Max Budget (USD)")).toHaveValue(100);
    expect(await saveButton()).toBeDisabled();
  });
});
