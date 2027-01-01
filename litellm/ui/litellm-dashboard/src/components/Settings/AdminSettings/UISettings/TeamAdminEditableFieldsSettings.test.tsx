import { beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";

import { fireEvent, renderWithProviders, screen, waitFor } from "@/../tests/test-utils";
import { ApiError } from "@/lib/http/client";

import TeamAdminEditableFieldsSettings from "./TeamAdminEditableFieldsSettings";

const mockUseUISettings = vi.hoisted(() => vi.fn());
const mockUseUpdateUISettings = vi.hoisted(() => vi.fn());

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token" }),
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: mockUseUISettings,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUpdateUISettings", () => ({
  useUpdateUISettings: mockUseUpdateUISettings,
}));

const TPM_LABEL = "Tokens per minute Limit (TPM)";
const MAX_BUDGET_LABEL = "Max Budget (USD)";
const RAISE_MAX_BUDGET_LABEL = "Raise the team's max budget";
const RAISE_MAX_BUDGET_HELP_LABEL = "About raising the team's max budget";
const RAISE_MAX_BUDGET_TOOLTIP =
  "Lets team admins raise the budget too, capped by the organization's budget when the team has one. Only proxy admins can remove it.";
const RAISE_MAX_BUDGET_DOCS_URL =
  "https://docs.litellm.ai/docs/proxy/access_control#choosing-what-team-admins-can-edit";

const mockSettings = (supported: readonly string[], enabled: readonly string[]) =>
  mockUseUISettings.mockReturnValue({
    isLoading: false,
    data: {
      field_schema: {
        properties: {
          team_admin_editable_team_fields: {
            description: "Fields a team admin may change",
            items: { type: "string", enum: supported },
          },
        },
      },
      values: { team_admin_editable_team_fields: enabled },
    },
  });

const mockSave = ({
  outcome = "success",
  error = new Error("save failed"),
}: {
  outcome?: "success" | "error";
  error?: Error;
}) => {
  const mutateAsync = vi.fn(async () => {
    if (outcome === "error") {
      throw error;
    }
    return { status: "success" };
  });
  mockUseUpdateUISettings.mockReturnValue({ mutateAsync, isPending: false });
  return mutateAsync;
};

const saveButton = () => screen.getByRole("button", { name: "Save" });
const maxBudgetCheckbox = () => screen.getByRole("checkbox", { name: MAX_BUDGET_LABEL });
const raiseMaxBudgetCheckbox = () => screen.getByRole("checkbox", { name: RAISE_MAX_BUDGET_LABEL });

describe("TeamAdminEditableFieldsSettings", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("explains that nothing can be enabled when the proxy supports no fields", () => {
    mockSettings([], []);
    mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);

    expect(screen.getByText("Team admins cannot edit team settings")).toBeInTheDocument();
    expect(screen.getByText(/does not support enabling any team settings fields/)).toBeInTheDocument();
    expect(screen.queryByRole("checkbox")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save" })).not.toBeInTheDocument();
  });

  it("renders a fieldset group with one checkbox per supported field and keeps Save enabled", () => {
    mockSettings(["max_budget", "tpm_limit"], ["tpm_limit"]);
    mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);

    expect(screen.getByRole("group", { name: "Team admin editable fields" })).toBeInTheDocument();
    expect(screen.getByText("1 field enabled")).toBeInTheDocument();
    expect(screen.getByText("Fields a team admin may change")).toBeInTheDocument();
    expect(screen.getByRole("checkbox", { name: MAX_BUDGET_LABEL })).not.toBeChecked();
    expect(screen.getByRole("checkbox", { name: TPM_LABEL })).toBeChecked();
    expect(saveButton()).toBeEnabled();
  });

  it("only saves a ticked field once Save is clicked and shows inline Saved", async () => {
    mockSettings(["max_budget", "tpm_limit"], ["tpm_limit"]);
    const mutateAsync = mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(screen.getByRole("checkbox", { name: MAX_BUDGET_LABEL }));

    expect(screen.getByRole("checkbox", { name: MAX_BUDGET_LABEL })).toBeChecked();
    expect(mutateAsync).not.toHaveBeenCalled();

    fireEvent.click(saveButton());

    await waitFor(() =>
      expect(mutateAsync).toHaveBeenCalledWith({
        team_admin_editable_team_fields: ["max_budget", "tpm_limit"],
      }),
    );
    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(saveButton()).toBeEnabled();
  });

  it("saves the list without an unticked field", async () => {
    mockSettings(["max_budget", "tpm_limit"], ["max_budget", "tpm_limit"]);
    const mutateAsync = mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(screen.getByRole("checkbox", { name: TPM_LABEL }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync).toHaveBeenCalledWith({ team_admin_editable_team_fields: ["max_budget"] });
  });

  it("offers the member defaults as named checkboxes and saves the ticked ones", async () => {
    mockSettings(["team_member_budget", "team_member_budget_duration", "tpm_limit"], []);
    const mutateAsync = mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Member Default Budget (USD)" }));
    fireEvent.click(screen.getByRole("checkbox", { name: "Member Default Budget Duration" }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync).toHaveBeenCalledWith({
      team_admin_editable_team_fields: ["team_member_budget", "team_member_budget_duration"],
    });
  });

  it("offers the soft budget as a named checkbox and saves it when ticked", async () => {
    mockSettings(["max_budget", "soft_budget"], []);
    const mutateAsync = mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(screen.getByRole("checkbox", { name: "Soft Budget (USD)" }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync).toHaveBeenCalledWith({ team_admin_editable_team_fields: ["soft_budget"] });
  });

  it("offers team metadata as a checkbox that explains which keys stay with proxy admins", async () => {
    const user = userEvent.setup();
    mockSettings(["max_budget", "metadata"], []);
    const mutateAsync = mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    await user.hover(screen.getByRole("button", { name: "About editing team metadata" }));

    expect(await screen.findByText(/Keys the proxy reads as settings stay with proxy admins/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("checkbox", { name: "Team Metadata" }));
    fireEvent.click(saveButton());

    await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
    expect(mutateAsync).toHaveBeenCalledWith({ team_admin_editable_team_fields: ["metadata"] });
  });

  it("treats a saved list in another order, or with fields this proxy dropped, as the same selection", () => {
    mockSettings(["max_budget", "tpm_limit"], ["tpm_limit", "retired_field", "max_budget"]);
    mockSave({});

    renderWithProviders(<TeamAdminEditableFieldsSettings />);

    expect(screen.getByText("2 fields enabled")).toBeInTheDocument();
  });

  it("keeps the draft and shows an inline alert when the save fails", async () => {
    mockSettings(["tpm_limit"], []);
    const mutateAsync = mockSave({
      outcome: "error",
      error: new ApiError("save failed", 500, { detail: "save failed" }),
    });

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(screen.getByRole("checkbox", { name: TPM_LABEL }));
    fireEvent.click(saveButton());

    expect(await screen.findByRole("alert")).toHaveTextContent("save failed");
    expect(mutateAsync).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("checkbox", { name: TPM_LABEL })).toBeChecked();
    expect(saveButton()).toBeEnabled();
  });

  it("maps field errors onto the checkbox fieldset group", async () => {
    mockSettings(["tpm_limit"], []);
    mockSave({
      outcome: "error",
      error: new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "team_admin_editable_team_fields"], msg: "Unsupported editable field" }],
      }),
    });

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    fireEvent.click(saveButton());

    expect(await screen.findByText("Unsupported editable field")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Team admin editable fields" })).toHaveAttribute("aria-invalid", "true");
  });

  it("locks ticking and saving while a save is in flight and prevents duplicate submits", async () => {
    mockSettings(["tpm_limit"], []);
    let resolveSave!: (value: { status: string }) => void;
    const mutateAsync = vi.fn(
      () =>
        new Promise<{ status: string }>((resolve) => {
          resolveSave = resolve;
        }),
    );
    mockUseUpdateUISettings.mockReturnValue({ mutateAsync, isPending: false });

    renderWithProviders(<TeamAdminEditableFieldsSettings />);
    const btn = saveButton();
    fireEvent.click(btn);
    fireEvent.click(btn);

    const savingButton = await screen.findByRole("button", { name: "Saving..." });
    expect(savingButton).toBeDisabled();
    expect(savingButton).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("checkbox", { name: TPM_LABEL })).toHaveAttribute("aria-disabled", "true");
    expect(mutateAsync).toHaveBeenCalledTimes(1);

    resolveSave({ status: "success" });
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  describe("raise_max_budget nested under max_budget", () => {
    const supported = ["tpm_limit", "rpm_limit", "max_budget", "raise_max_budget"];

    it("keeps the Raise checkbox disabled, and unticked when clicked, until Max Budget is ticked", () => {
      mockSettings(supported, []);
      mockSave({});

      renderWithProviders(<TeamAdminEditableFieldsSettings />);

      expect(raiseMaxBudgetCheckbox()).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(raiseMaxBudgetCheckbox());
      expect(raiseMaxBudgetCheckbox()).not.toBeChecked();

      fireEvent.click(maxBudgetCheckbox());

      expect(raiseMaxBudgetCheckbox()).not.toHaveAttribute("aria-disabled", "true");
      fireEvent.click(raiseMaxBudgetCheckbox());
      expect(raiseMaxBudgetCheckbox()).toBeChecked();
    });

    it("saves Max Budget together with Raise in the proxy's field order", async () => {
      mockSettings(supported, []);
      const mutateAsync = mockSave({});

      renderWithProviders(<TeamAdminEditableFieldsSettings />);
      fireEvent.click(maxBudgetCheckbox());
      fireEvent.click(raiseMaxBudgetCheckbox());

      expect(raiseMaxBudgetCheckbox()).toBeChecked();

      fireEvent.click(saveButton());

      await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
      expect(mutateAsync).toHaveBeenCalledWith({
        team_admin_editable_team_fields: ["max_budget", "raise_max_budget"],
      });
    });

    it("drops Raise from the saved list when Max Budget is unticked", async () => {
      mockSettings(supported, ["tpm_limit", "max_budget", "raise_max_budget"]);
      const mutateAsync = mockSave({});

      renderWithProviders(<TeamAdminEditableFieldsSettings />);

      expect(screen.getByText("3 fields enabled")).toBeInTheDocument();
      expect(raiseMaxBudgetCheckbox()).toBeChecked();

      fireEvent.click(maxBudgetCheckbox());

      expect(raiseMaxBudgetCheckbox()).not.toBeChecked();
      expect(raiseMaxBudgetCheckbox()).toHaveAttribute("aria-disabled", "true");

      fireEvent.click(saveButton());

      await waitFor(() => expect(mutateAsync).toHaveBeenCalledTimes(1));
      expect(mutateAsync).toHaveBeenCalledWith({ team_admin_editable_team_fields: ["tpm_limit"] });
    });

    it("explains what Raise allows in a tooltip on its help icon, with a link to the docs", async () => {
      const user = userEvent.setup();
      mockSettings(supported, []);
      mockSave({});

      renderWithProviders(<TeamAdminEditableFieldsSettings />);

      expect(screen.queryByText(RAISE_MAX_BUDGET_TOOLTIP)).not.toBeInTheDocument();

      await user.hover(screen.getByRole("button", { name: RAISE_MAX_BUDGET_HELP_LABEL }));

      expect(await screen.findByText(RAISE_MAX_BUDGET_TOOLTIP)).toBeInTheDocument();
      expect(screen.getByRole("link", { name: "Learn more" })).toHaveAttribute("href", RAISE_MAX_BUDGET_DOCS_URL);
    });

    it("renders nothing nested when the proxy does not support Raise", () => {
      mockSettings(["max_budget", "tpm_limit"], ["max_budget"]);
      mockSave({});

      renderWithProviders(<TeamAdminEditableFieldsSettings />);

      expect(screen.queryByRole("checkbox", { name: RAISE_MAX_BUDGET_LABEL })).not.toBeInTheDocument();
      expect(screen.queryByRole("button", { name: RAISE_MAX_BUDGET_HELP_LABEL })).not.toBeInTheDocument();
      expect(screen.getAllByRole("checkbox")).toHaveLength(2);
    });
  });
});
