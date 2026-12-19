import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../../../tests/test-utils";
import { UserEditView } from "./user_edit_view";
import * as networking from "@/components/networking";

vi.mock("@/components/networking");

vi.mock("@/components/key_team_helpers/fetch_available_models_team_key", () => ({
  getModelDisplayName: vi.fn((model: string) => model),
}));

vi.mock("@/utils/roles", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/roles")>()),
  all_admin_roles: ["Admin", "Admin Viewer", "proxy_admin", "proxy_admin_viewer", "org_admin"],
  isProxyAdminRole: (role: string) => role === "Admin" || role === "proxy_admin",
}));

describe("UserEditView", () => {
  const MOCK_USER_DATA = {
    user_id: "user-123",
    user_info: {
      user_email: "test@example.com",
      user_alias: "Test User",
      user_role: "proxy_admin",
      models: ["gpt-4", "gpt-3.5-turbo"],
      max_budget: 100.5,
      budget_duration: "30d",
      metadata: {
        key1: "value1",
        key2: "value2",
      },
    },
  };

  const MOCK_POSSIBLE_UI_ROLES = {
    proxy_admin: {
      ui_label: "Proxy Admin",
      description: "Full access to proxy",
    },
    proxy_admin_viewer: {
      ui_label: "Proxy Admin Viewer",
      description: "Read-only access",
    },
    user: {
      ui_label: "User",
      description: "Standard user",
    },
  };

  const defaultProps = {
    userData: MOCK_USER_DATA,
    onCancel: vi.fn(),
    onSubmit: vi.fn(),
    teams: null,
    accessToken: "test-token",
    userID: "current-user-1",
    userRole: "Admin",
    userModels: ["gpt-4", "gpt-3.5-turbo", "claude-3"],
    possibleUIRoles: MOCK_POSSIBLE_UI_ROLES,
    isBulkEdit: false,
  };

  beforeEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([]);
    vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue([]);
    vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([]);
    vi.mocked(networking.getClaudeCodePluginsList).mockResolvedValue({ plugins: [] });
  });

  afterEach(() => {
    cleanup();
  });

  it("should render", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });
  });

  it("uses translated role names instead of backend labels in the role dropdown", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <UserEditView
        {...defaultProps}
        possibleUIRoles={{
          proxy_admin_viewer: { ui_label: "Admin (View Only)", description: "" },
          internal_user_viewer: { ui_label: "Internal User (View Only)", description: "" },
          custom_role: { ui_label: "Custom Role", description: "" },
        }}
      />,
    );

    await user.click(screen.getByRole("combobox", { name: /Global Proxy Role/i }));

    expect(await screen.findByRole("option", { name: "Proxy Admin Viewer" })).toBeInTheDocument();
    expect(await screen.findByRole("option", { name: "Internal User Viewer" })).toBeInTheDocument();
    expect(await screen.findByRole("option", { name: "Custom Role" })).toBeInTheDocument();
  });

  it("should display user ID field when not in bulk edit mode", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByLabelText("User ID")).toBeInTheDocument();
    });

    const userIdInput = screen.getByLabelText("User ID");
    expect(userIdInput).toBeDisabled();
    expect(userIdInput).toHaveValue("user-123");
  });

  it("should ignore autofill mutations on the disabled User ID field and keep userData.user_id on submit", async () => {
    const onSubmit = vi.fn();
    renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmit} />);

    const userIdInput = await screen.findByLabelText("User ID");
    expect(userIdInput).toBeDisabled();
    expect(userIdInput).toHaveAttribute("readonly");
    expect(userIdInput).toHaveAttribute("autocomplete", "off");
    expect(userIdInput).toHaveAttribute("data-lpignore", "true");
    expect(userIdInput).toHaveAttribute("data-1p-ignore", "true");
    expect(userIdInput).not.toHaveAttribute("name");

    fireEvent.change(userIdInput, { target: { value: "admin" } });
    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });
    expect(onSubmit.mock.calls[0][0].user_id).toBe("user-123");
  });

  it("should submit the rerendered user_id even if the User ID input was autofilled", async () => {
    const onSubmit = vi.fn();
    const { rerender } = renderWithProviders(
      <UserEditView {...defaultProps} userData={{ ...MOCK_USER_DATA, user_id: "user-a" }} onSubmit={onSubmit} />,
    );

    await screen.findByLabelText("User ID");

    rerender(
      <UserEditView {...defaultProps} userData={{ ...MOCK_USER_DATA, user_id: "user-b" }} onSubmit={onSubmit} />,
    );

    const userIdInput = await screen.findByLabelText("User ID");
    fireEvent.change(userIdInput, { target: { value: "admin" } });
    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });
    expect(onSubmit.mock.calls[0][0].user_id).toBe("user-b");
  });

  it("should not display user ID field when in bulk edit mode", async () => {
    renderWithProviders(<UserEditView {...defaultProps} isBulkEdit={true} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    expect(screen.queryByLabelText("User ID")).not.toBeInTheDocument();
  });

  it("should display email field when not in bulk edit mode", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByLabelText("Email")).toBeInTheDocument();
    });

    const emailInput = screen.getByLabelText("Email");
    expect(emailInput).toHaveValue("test@example.com");
  });

  it("should not display email field when in bulk edit mode", async () => {
    renderWithProviders(<UserEditView {...defaultProps} isBulkEdit={true} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    expect(screen.queryByLabelText("Email")).not.toBeInTheDocument();
  });

  it("should display user alias field with initial value", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByLabelText("User Alias")).toBeInTheDocument();
    });

    const aliasInput = screen.getByLabelText("User Alias");
    expect(aliasInput).toHaveValue("Test User");
  });

  it("should display personal models select with available models", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByText("Personal Models")).toBeInTheDocument();
    });

    const modelsSelect = screen.getByRole("combobox", { name: /select models/i });
    expect(modelsSelect).toBeInTheDocument();
  });

  it("should disable models select when user role is not admin", async () => {
    renderWithProviders(<UserEditView {...defaultProps} userRole="user" />);

    await waitFor(() => {
      const modelsSelect = screen.getByRole("combobox", { name: /select models/i });
      expect(modelsSelect).toBeDisabled();
    });
  });

  it("should enable models select when user role is admin", async () => {
    renderWithProviders(<UserEditView {...defaultProps} userRole="Admin" />);

    await waitFor(() => {
      const modelsSelect = screen.getByRole("combobox", { name: /select models/i });
      expect(modelsSelect).toBeEnabled();
    });
  });

  it("should display max budget input field", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByText("Max Budget (USD)")).toBeInTheDocument();
    });
  });

  it("should display unlimited budget checkbox", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Unlimited Budget" })).toBeInTheDocument();
    });
  });

  it("should check unlimited budget when clicking its visible text", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("spinbutton", { name: /max budget/i })).toBeEnabled();
    });

    await userEvent.click(screen.getByText("Unlimited Budget"));

    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Unlimited Budget" })).toBeChecked();
    });
    expect(screen.getByRole("spinbutton", { name: /max budget/i })).toBeDisabled();
  });

  it("should set unlimited budget checkbox when max_budget is null", async () => {
    const userDataWithNullBudget = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        max_budget: null,
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithNullBudget} />);

    await waitFor(() => {
      const checkbox = screen.getByRole("checkbox", { name: "Unlimited Budget" });
      expect(checkbox).toBeChecked();
    });
  });

  it("should disable budget input when unlimited budget is checked", async () => {
    const userDataWithNullBudget = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        max_budget: null,
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithNullBudget} />);

    await waitFor(() => {
      const budgetInput = screen.getByRole("spinbutton", { name: /max budget/i });
      expect(budgetInput).toBeDisabled();
    });
  });

  it("should enable budget input when unlimited budget is unchecked", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      const budgetInput = screen.getByRole("spinbutton", { name: /max budget/i });
      expect(budgetInput).toBeEnabled();
    });
  });

  it("should clear budget value when unlimited budget is checked", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Unlimited Budget" })).toBeInTheDocument();
    });

    const checkbox = screen.getByRole("checkbox", { name: "Unlimited Budget" });
    await userEvent.click(checkbox);

    await waitFor(() => {
      const budgetInput = screen.getByRole("spinbutton", { name: /max budget/i });
      expect(budgetInput).toHaveValue(null);
    });
  });

  it("should display metadata textarea with formatted JSON", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByLabelText("Metadata")).toBeInTheDocument();
    });

    const metadataTextarea = screen.getByLabelText("Metadata");
    const expectedJson = JSON.stringify(MOCK_USER_DATA.user_info.metadata, null, 2);
    expect(metadataTextarea).toHaveValue(expectedJson);
  });

  it("should display empty metadata textarea when metadata is undefined", async () => {
    const userDataWithoutMetadata = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        metadata: undefined,
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithoutMetadata} />);

    await waitFor(() => {
      const metadataTextarea = screen.getByLabelText("Metadata");
      expect(metadataTextarea).toHaveValue("");
    });
  });

  it("should call onCancel when cancel button is clicked", async () => {
    const onCancelMock = vi.fn();
    renderWithProviders(<UserEditView {...defaultProps} onCancel={onCancelMock} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /cancel/i })).toBeInTheDocument();
    });

    const cancelButton = screen.getByRole("button", { name: /cancel/i });
    await userEvent.click(cancelButton);

    expect(onCancelMock).toHaveBeenCalledTimes(1);
  });

  it("should call onSubmit with form values when form is submitted", async () => {
    const onSubmitMock = vi.fn();
    renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmitMock} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    const submitButton = screen.getByRole("button", { name: /save changes/i });
    await userEvent.click(submitButton);

    await waitFor(() => {
      expect(onSubmitMock).toHaveBeenCalled();
    });

    const callArgs = onSubmitMock.mock.calls[0][0];
    expect(callArgs.user_id).toBe("user-123");
    expect(callArgs.user_email).toBe("test@example.com");
    expect(callArgs.user_alias).toBe("Test User");
    expect(callArgs.user_role).toBe("proxy_admin");
    expect(callArgs.models).toEqual(["gpt-4", "gpt-3.5-turbo"]);
    expect(callArgs.max_budget).toBe(100.5);
    expect(callArgs.budget_duration).toBe("30d");
    expect(callArgs.metadata).toEqual(MOCK_USER_DATA.user_info.metadata);
  });

  it("submits a semantic cache TTL alongside existing user metadata", async () => {
    const onSubmit = vi.fn();
    renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmit} />);

    fireEvent.change(screen.getByLabelText("TTL in seconds"), { target: { value: "37" } });
    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0].metadata).toEqual({
      ...MOCK_USER_DATA.user_info.metadata,
      cache_params: { ttl: 37 },
    });
  });

  it("submits a semantic cache clear when it was the only user metadata", async () => {
    const onSubmit = vi.fn();
    const userData = {
      ...MOCK_USER_DATA,
      user_info: { ...MOCK_USER_DATA.user_info, metadata: { cache_params: { enabled: false } } },
    };
    renderWithProviders(<UserEditView {...defaultProps} userData={userData} onSubmit={onSubmit} />);

    fireEvent.change(screen.getByLabelText("Cache mode"), { target: { value: "" } });
    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalledTimes(1));
    expect(onSubmit.mock.calls[0][0].metadata).toEqual({ cache_params: null });
  });

  it("uses No change for an unset reset period in bulk edit", async () => {
    const onSubmit = vi.fn();
    const userDataWithUnsetResetPeriod = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        max_budget: null,
        budget_duration: null,
      },
    };
    renderWithProviders(
      <UserEditView {...defaultProps} userData={userDataWithUnsetResetPeriod} onSubmit={onSubmit} isBulkEdit={true} />,
    );

    const resetPeriod = await screen.findByRole("combobox", { name: "Reset Budget" });
    expect(resetPeriod).toHaveTextContent("No change");
    await userEvent.click(resetPeriod);
    await userEvent.click(await screen.findByRole("option", { name: "No change" }));

    const unlimitedBudget = await screen.findByRole("checkbox", { name: "Unlimited Budget" });
    await waitFor(() => expect(unlimitedBudget).toBeChecked());
    await userEvent.click(unlimitedBudget);
    fireEvent.change(screen.getByRole("spinbutton", { name: /max budget/i }), { target: { value: "12.5" } });
    await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(onSubmit).toHaveBeenCalled());
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ max_budget: "12.5", budget_duration: null });
  });

  it("should set max_budget to null when unlimited budget is checked on submit", async () => {
    const onSubmitMock = vi.fn();
    const userDataWithNullBudget = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        max_budget: null,
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithNullBudget} onSubmit={onSubmitMock} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    const submitButton = screen.getByRole("button", { name: /save changes/i });
    await userEvent.click(submitButton);

    await waitFor(() => {
      expect(onSubmitMock).toHaveBeenCalled();
    });

    const callArgs = onSubmitMock.mock.calls[0][0];
    expect(callArgs.max_budget).toBeNull();
  });

  it("should require budget when unlimited budget is not checked", async () => {
    renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByText("Max Budget (USD)")).toBeInTheDocument();
    });

    const budgetInput = screen.getByRole("spinbutton", { name: /max budget/i });
    await userEvent.clear(budgetInput);

    const checkbox = screen.getByRole("checkbox", { name: "Unlimited Budget" });
    expect(checkbox).not.toBeChecked();

    const submitButton = screen.getByRole("button", { name: /save changes/i });
    await userEvent.click(submitButton);

    await waitFor(() => {
      expect(screen.getByText("Please enter a budget or select Unlimited Budget")).toBeInTheDocument();
    });
  });

  it("should allow submission when unlimited budget is checked even if budget is empty", async () => {
    const onSubmitMock = vi.fn();
    renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmitMock} />);

    await waitFor(() => {
      expect(screen.getByRole("checkbox", { name: "Unlimited Budget" })).toBeInTheDocument();
    });

    const checkbox = screen.getByRole("checkbox", { name: "Unlimited Budget" });
    await userEvent.click(checkbox);

    await waitFor(() => {
      expect(checkbox).toBeChecked();
    });

    const submitButton = screen.getByRole("button", { name: /save changes/i });
    await userEvent.click(submitButton);

    await waitFor(() => {
      expect(onSubmitMock).toHaveBeenCalled();
    });
  });

  it("should update form values when userData changes", async () => {
    const { rerender } = renderWithProviders(<UserEditView {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByLabelText("User Alias")).toHaveValue("Test User");
    });

    const updatedUserData = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        user_alias: "Updated Alias",
      },
    };

    rerender(<UserEditView {...defaultProps} userData={updatedUserData} />);

    await waitFor(() => {
      expect(screen.getByLabelText("User Alias")).toHaveValue("Updated Alias");
    });
  });

  it("should handle user data with empty models array", async () => {
    const userDataWithEmptyModels = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        models: [],
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithEmptyModels} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    const submitButton = screen.getByRole("button", { name: /save changes/i });
    await userEvent.click(submitButton);

    await waitFor(() => {
      expect(defaultProps.onSubmit).toHaveBeenCalled();
    });

    const callArgs = defaultProps.onSubmit.mock.calls[0][0];
    expect(callArgs.models).toEqual([]);
  });

  it("should handle user data with undefined max_budget", async () => {
    const userDataWithUndefinedBudget = {
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        max_budget: undefined,
      },
    };

    renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithUndefinedBudget} />);

    await waitFor(() => {
      const checkbox = screen.getByRole("checkbox", { name: "Unlimited Budget" });
      expect(checkbox).toBeChecked();
    });
  });

  describe("user rate limits", () => {
    const userDataWithRateLimits = () => ({
      ...MOCK_USER_DATA,
      user_info: {
        ...MOCK_USER_DATA.user_info,
        tpm_limit: 100000,
        rpm_limit: 50,
      },
    });

    it("seeds the TPM and RPM inputs from the selected user", async () => {
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} />);

      expect(await screen.findByRole("spinbutton", { name: /tpm limit/i })).toHaveValue(100000);
      expect(await screen.findByRole("spinbutton", { name: /rpm limit/i })).toHaveValue(50);
    });

    it("keeps unset rate limits empty and omits them from an untouched save", async () => {
      const onSubmit = vi.fn();
      const userDataWithNullRateLimits = {
        ...MOCK_USER_DATA,
        user_info: {
          ...MOCK_USER_DATA.user_info,
          tpm_limit: null,
          rpm_limit: null,
        },
      };
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithNullRateLimits} onSubmit={onSubmit} />);

      expect(await screen.findByRole("spinbutton", { name: /tpm limit/i })).toHaveValue(null);
      expect(await screen.findByRole("spinbutton", { name: /rpm limit/i })).toHaveValue(null);
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("tpm_limit");
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("rpm_limit");
    });

    it("omits unchanged rate limits from the submit payload", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("tpm_limit");
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("rpm_limit");
    });

    it("submits zero when the stored TPM limit changes to zero", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      fireEvent.change(await screen.findByRole("spinbutton", { name: /tpm limit/i }), {
        target: { value: "0" },
      });
      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0].tpm_limit).toBe(0);
    });

    it("omits the TPM limit when the stored value is re-entered", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      fireEvent.change(await screen.findByRole("spinbutton", { name: /tpm limit/i }), {
        target: { value: "100000" },
      });
      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("tpm_limit");
    });

    it("sends null only for a deliberately cleared TPM limit", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      fireEvent.change(await screen.findByRole("spinbutton", { name: /tpm limit/i }), {
        target: { value: "" },
      });
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0].tpm_limit).toBeNull();
      expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("rpm_limit");
    });

    it("submits a new RPM limit as a number", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      fireEvent.change(await screen.findByRole("spinbutton", { name: /rpm limit/i }), {
        target: { value: "1" },
      });
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0].rpm_limit).toBe(1);
      expect(typeof onSubmit.mock.calls[0][0].rpm_limit).toBe("number");
    });

    it.each(["-1", "1.5"])("rejects an invalid TPM limit of %s", async (value) => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} onSubmit={onSubmit} />);

      fireEvent.change(await screen.findByRole("spinbutton", { name: /tpm limit/i }), {
        target: { value },
      });
      const submitButton = screen.getByRole("button", { name: /save changes/i }) as HTMLButtonElement;
      const form = submitButton.form;
      if (!form) {
        throw new Error("User edit form was not rendered");
      }
      fireEvent.submit(form);

      expect(
        await screen.findByText("Enter a non-negative whole number, or leave empty for unlimited"),
      ).toBeInTheDocument();
      expect(onSubmit).not.toHaveBeenCalled();
    });

    describe("max parallel requests", () => {
      const userDataWithMaxParallelRequests = () => ({
        ...MOCK_USER_DATA,
        user_info: { ...MOCK_USER_DATA.user_info, max_parallel_requests: 5 },
      });

      const submitWithMaxParallelRequests = async (typed: string | undefined) => {
        const onSubmit = vi.fn();
        renderWithProviders(
          <UserEditView {...defaultProps} userData={userDataWithMaxParallelRequests()} onSubmit={onSubmit} />,
        );
        const input = await screen.findByRole("spinbutton", { name: /max parallel requests/i });
        expect(input).toHaveValue(5);
        if (typed !== undefined) {
          fireEvent.change(input, { target: { value: typed } });
        }
        await userEvent.click(screen.getByRole("button", { name: /save changes/i }));
        await waitFor(() => {
          expect(onSubmit).toHaveBeenCalled();
        });
        return onSubmit.mock.calls[0][0];
      };

      it.each([
        { typed: "10", sent: 10 },
        { typed: "0", sent: 0 },
        { typed: "", sent: null },
      ])("submits '$typed' as $sent without touching TPM or RPM", async ({ typed, sent }) => {
        const payload = await submitWithMaxParallelRequests(typed);

        expect(payload.max_parallel_requests).toBe(sent);
        expect(payload).not.toHaveProperty("tpm_limit");
        expect(payload).not.toHaveProperty("rpm_limit");
      });

      it.each([undefined, "5"])("omits the stored value from the payload when it is left as %s", async (typed) => {
        expect(await submitWithMaxParallelRequests(typed)).not.toHaveProperty("max_parallel_requests");
      });

      it.each([
        ["1.5", "Enter a non-negative whole number, or leave empty for unlimited"],
        ["2147483648", "Enter 2147483647 or less"],
      ])("rejects %s", async (typed, message) => {
        const onSubmit = vi.fn();
        renderWithProviders(
          <UserEditView {...defaultProps} userData={userDataWithMaxParallelRequests()} onSubmit={onSubmit} />,
        );

        fireEvent.change(await screen.findByRole("spinbutton", { name: /max parallel requests/i }), {
          target: { value: typed },
        });
        const form = screen.getByRole<HTMLButtonElement>("button", { name: /save changes/i }).form;
        if (!form) {
          throw new Error("User edit form was not rendered");
        }
        fireEvent.submit(form);

        expect(await screen.findByText(message)).toBeInTheDocument();
        expect(onSubmit).not.toHaveBeenCalled();
      });
    });

    it("hides the rate-limit inputs in bulk edit mode", async () => {
      renderWithProviders(<UserEditView {...defaultProps} userData={userDataWithRateLimits()} isBulkEdit={true} />);

      await screen.findByRole("button", { name: /save changes/i });
      expect(screen.queryByRole("spinbutton", { name: /tpm limit/i })).not.toBeInTheDocument();
      expect(screen.queryByRole("spinbutton", { name: /rpm limit/i })).not.toBeInTheDocument();
      expect(screen.queryByRole("spinbutton", { name: /max parallel requests/i })).not.toBeInTheDocument();
    });
  });

  describe("submit payload parity", () => {
    const submittedPayload = async (props: Partial<Parameters<typeof UserEditView>[0]> = {}) => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} {...props} onSubmit={onSubmit} />);
      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));
      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      return onSubmit.mock.calls[0][0];
    };

    it("should send exactly the ten keys an admin edit produces, with seeded types preserved", async () => {
      const payload = await submittedPayload();

      expect(Object.keys(payload).sort()).toEqual([
        "budget_duration",
        "max_budget",
        "mcp_servers_and_groups",
        "mcp_tool_permissions",
        "metadata",
        "models",
        "skills",
        "user_alias",
        "user_email",
        "user_id",
        "user_role",
      ]);
      const expectedPayload = {
        user_id: "user-123",
        user_email: "test@example.com",
        user_alias: "Test User",
        user_role: "proxy_admin",
        models: ["gpt-4", "gpt-3.5-turbo"],
        max_budget: 100.5,
        budget_duration: "30d",
        metadata: { key1: "value1", key2: "value2" },
        mcp_servers_and_groups: { servers: [], accessGroups: [], toolsets: [] },
        mcp_tool_permissions: {},
        skills: [],
      };
      expect(payload).toStrictEqual(expectedPayload);
      expect(typeof payload.max_budget).toBe("number");
    });

    it("should drop user_id, user_email and both mcp keys in bulk edit mode", async () => {
      const payload = await submittedPayload({ isBulkEdit: true });

      expect(Object.keys(payload).sort()).toEqual([
        "budget_duration",
        "max_budget",
        "metadata",
        "models",
        "user_alias",
        "user_role",
      ]);
    });

    it("should drop both mcp keys for a non-admin editor while keeping identity keys", async () => {
      const payload = await submittedPayload({ userRole: "user" });

      expect(Object.keys(payload).sort()).toEqual([
        "budget_duration",
        "max_budget",
        "metadata",
        "models",
        "user_alias",
        "user_email",
        "user_id",
        "user_role",
      ]);
    });

    it("should send a typed budget as a string, not a number", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmit} />);

      const budgetInput = await screen.findByRole("spinbutton", { name: /max budget/i });
      await userEvent.clear(budgetInput);
      await userEvent.type(budgetInput, "42.57");
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0].max_budget).toBe("42.57");
    });

    it("should still submit when the loaded user has null instead of missing optional fields", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(
        <UserEditView
          {...defaultProps}
          onSubmit={onSubmit}
          userData={{
            user_id: "user-null",
            user_info: {
              user_email: "null@example.com",
              user_alias: null,
              user_role: null,
              models: null,
              max_budget: null,
              budget_duration: null,
              metadata: null,
            },
          }}
        />,
      );

      await userEvent.click(await screen.findByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      const expectedPayload = {
        user_id: "user-null",
        user_email: "null@example.com",
        user_alias: null,
        user_role: null,
        budget_duration: null,
        max_budget: null,
      };
      expect(onSubmit.mock.calls[0][0]).toMatchObject(expectedPayload);
    });

    it("should keep the budget input's native step constraint armed", async () => {
      renderWithProviders(<UserEditView {...defaultProps} />);

      const budgetInput = await screen.findByRole("spinbutton", { name: /max budget/i });
      const submitButton = screen.getByRole("button", { name: /save changes/i }) as HTMLButtonElement;
      const form = submitButton.form;
      if (!form) {
        throw new Error("User edit form was not rendered");
      }
      expect(budgetInput).toHaveAttribute("step", "0.01");
      expect(budgetInput).not.toHaveAttribute("min");
      expect(form).not.toHaveAttribute("novalidate");
    });

    it("asks for the MCP servers scoped to the edited user", async () => {
      renderWithProviders(<UserEditView {...defaultProps} />);
      await waitFor(() => {
        expect(networking.fetchMCPServers).toHaveBeenCalledWith(expect.anything(), undefined, undefined, "user-123");
      });
    });

    it("shows the tool matrix for servers the user reaches only through an access group or toolset", async () => {
      vi.mocked(networking.fetchMCPServers).mockResolvedValue([
        { server_id: "srv-group", server_name: "Group Server", alias: "Group Server", mcp_access_groups: ["group-a"] },
        { server_id: "srv-toolset", server_name: "Toolset Server", alias: "Toolset Server" },
      ]);
      vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue(["group-a"]);
      vi.mocked(networking.fetchMCPToolsets).mockResolvedValue([
        {
          toolset_id: "toolset-a",
          toolset_name: "Toolset A",
          tools: [{ server_id: "srv-toolset", tool_name: "list_issues" }],
        } as never,
      ]);
      vi.mocked(networking.listMCPTools).mockResolvedValue({
        tools: [{ name: "list_issues", description: "List issues" }],
        error: false,
      });

      renderWithProviders(
        <UserEditView
          {...defaultProps}
          objectPermission={
            {
              mcp_servers: [],
              mcp_access_groups: ["group-a"],
              mcp_toolsets: ["toolset-a"],
              mcp_tool_permissions: {},
            } as never
          }
        />,
      );

      expect(await screen.findByText("Via access group: group-a")).toBeInTheDocument();
      expect(await screen.findByText("Via toolset: Toolset A")).toBeInTheDocument();
      expect(networking.listMCPTools).toHaveBeenCalledWith("test-token", "srv-group");
      expect(networking.listMCPTools).toHaveBeenCalledWith("test-token", "srv-toolset");
    });

    it("should send objects for the mcp keys seeded from objectPermission", async () => {
      const payload = await submittedPayload({
        objectPermission: {
          mcp_servers: ["server-a"],
          mcp_access_groups: ["group-a"],
          mcp_toolsets: ["toolset-a"],
          mcp_tool_permissions: { "server-a": ["tool-a"] },
        } as never,
      });

      expect(payload.mcp_servers_and_groups).toStrictEqual({
        servers: ["server-a"],
        accessGroups: ["group-a"],
        toolsets: ["toolset-a"],
      });
      expect(payload.mcp_tool_permissions).toStrictEqual({ "server-a": ["tool-a"] });
    });

    it("should not submit at all when metadata is not valid JSON", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmit} />);

      const metadata = await screen.findByLabelText("Metadata");
      await userEvent.clear(metadata);
      await userEvent.type(metadata, "not json");
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(screen.getByLabelText("Metadata")).toHaveValue("not json");
      });
      expect(onSubmit).not.toHaveBeenCalled();
    });

    // /user/new validates model_max_budget behind an enterprise license, so a
    // form that re-sends what is already stored turns an unrelated edit into a
    // 400 on a proxy without one.
    describe("per-model budgets", () => {
      const withStoredBudgets = {
        ...MOCK_USER_DATA,
        user_info: {
          ...MOCK_USER_DATA.user_info,
          model_max_budget: { "gpt-4": { budget_limit: 5, time_period: "30d" } },
        },
      };

      it("should leave model_max_budget out of an edit that did not touch it", async () => {
        const payload = await submittedPayload({ userData: withStoredBudgets, premiumUser: true });

        expect(payload).not.toHaveProperty("model_max_budget");
      });

      // The proxy stores model_max_budget as a plain dict, exactly as the client
      // sent it, and BudgetConfig documents the max_budget/budget_duration
      // spelling. A row hydrated from the spelling the editor does not read mounts
      // with an empty cap, and every edit re-emits ALL rows, so touching one
      // model's budget silently deletes another's.
      it("should keep a row stored under the BudgetConfig aliases when a sibling row is edited", async () => {
        const onSubmit = vi.fn();
        renderWithProviders(
          <UserEditView
            {...defaultProps}
            premiumUser={true}
            onSubmit={onSubmit}
            userData={{
              ...MOCK_USER_DATA,
              user_info: {
                ...MOCK_USER_DATA.user_info,
                model_max_budget: {
                  "gpt-4": { max_budget: 5, budget_duration: "30d" },
                  "gpt-3.5-turbo": { budget_limit: 2, time_period: "1h" },
                },
              },
            }}
          />,
        );

        const [aliasRow, canonicalRow] = await screen.findAllByPlaceholderText("Max Budget");
        expect(aliasRow).toHaveValue(5);

        fireEvent.change(canonicalRow, { target: { value: "3" } });
        await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

        await waitFor(() => {
          expect(onSubmit).toHaveBeenCalled();
        });
        expect(onSubmit.mock.calls[0][0].model_max_budget).toEqual({
          "gpt-4": { budget_limit: 5, time_period: "30d" },
          "gpt-3.5-turbo": { budget_limit: 3, time_period: "1h" },
        });
      });

      // The effect already re-seeds the form on a userData change, so that change
      // does happen while this component stays mounted. The editor holds its rows
      // in state seeded once, so without a matching re-seed the rows on screen
      // keep describing the previously loaded user and a save overwrites theirs.
      it("re-seeds the editor when a different user is loaded", async () => {
        const withBudget = (limit: number, id: string) => ({
          ...MOCK_USER_DATA,
          user_id: id,
          user_info: {
            ...MOCK_USER_DATA.user_info,
            model_max_budget: { "gpt-4": { budget_limit: limit, time_period: "1h" } },
          },
        });

        const { rerender } = renderWithProviders(
          <UserEditView {...defaultProps} premiumUser={true} userData={withBudget(5, "user-a")} />,
        );
        expect(await screen.findByPlaceholderText("Max Budget")).toHaveValue(5);

        rerender(<UserEditView {...defaultProps} premiumUser={true} userData={withBudget(99, "user-b")} />);

        expect(await screen.findByPlaceholderText("Max Budget")).toHaveValue(99);
      });

      // BulkEditUsers copies a fixed field list into its payload and never reads
      // model_max_budget, so an editor rendered here would take input and throw
      // it away. It also has no single stored budget to diff against, since its
      // userData stands in for every selected user.
      it("does not offer the editor in bulk edit, where the value would be discarded", async () => {
        renderWithProviders(
          <UserEditView
            {...defaultProps}
            isBulkEdit={true}
            premiumUser={true}
            userData={{
              ...MOCK_USER_DATA,
              user_info: {
                ...MOCK_USER_DATA.user_info,
                model_max_budget: { "gpt-4": { budget_limit: 5, time_period: "1h" } },
              },
            }}
          />,
        );

        await screen.findByRole("button", { name: /save changes/i });
        expect(screen.queryByPlaceholderText("Max Budget")).not.toBeInTheDocument();
      });

      it("should lock the editor when the proxy has no enterprise license", async () => {
        renderWithProviders(<UserEditView {...defaultProps} userData={withStoredBudgets} />);

        expect(await screen.findByPlaceholderText("Max Budget")).toBeDisabled();
      });

      it("should leave the editor usable when the proxy has one", async () => {
        renderWithProviders(<UserEditView {...defaultProps} userData={withStoredBudgets} premiumUser={true} />);

        expect(await screen.findByPlaceholderText("Max Budget")).toBeEnabled();
      });
    });

    describe("budget_limits", () => {
      const withStoredWindows = {
        ...MOCK_USER_DATA,
        user_info: {
          ...MOCK_USER_DATA.user_info,
          budget_limits: [{ budget_duration: "24h", max_budget: 20, reset_at: "2026-12-12T00:00:00Z" }],
        },
      };

      it("should omit budget_limits when stored windows are left untouched", async () => {
        const user = userEvent.setup();
        const onSubmit = vi.fn();
        renderWithProviders(<UserEditView {...defaultProps} userData={withStoredWindows} onSubmit={onSubmit} />);

        await user.click(await screen.findByRole("button", { name: /save changes/i }));
        await waitFor(() => expect(onSubmit).toHaveBeenCalled());
        expect(onSubmit.mock.calls[0][0]).not.toHaveProperty("budget_limits");
      });

      it("should submit updated budget_limits when a window cap is edited", async () => {
        const user = userEvent.setup();
        const onSubmit = vi.fn();
        renderWithProviders(<UserEditView {...defaultProps} userData={withStoredWindows} onSubmit={onSubmit} />);

        const input = await screen.findByPlaceholderText("Max Budget");
        expect(input).toHaveValue(20);
        fireEvent.change(input, { target: { value: "35" } });
        await user.click(screen.getByRole("button", { name: /save changes/i }));

        await waitFor(() => expect(onSubmit).toHaveBeenCalled());
        expect(onSubmit.mock.calls[0][0].budget_limits).toEqual([{ budget_duration: "24h", max_budget: 35 }]);
      });

      it("should submit budget_limits: [] when the last window is removed", async () => {
        const user = userEvent.setup();
        const onSubmit = vi.fn();
        renderWithProviders(<UserEditView {...defaultProps} userData={withStoredWindows} onSubmit={onSubmit} />);

        await user.click(await screen.findByRole("button", { name: "✕" }));
        await user.click(screen.getByRole("button", { name: /save changes/i }));

        await waitFor(() => expect(onSubmit).toHaveBeenCalled());
        expect(onSubmit.mock.calls[0][0].budget_limits).toEqual([]);
      });

      it("should block saving when one budget window cap is cleared while another remains complete", async () => {
        const user = userEvent.setup();
        const onSubmit = vi.fn();
        const withTwoWindows = {
          ...MOCK_USER_DATA,
          user_info: {
            ...MOCK_USER_DATA.user_info,
            budget_limits: [
              { budget_duration: "24h", max_budget: 20 },
              { budget_duration: "30d", max_budget: 100 },
            ],
          },
        };
        renderWithProviders(<UserEditView {...defaultProps} userData={withTwoWindows} onSubmit={onSubmit} />);

        const inputs = await screen.findAllByPlaceholderText("Max Budget");
        fireEvent.change(inputs[0], { target: { value: "" } });
        await user.click(screen.getByRole("button", { name: /save changes/i }));

        expect(
          await screen.findByText("Enter a max budget for each budget window or remove incomplete rows."),
        ).toBeInTheDocument();
        expect(onSubmit).not.toHaveBeenCalled();
      });

      it("does not offer budget_limits editor in bulk edit", async () => {
        renderWithProviders(<UserEditView {...defaultProps} isBulkEdit={true} userData={withStoredWindows} />);

        await screen.findByRole("button", { name: /save changes/i });
        expect(screen.queryByRole("button", { name: /add budget window/i })).not.toBeInTheDocument();
      });
    });

    it("should send an empty-string metadata through untouched rather than as an object", async () => {
      const onSubmit = vi.fn();
      renderWithProviders(<UserEditView {...defaultProps} onSubmit={onSubmit} />);

      await userEvent.clear(await screen.findByLabelText("Metadata"));
      await userEvent.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(onSubmit).toHaveBeenCalled();
      });
      expect(onSubmit.mock.calls[0][0].metadata).toBe("");
    });
  });
});
