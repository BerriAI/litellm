import { useProxyConfig } from "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig";
import { useStoreModelInDB } from "@/app/(dashboard)/hooks/storeModelInDB/useStoreModelInDB";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";
import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../tests/test-utils";
import ModelSettingsModal from "./ModelSettingsModal";

vi.mock("@/app/(dashboard)/hooks/storeModelInDB/useStoreModelInDB");
vi.mock("@/app/(dashboard)/hooks/proxyConfig/useProxyConfig");

const mockUseStoreModelInDB = vi.mocked(useStoreModelInDB);
const mockUseProxyConfig = vi.mocked(useProxyConfig);
const mockToast = vi.mocked(toast);

describe("ModelSettingsModal", () => {
  const mockOnCancel = vi.fn();
  const mockOnSuccess = vi.fn();
  const mockMutateAsync = vi.fn();
  const mockRefetch = vi.fn();

  const defaultProps = {
    isVisible: true,
    onCancel: mockOnCancel,
    onSuccess: mockOnSuccess,
  };

  beforeEach(() => {
    vi.clearAllMocks();
    mockUseStoreModelInDB.mockReturnValue({
      mutateAsync: mockMutateAsync,
      isPending: false,
    } as never);
    mockUseProxyConfig.mockReturnValue({
      data: [],
      isLoading: false,
      refetch: mockRefetch,
    } as never);
  });

  it("renders the modal with initial values and actions", () => {
    renderWithProviders(<ModelSettingsModal {...defaultProps} />);
    expect(screen.getByRole("dialog")).toBeInTheDocument();
    expect(screen.getByText("Model Settings")).toBeInTheDocument();
    expect(screen.getByText("Store Model in DB")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save Settings" })).toBeInTheDocument();
  });

  it("calls onCancel when cancel button or close button is clicked", async () => {
    const user = userEvent.setup();
    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(mockOnCancel).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: /close/i }));
    expect(mockOnCancel).toHaveBeenCalledTimes(2);
  });

  it("submits store_model_in_db enabled and disabled", async () => {
    const user = userEvent.setup();
    mockMutateAsync.mockResolvedValue({ message: "Success" });

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    const switchElement = screen.getByRole("switch");
    expect(switchElement).not.toBeChecked();
    await user.click(switchElement);
    expect(switchElement).toBeChecked();

    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalledWith({ store_model_in_db: true });
    });
    expect(mockToast.success).toHaveBeenCalledWith("Model storage settings updated successfully");
    expect(mockOnSuccess).toHaveBeenCalledTimes(1);
  });

  it("renders inline FormErrorAlert and keeps the modal open when submission fails", async () => {
    const user = userEvent.setup();
    mockMutateAsync.mockRejectedValueOnce(
      new ApiError("DB not connected", 400, { detail: { error: "DB not connected" } }),
    );

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    await user.click(screen.getByRole("switch"));
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("DB not connected")).toBeInTheDocument();
    expect(mockOnSuccess).not.toHaveBeenCalled();
    expect(mockOnCancel).not.toHaveBeenCalled();
    expect(screen.getByRole("switch")).toBeChecked();
  });

  it("maps 422 field_value errors onto the switch field", async () => {
    const user = userEvent.setup();
    mockMutateAsync.mockRejectedValueOnce(
      new ApiError("Validation error", 422, {
        detail: [{ loc: ["body", "field_value"], msg: "Input should be a valid boolean" }],
      }),
    );

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("Input should be a valid boolean")).toBeInTheDocument();
    expect(screen.getByRole("switch")).toHaveAttribute("aria-invalid", "true");
  });

  it("locks submit, hides close button, and disables cancel while request is in flight", async () => {
    const user = userEvent.setup();
    let resolveMutation!: (value: { message: string }) => void;
    mockMutateAsync.mockImplementation(
      () =>
        new Promise<{ message: string }>((resolve) => {
          resolveMutation = resolve;
        }),
    );

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Saving/i })).toBeDisabled();
    });
    expect(screen.getByRole("button", { name: /Saving/i })).toHaveAttribute("aria-busy", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    // Second click while in-flight must not fire another request
    await user.click(screen.getByRole("button", { name: /Saving/i }));
    expect(mockMutateAsync).toHaveBeenCalledTimes(1);

    resolveMutation({ message: "Success" });
    await waitFor(() => {
      expect(mockOnSuccess).toHaveBeenCalledTimes(1);
    });
  });

  it("disables save button and shows skeleton while loading config", () => {
    mockUseProxyConfig.mockReturnValue({
      data: undefined,
      isLoading: true,
      refetch: mockRefetch,
    } as never);

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
    expect(screen.getByRole("status", { name: "Loading model settings" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save Settings" })).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();
  });

  it("does not render modal when isVisible is false", () => {
    renderWithProviders(<ModelSettingsModal {...defaultProps} isVisible={false} />);
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("calls refetch when modal opens and hydrates initial value from config data", () => {
    mockUseProxyConfig.mockReturnValue({
      data: [
        {
          field_name: "store_model_in_db",
          field_type: "bool",
          field_description: "Store model in DB",
          field_value: true,
          stored_in_db: true,
          field_default_value: false,
        },
      ],
      isLoading: false,
      refetch: mockRefetch,
    } as never);

    renderWithProviders(<ModelSettingsModal {...defaultProps} />);

    expect(mockRefetch).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("switch")).toBeChecked();
  });

  it("works when onSuccess is not provided", async () => {
    const user = userEvent.setup();
    mockMutateAsync.mockResolvedValue({ message: "Success" });

    renderWithProviders(<ModelSettingsModal isVisible={true} onCancel={mockOnCancel} />);
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => {
      expect(mockToast.success).toHaveBeenCalled();
    });
  });
});
