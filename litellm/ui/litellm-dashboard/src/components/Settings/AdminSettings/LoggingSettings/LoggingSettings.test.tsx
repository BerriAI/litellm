import {
  ConfigType,
  DeleteProxyConfigFieldRequest,
  useDeleteProxyConfigField,
  useProxyConfig,
} from "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig";
import { useStoreRequestInSpendLogs } from "@/app/(dashboard)/hooks/storeRequestInSpendLogs/useStoreRequestInSpendLogs";
import { ApiError } from "@/lib/http/client";
import { parseErrorMessage } from "@/components/shared/errorUtils";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../../../tests/test-utils";
import LoggingSettings from "./LoggingSettings";

vi.mock("@/app/(dashboard)/hooks/storeRequestInSpendLogs/useStoreRequestInSpendLogs");
vi.mock("@/app/(dashboard)/hooks/proxyConfig/useProxyConfig", async () => {
  const actual = await vi.importActual<typeof import("@/app/(dashboard)/hooks/proxyConfig/useProxyConfig")>(
    "@/app/(dashboard)/hooks/proxyConfig/useProxyConfig",
  );
  return {
    ...actual,
    useProxyConfig: vi.fn(),
    useDeleteProxyConfigField: vi.fn(),
  };
});
vi.mock("@/components/shared/errorUtils", () => ({
  parseErrorMessage: vi.fn(),
}));

const mockUseStoreRequestInSpendLogs = vi.mocked(useStoreRequestInSpendLogs);
const mockUseProxyConfig = vi.mocked(useProxyConfig);
const mockUseDeleteProxyConfigField = vi.mocked(useDeleteProxyConfigField);
const mockParseErrorMessage = vi.mocked(parseErrorMessage);

describe("LoggingSettings", () => {
  const mockMutateAsync = vi.fn();
  const mockDeleteFieldAsync = vi.fn();
  const mockRefetch = vi.fn();

  const clearedFieldNames = (): string[] =>
    mockDeleteFieldAsync.mock.calls.map((call) => (call[0] as DeleteProxyConfigFieldRequest).field_name);

  // Every optional knob already persisted. Clearing is only ever issued for a
  // field that has a stored value, so any test about the clear path has to say
  // so; the default mock below is an empty config, which is a proxy that has
  // never saved these settings and therefore has nothing to clear.
  const withEveryOptionalFieldStored = () =>
    mockUseProxyConfig.mockReturnValue({
      data: [
        {
          field_name: "maximum_spend_logs_retention_period",
          field_type: "string",
          field_description: "Maximum retention period",
          field_value: "30d",
          stored_in_db: true,
        },
        {
          field_name: "maximum_spend_logs_cleanup_batch_size",
          field_type: "Integer",
          field_description: "Rows per delete",
          field_value: 2000,
          stored_in_db: true,
        },
        {
          field_name: "maximum_spend_logs_cleanup_max_batches",
          field_type: "Integer",
          field_description: "Deletes per table per run",
          field_value: 50,
          stored_in_db: true,
        },
        {
          field_name: "maximum_spend_logs_cleanup_run_budget",
          field_type: "string",
          field_description: "Wall clock budget per run",
          field_value: "90s",
          stored_in_db: true,
        },
        {
          field_name: "maximum_spend_logs_cleanup_batch_timeout",
          field_type: "string",
          field_description: "Statement and lock timeout per batch",
          field_value: "10s",
          stored_in_db: true,
        },
      ],
      isLoading: false,
      refetch: mockRefetch,
    } as unknown as ReturnType<typeof useProxyConfig>);

  // Blank every optional input the form rendered from stored values, which is
  // what an admin does to reset a knob to its default.
  const blankEveryOptionalField = async (user: ReturnType<typeof userEvent.setup>) => {
    for (const placeholder of ["e.g., 7d, 30d", "e.g., 1000", "e.g., 500", "e.g., 5m", "e.g., 30s"]) {
      await user.clear(screen.getByPlaceholderText(placeholder));
    }
  };

  beforeEach(() => {
    vi.resetAllMocks();
    mockMutateAsync.mockResolvedValue({ message: "ok" });
    mockDeleteFieldAsync.mockResolvedValue({ message: "deleted" });
    mockUseStoreRequestInSpendLogs.mockReturnValue({
      mutateAsync: mockMutateAsync,
      isPending: false,
    } as any);
    mockUseDeleteProxyConfigField.mockReturnValue({
      mutateAsync: mockDeleteFieldAsync,
      isPending: false,
    } as any);
    mockUseProxyConfig.mockReturnValue({
      data: [],
      isLoading: false,
      refetch: mockRefetch,
    } as any);
    mockParseErrorMessage.mockImplementation((error: any) => error?.message || String(error));
  });

  it("should render the card with title and form fields", () => {
    renderWithProviders(<LoggingSettings />);

    expect(screen.getByText("Logging Settings")).toBeInTheDocument();
    expect(screen.getByText("Store Prompts in Spend Logs")).toBeInTheDocument();
    expect(screen.getByLabelText("Maximum Spend Logs Retention Period (Optional)")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("e.g., 7d, 30d")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save Settings" })).toBeInTheDocument();
  });

  it("should render a control for every spend logs cleanup knob", () => {
    renderWithProviders(<LoggingSettings />);

    expect(screen.getByLabelText("Spend Logs Cleanup Batch Size (Optional)")).toBeInTheDocument();
    expect(screen.getByLabelText("Spend Logs Cleanup Max Batches (Optional)")).toBeInTheDocument();
    expect(screen.getByLabelText("Spend Logs Cleanup Run Budget (Optional)")).toBeInTheDocument();
    expect(screen.getByLabelText("Spend Logs Cleanup Batch Timeout (Optional)")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("e.g., 1000")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("e.g., 500")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("e.g., 5m")).toBeInTheDocument();
    expect(screen.getByPlaceholderText("e.g., 30s")).toBeInTheDocument();
  });

  it("should toggle store prompts switch", async () => {
    const user = userEvent.setup();
    renderWithProviders(<LoggingSettings />);

    const switchElement = screen.getByRole("switch");
    expect(switchElement).not.toBeChecked();

    await user.click(switchElement);

    await waitFor(() => {
      expect(switchElement).toBeChecked();
    });
  });

  it("should update retention period input", async () => {
    const user = userEvent.setup();
    renderWithProviders(<LoggingSettings />);

    const retentionInput = screen.getByPlaceholderText("e.g., 7d, 30d");
    await user.type(retentionInput, "30d");

    expect(retentionInput).toHaveValue("30d");
  });

  it("should submit form with store prompts enabled and retention period", async () => {
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);

    const switchElement = screen.getByRole("switch");
    await user.click(switchElement);

    const retentionInput = screen.getByPlaceholderText("e.g., 7d, 30d");
    await user.type(retentionInput, "30d");

    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalledWith({
        store_prompts_in_spend_logs: true,
        maximum_spend_logs_retention_period: "30d",
      });
    });
    expect(clearedFieldNames()).not.toContain("maximum_spend_logs_retention_period");
  });

  it.each([
    [true, true],
    [false, false],
    ["true", true],
    ["false", false],
  ])("normalizes the stored store-prompts value %j to %s", async (storedValue, expected) => {
    mockUseProxyConfig.mockReturnValue({
      data: [
        {
          field_name: "store_prompts_in_spend_logs",
          field_type: "Boolean",
          field_description: "Store prompts in spend logs",
          field_value: storedValue,
          stored_in_db: true,
          field_default_value: false,
        },
      ],
      isLoading: false,
      refetch: mockRefetch,
    } as ReturnType<typeof useProxyConfig>);
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalledExactlyOnceWith({ store_prompts_in_spend_logs: expected });
    });
  });

  it("should submit every spend logs cleanup setting that has a value", async () => {
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);

    await user.click(screen.getByRole("switch"));
    await user.type(screen.getByPlaceholderText("e.g., 7d, 30d"), "30d");
    await user.type(screen.getByPlaceholderText("e.g., 1000"), "2000");
    await user.type(screen.getByPlaceholderText("e.g., 500"), "50");
    await user.type(screen.getByPlaceholderText("e.g., 5m"), "90s");
    await user.type(screen.getByPlaceholderText("e.g., 30s"), "10s");

    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    const expectedParams = {
      store_prompts_in_spend_logs: true,
      maximum_spend_logs_retention_period: "30d",
      maximum_spend_logs_cleanup_batch_size: 2000,
      maximum_spend_logs_cleanup_max_batches: 50,
      maximum_spend_logs_cleanup_run_budget: "90s",
      maximum_spend_logs_cleanup_batch_timeout: "10s",
    };

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalledWith(expectedParams);
    });
    expect(mockDeleteFieldAsync).not.toHaveBeenCalled();
  });

  it("should omit blank cleanup settings from the save payload instead of sending empty values", async () => {
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);

    await user.type(screen.getByPlaceholderText("e.g., 1000"), "2000");
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalled();
    });

    const submittedParams = mockMutateAsync.mock.calls[0][0];
    expect(submittedParams).not.toHaveProperty("maximum_spend_logs_retention_period");
    expect(submittedParams).not.toHaveProperty("maximum_spend_logs_cleanup_max_batches");
    expect(submittedParams).not.toHaveProperty("maximum_spend_logs_cleanup_run_budget");
    expect(submittedParams).not.toHaveProperty("maximum_spend_logs_cleanup_batch_timeout");
    expect(submittedParams).toEqual({
      store_prompts_in_spend_logs: false,
      maximum_spend_logs_cleanup_batch_size: 2000,
    });
  });

  it("should clear the stored value of every cleanup setting left blank", async () => {
    const user = userEvent.setup();
    withEveryOptionalFieldStored();

    renderWithProviders(<LoggingSettings />);

    await blankEveryOptionalField(user);
    await user.type(screen.getByPlaceholderText("e.g., 5m"), "10m");
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalled();
    });

    expect(clearedFieldNames().sort()).toEqual([
      "maximum_spend_logs_cleanup_batch_size",
      "maximum_spend_logs_cleanup_batch_timeout",
      "maximum_spend_logs_cleanup_max_batches",
      "maximum_spend_logs_retention_period",
    ]);
  });

  it("should delete retention period field when left empty on submit", async () => {
    const user = userEvent.setup();
    withEveryOptionalFieldStored();

    renderWithProviders(<LoggingSettings />);

    await blankEveryOptionalField(user);
    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    await waitFor(() => {
      expect(clearedFieldNames()).toContain("maximum_spend_logs_retention_period");
      expect(mockMutateAsync).toHaveBeenCalledWith({
        store_prompts_in_spend_logs: false,
      });
    });
  });

  it("shows inline Saved confirmation on successful submission", async () => {
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);

    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("shows an inline alert when saving fails and keeps user input", async () => {
    const user = userEvent.setup();
    mockMutateAsync.mockRejectedValue(new ApiError("Backend error", 500, { detail: "Backend error" }));

    renderWithProviders(<LoggingSettings />);

    const retentionInput = screen.getByPlaceholderText("e.g., 7d, 30d");
    await user.type(retentionInput, "14d");
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Backend error");
    expect(retentionInput).toHaveValue("14d");
  });

  it("maps server field errors onto the matching input and focuses it", async () => {
    mockMutateAsync.mockRejectedValue(
      new ApiError("Validation failed", 422, {
        detail: [
          {
            loc: ["body", "general_settings", "maximum_spend_logs_retention_period"],
            msg: "Invalid duration format",
          },
        ],
      }),
    );

    renderWithProviders(<LoggingSettings />);

    const retentionInput = screen.getByPlaceholderText("e.g., 7d, 30d");
    fireEvent.change(retentionInput, { target: { value: "bad" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("Invalid duration format")).toBeInTheDocument();
    expect(retentionInput).toHaveValue("bad");
    expect(retentionInput).toHaveAttribute("aria-invalid", "true");
    expect(retentionInput).toHaveFocus();
  });

  it("locks submit while saving and ignores duplicate clicks", async () => {
    let resolveSave!: (value: { message: string }) => void;
    mockMutateAsync.mockImplementation(
      () =>
        new Promise<{ message: string }>((resolve) => {
          resolveSave = resolve;
        }),
    );

    renderWithProviders(<LoggingSettings />);

    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    fireEvent.click(saveButton);
    fireEvent.click(saveButton);

    const savingButton = await screen.findByRole("button", { name: "Saving..." });
    expect(savingButton).toBeDisabled();
    expect(savingButton).toHaveAttribute("aria-busy", "true");
    expect(mockMutateAsync).toHaveBeenCalledTimes(1);

    resolveSave({ message: "ok" });
    expect(await screen.findByText("Saved")).toBeInTheDocument();
  });

  it("should render form with initial values from config data", () => {
    mockUseProxyConfig.mockReturnValue({
      data: [
        {
          field_name: "store_prompts_in_spend_logs",
          field_type: "bool",
          field_description: "Store prompts in spend logs",
          field_value: true,
          stored_in_db: true,
          field_default_value: false,
        },
        {
          field_name: "maximum_spend_logs_retention_period",
          field_type: "string",
          field_description: "Maximum retention period",
          field_value: "30d",
          stored_in_db: true,
          field_default_value: undefined,
        },
        {
          field_name: "maximum_spend_logs_cleanup_batch_size",
          field_type: "Integer",
          field_description: "Rows per delete",
          field_value: 2000,
          stored_in_db: true,
          field_default_value: 1000,
        },
        {
          field_name: "maximum_spend_logs_cleanup_max_batches",
          field_type: "Integer",
          field_description: "Deletes per table per run",
          field_value: 50,
          stored_in_db: true,
          field_default_value: 500,
        },
        {
          field_name: "maximum_spend_logs_cleanup_run_budget",
          field_type: "string",
          field_description: "Wall clock budget per run",
          field_value: "90s",
          stored_in_db: true,
          field_default_value: "5m",
        },
        {
          field_name: "maximum_spend_logs_cleanup_batch_timeout",
          field_type: "string",
          field_description: "Statement and lock timeout per batch",
          field_value: "10s",
          stored_in_db: true,
          field_default_value: "30s",
        },
      ],
      isLoading: false,
      refetch: mockRefetch,
    } as any);

    renderWithProviders(<LoggingSettings />);

    const switchElement = screen.getByRole("switch");
    const retentionInput = screen.getByPlaceholderText("e.g., 7d, 30d");

    expect(switchElement).toBeChecked();
    expect(retentionInput).toHaveValue("30d");
    expect(screen.getByPlaceholderText("e.g., 1000")).toHaveDisplayValue("2000");
    expect(screen.getByPlaceholderText("e.g., 500")).toHaveDisplayValue("50");
    expect(screen.getByPlaceholderText("e.g., 5m")).toHaveValue("90s");
    expect(screen.getByPlaceholderText("e.g., 30s")).toHaveValue("10s");
  });

  it("should reflect persisted values that arrive after the initial loading render", async () => {
    mockUseProxyConfig.mockReturnValue({
      data: undefined,
      isLoading: true,
      refetch: mockRefetch,
    } as unknown as ReturnType<typeof useProxyConfig>);

    const { rerender } = renderWithProviders(<LoggingSettings />);

    expect(screen.queryByRole("switch")).not.toBeInTheDocument();

    mockUseProxyConfig.mockReturnValue({
      data: [
        {
          field_name: "store_prompts_in_spend_logs",
          field_type: "bool",
          field_description: "Store prompts in spend logs",
          field_value: true,
          stored_in_db: true,
          field_default_value: false,
        },
        {
          field_name: "maximum_spend_logs_retention_period",
          field_type: "string",
          field_description: "Maximum retention period",
          field_value: "30d",
          stored_in_db: true,
          field_default_value: undefined,
        },
      ],
      isLoading: false,
      refetch: mockRefetch,
    } as unknown as ReturnType<typeof useProxyConfig>);

    rerender(<LoggingSettings />);

    await waitFor(() => {
      expect(screen.getByRole("switch")).toBeChecked();
    });
    expect(screen.getByPlaceholderText("e.g., 7d, 30d")).toHaveValue("30d");
  });

  it("should show skeleton loaders when config is loading", () => {
    mockUseProxyConfig.mockReturnValue({
      data: undefined,
      isLoading: true,
      refetch: mockRefetch,
    } as any);

    renderWithProviders(<LoggingSettings />);

    expect(screen.queryByRole("switch")).not.toBeInTheDocument();
    expect(screen.queryByPlaceholderText("e.g., 7d, 30d")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Save Settings" })).not.toBeInTheDocument();

    expect(document.querySelectorAll('[data-slot="skeleton"]').length).toBeGreaterThan(0);
  });

  it("should report an error and not claim success when clearing a field fails", async () => {
    const user = userEvent.setup();
    withEveryOptionalFieldStored();
    mockDeleteFieldAsync.mockRejectedValue(new Error("Field does not exist"));

    renderWithProviders(<LoggingSettings />);

    await blankEveryOptionalField(user);
    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    expect(await screen.findByRole("alert")).toHaveTextContent(/Failed to clear saved value for:/);
    expect(screen.queryByText("Saved")).not.toBeInTheDocument();
  });

  it("should clear fields one at a time, never concurrently", async () => {
    const user = userEvent.setup();
    withEveryOptionalFieldStored();
    let inFlight = 0;
    let maxInFlight = 0;

    mockDeleteFieldAsync.mockImplementation(async () => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      await Promise.resolve();
      inFlight -= 1;
      return { message: "deleted" };
    });

    renderWithProviders(<LoggingSettings />);

    await blankEveryOptionalField(user);
    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(maxInFlight).toBe(1);
    expect(mockDeleteFieldAsync.mock.calls.length).toBeGreaterThan(1);
  });

  it("should submit with only store prompts enabled when retention is empty", async () => {
    const user = userEvent.setup();

    renderWithProviders(<LoggingSettings />);

    const switchElement = screen.getByRole("switch");
    await user.click(switchElement);

    const saveButton = screen.getByRole("button", { name: "Save Settings" });
    await user.click(saveButton);

    await waitFor(() => {
      expect(mockMutateAsync).toHaveBeenCalledWith({
        store_prompts_in_spend_logs: true,
      });
    });
    expect(mockDeleteFieldAsync).not.toHaveBeenCalled();
  });

  it("should save on a proxy that has never stored these settings, without clearing anything", async () => {
    const user = userEvent.setup();
    mockDeleteFieldAsync.mockRejectedValue(new Error("Field name=... not in config"));

    renderWithProviders(<LoggingSettings />);

    const switchElement = screen.getByRole("switch");
    await user.click(switchElement);
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(mockDeleteFieldAsync).not.toHaveBeenCalled();
    expect(mockMutateAsync).toHaveBeenCalledWith({ store_prompts_in_spend_logs: true });
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("should still clear a field that does have a stored value", async () => {
    const user = userEvent.setup();
    withEveryOptionalFieldStored();

    renderWithProviders(<LoggingSettings />);

    await user.clear(screen.getByPlaceholderText("e.g., 5m"));
    await user.click(screen.getByRole("button", { name: "Save Settings" }));

    expect(await screen.findByText("Saved")).toBeInTheDocument();
    expect(clearedFieldNames()).toContain("maximum_spend_logs_cleanup_run_budget");
  });
  describe("numeric coercion parity", () => {
    it("should round a fractional batch size to a whole number, in the input and in the payload", async () => {
      const user = userEvent.setup();

      renderWithProviders(<LoggingSettings />);

      const batchSize = screen.getByPlaceholderText("e.g., 1000");
      await user.type(batchSize, "2000.7");
      await user.click(screen.getByRole("button", { name: "Save Settings" }));

      await waitFor(() => {
        expect(mockMutateAsync).toHaveBeenCalled();
      });
      expect(batchSize).toHaveDisplayValue("2001");
      expect(mockMutateAsync.mock.calls[0][0]).toEqual({
        store_prompts_in_spend_logs: false,
        maximum_spend_logs_cleanup_batch_size: 2001,
      });
      expect(typeof mockMutateAsync.mock.calls[0][0].maximum_spend_logs_cleanup_batch_size).toBe("number");
    });

    it("should raise a below-minimum batch size to one rather than sending it", async () => {
      const user = userEvent.setup();

      renderWithProviders(<LoggingSettings />);

      const batchSize = screen.getByPlaceholderText("e.g., 1000");
      await user.type(batchSize, "0");
      await user.click(screen.getByRole("button", { name: "Save Settings" }));

      await waitFor(() => {
        expect(mockMutateAsync).toHaveBeenCalled();
      });
      expect(batchSize).toHaveDisplayValue("1");
      expect(mockMutateAsync.mock.calls[0][0].maximum_spend_logs_cleanup_batch_size).toBe(1);
    });

    it("should send a trimmable duration exactly as typed, without coercion", async () => {
      const user = userEvent.setup();

      renderWithProviders(<LoggingSettings />);

      await user.type(screen.getByPlaceholderText("e.g., 7d, 30d"), "30d");
      await user.click(screen.getByRole("button", { name: "Save Settings" }));

      await waitFor(() => {
        expect(mockMutateAsync).toHaveBeenCalled();
      });
      expect(mockMutateAsync.mock.calls[0][0]).toEqual({
        store_prompts_in_spend_logs: false,
        maximum_spend_logs_retention_period: "30d",
      });
    });

    it("should keep a whitespace-only duration out of the payload", async () => {
      const user = userEvent.setup();

      renderWithProviders(<LoggingSettings />);

      await user.type(screen.getByPlaceholderText("e.g., 7d, 30d"), "   ");
      await user.click(screen.getByRole("button", { name: "Save Settings" }));

      await waitFor(() => {
        expect(mockMutateAsync).toHaveBeenCalled();
      });
      expect(mockMutateAsync.mock.calls[0][0]).toEqual({ store_prompts_in_spend_logs: false });
    });
  });
});
