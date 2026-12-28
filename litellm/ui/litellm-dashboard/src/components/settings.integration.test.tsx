import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { FormProvider, useForm } from "react-hook-form";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { toast } from "@/lib/toast";
import { renderWithProviders } from "../../tests/test-utils";
import { alertingSettingsCall, getCallbackConfigsCall, getCallbacksCall, setCallbacksCall } from "./networking";
import Settings, { backendCallbackLogoSrc, CallbackSelector } from "./settings";

vi.mock("./networking", () => ({
  getCallbacksCall: vi.fn(),
  getCallbackConfigsCall: vi.fn(),
  setCallbacksCall: vi.fn(),
  serviceHealthCheck: vi.fn(),
  deleteCallback: vi.fn(),
  alertingSettingsCall: vi.fn().mockResolvedValue([]),
}));

vi.mock("./alerting/alerting_settings", () => ({
  __esModule: true,
  default: () => <div>Mock Alerting Settings</div>,
}));

vi.mock("./email_settings", () => ({
  __esModule: true,
  default: () => <div>Mock Email Settings</div>,
}));

vi.mock("./CloudZeroCostTracking/CloudZeroCostTracking", () => ({
  __esModule: true,
  default: () => <div>Mock CloudZero Cost Tracking</div>,
}));

// Polyfill ResizeObserver for components relying on it in tests
if (typeof window !== "undefined" && !window.ResizeObserver) {
  window.ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}

beforeAll(() => {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })),
  });
});

const callbacksWithoutSlackAlerting = {
  callbacks: [],
  available_callbacks: {},
  alerts: [
    { name: "email", variables: { SMTP_HOST: null, SMTP_SENDER_EMAIL: null } },
    { name: "ms_teams", variables: { MS_TEAMS_WEBHOOK_URL: null } },
  ],
  alert_types: ["llm_exceptions", "spend_reports", "model_deprecation_warnings"],
  active_alerting_destinations: [],
};

const maskedDefaultWebhook = "http***********************hall";

const callbacksWithSlackWebhooks = (alertsToWebhook: Record<string, string | string[]>) => ({
  callbacks: [],
  available_callbacks: {},
  alerts: [
    {
      name: "slack",
      variables: { SLACK_WEBHOOK_URL: maskedDefaultWebhook },
      alerts_to_webhook: alertsToWebhook,
      active_alerts: ["llm_exceptions"],
    },
  ],
  alert_types: ["llm_exceptions"],
  active_alerting_destinations: ["slack"],
});

const webhookList = ["https://example.invalid/a", "https://example.invalid/b"];

const findAlertSwitch = async (label: string, checked: boolean) =>
  within(await screen.findByRole("row", { name: label })).findByRole("switch", { checked });

describe("Settings", () => {
  const defaultProps = {
    accessToken: "token",
    userRole: "admin",
    userID: "user-123",
    premiumUser: false,
  };
  const mockGetCallbacksCall = vi.mocked(getCallbacksCall);
  const mockGetCallbackConfigsCall = vi.mocked(getCallbackConfigsCall);
  const mockAlertingSettingsCall = vi.mocked(alertingSettingsCall);

  beforeEach(() => {
    vi.clearAllMocks();
    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [],
      available_callbacks: [],
      alerts: [],
    });
    mockGetCallbackConfigsCall.mockResolvedValue([]);
    mockAlertingSettingsCall.mockResolvedValue([]);
  });

  it("should render the logging callbacks tab when access token is provided", async () => {
    renderWithProviders(<Settings {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Logging & Alerts", level: 1 })).toBeInTheDocument();
    });
  });

  it("opens the tab selected by the URL", async () => {
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    expect(await screen.findByRole("tab", { name: "Alerting Types" })).toHaveAttribute("aria-selected", "true");
  });

  it("clears a Slack webhook override without saving the default webhook into the other rows", async () => {
    const custom = "https://example.invalid/exceptions";
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ llm_exceptions: custom }));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const exceptions = await screen.findByDisplayValue(custom);
    fireEvent.input(exceptions, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Changes", exact: true }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: { alert_to_webhook_url: { llm_exceptions: "" } },
      }),
    );
  });

  it("saves only the typed webhook and keeps overrides for alert types without a row", async () => {
    const typed = "https://example.invalid/hanging";
    const spendReports = "https://example.invalid/spend";
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ spend_reports: spendReports }));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const hanging = await screen.findByRole("row", { name: "LLM Requests Hanging" });
    fireEvent.input(within(hanging).getByDisplayValue(maskedDefaultWebhook), { target: { value: typed } });
    fireEvent.click(screen.getByRole("button", { name: "Save Changes", exact: true }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: { alert_to_webhook_url: { spend_reports: spendReports, llm_requests_hanging: typed } },
      }),
    );
  });

  it("clears rows an earlier save filled with the masked default webhook", async () => {
    const custom = "https://example.invalid/exceptions";
    mockGetCallbacksCall.mockResolvedValue(
      callbacksWithSlackWebhooks({ llm_exceptions: custom, budget_alerts: maskedDefaultWebhook }),
    );
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await screen.findByDisplayValue(custom);
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: { alert_to_webhook_url: { llm_exceptions: custom, budget_alerts: "" } },
      }),
    );
  });

  it("leaves webhooks out of a save where no webhook changed", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ llm_exceptions: "https://example.invalid/x" }));
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("LLM Exceptions", true));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: { alert_types: [] },
      }),
    );
  });

  it("sends nothing when Save is clicked without changes, even with a list of webhooks on one alert type", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ llm_exceptions: webhookList }));
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await screen.findByDisplayValue(webhookList.join(", "));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(toast.success).toHaveBeenCalledTimes(1));
    expect(setCallbacksCall).not.toHaveBeenCalled();
  });

  it("keeps a list of webhooks for one alert type when another row's webhook changes", async () => {
    const typed = "https://example.invalid/hanging";
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ llm_exceptions: webhookList }));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const hanging = await screen.findByRole("row", { name: "LLM Requests Hanging" });
    fireEvent.input(within(hanging).getByDisplayValue(maskedDefaultWebhook), { target: { value: typed } });
    fireEvent.click(screen.getByRole("button", { name: "Save Changes", exact: true }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: { alert_to_webhook_url: { llm_exceptions: webhookList, llm_requests_hanging: typed } },
      }),
    );
  });

  it("saves an edited comma-separated list of webhooks as a list", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithSlackWebhooks({ llm_exceptions: webhookList }));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const exceptions = await screen.findByDisplayValue(webhookList.join(", "));
    fireEvent.input(exceptions, { target: { value: "https://example.invalid/a, https://example.invalid/c" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Changes", exact: true }));

    await waitFor(() =>
      expect(setCallbacksCall).toHaveBeenCalledWith(defaultProps.accessToken, {
        general_settings: {
          alert_to_webhook_url: { llm_exceptions: ["https://example.invalid/a", "https://example.invalid/c"] },
        },
      }),
    );
  });

  it("turns Slack alerting on with a save when no alert destination is on", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("Model Deprecation Warnings", true));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.general_settings.alerting).toEqual(["slack"]);
  });

  it("saves the alert types without turning Slack on when config.yaml sets the alert destinations", async () => {
    mockGetCallbacksCall.mockResolvedValue({ ...callbacksWithoutSlackAlerting, alerting_set_in_config: true });
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("Model Deprecation Warnings", true));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.general_settings).not.toHaveProperty("alerting");
    expect(new Set(payload.general_settings.alert_types)).toEqual(new Set(["llm_exceptions", "spend_reports"]));
  });

  it("leaves Slack off with a save when MS Teams was turned on after the page loaded", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("Model Deprecation Warnings", true));
    mockGetCallbacksCall.mockResolvedValue({
      ...callbacksWithoutSlackAlerting,
      active_alerting_destinations: ["ms_teams"],
    });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.general_settings).not.toHaveProperty("alerting");
    expect(new Set(payload.general_settings.alert_types)).toEqual(new Set(["llm_exceptions", "spend_reports"]));
  });

  it("shows the alert types the proxy fires before Slack is set up and turns one off on click", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const deprecationWarnings = await findAlertSwitch("Model Deprecation Warnings", true);
    await user.click(deprecationWarnings);

    expect(deprecationWarnings).not.toBeChecked();
  });

  it("shows the enterprise link instead of the Region Outage Alerts switch for non-premium users", async () => {
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const row = await screen.findByRole("row", { name: /Region Outage Alerts/ });
    expect(within(row).getByRole("link", { name: /Enterprise Feature/ })).toBeInTheDocument();
    expect(within(row).queryByRole("switch")).not.toBeInTheDocument();
  });

  it("shows the Region Outage Alerts switch for premium users", async () => {
    renderWithProviders(<Settings {...defaultProps} premiumUser />, { searchParams: { tab: "alerting-types" } });

    const row = await screen.findByRole("row", { name: /Region Outage Alerts/ });
    expect(within(row).getByRole("switch")).toBeInTheDocument();
    expect(within(row).queryByRole("link")).not.toBeInTheDocument();
  });

  it("saves every other alert type, including ones without a switch, after one is turned off", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("Model Deprecation Warnings", true));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(new Set(payload.general_settings.alert_types)).toEqual(new Set(["llm_exceptions", "spend_reports"]));
  });

  it("saves the new set when one alert type is turned off and another turned on", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    await user.click(await findAlertSwitch("Model Deprecation Warnings", true));
    await user.click(await findAlertSwitch("All Alerts (daily summary of service and spend alerts)", false));
    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.general_settings).not.toHaveProperty("alert_to_webhook_url");
    expect(new Set(payload.general_settings.alert_types)).toEqual(
      new Set(["llm_exceptions", "spend_reports", "performance_alerts"]),
    );
  });

  it("saves a switch turned back on after an earlier save turned it off", async () => {
    mockGetCallbacksCall.mockResolvedValue(callbacksWithoutSlackAlerting);
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    const deprecationWarnings = await findAlertSwitch("Model Deprecation Warnings", true);
    const saveButton = screen.getByRole("button", { name: "Save Changes" });
    await user.click(deprecationWarnings);
    await user.click(saveButton);
    await waitFor(() => expect(toast.success).toHaveBeenCalledTimes(1));
    await user.click(deprecationWarnings);
    await user.click(saveButton);

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(2));
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[1];
    expect(new Set(payload.general_settings.alert_types)).toEqual(
      new Set(["llm_exceptions", "spend_reports", "model_deprecation_warnings"]),
    );
  });

  const openAlertingTypes = async (activeAlerts: string[]) => {
    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [],
      available_callbacks: {},
      alerts: [{ name: "slack", variables: {}, active_alerts: activeAlerts }],
    });
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });
    const save = screen.getByRole("button", { name: "Save Changes", exact: true });
    await waitFor(() => expect(save).toBeEnabled());
    const row = await screen.findByRole("row", { name: /LLM Exceptions/i });
    return { save, toggle: within(row).getByRole("switch") };
  };
  const sentSettings = () => vi.mocked(setCallbacksCall).mock.calls.map(([, payload]) => payload.general_settings);

  it("shows the success message after a save succeeds", async () => {
    const success = vi.spyOn(toast, "success");
    const { save } = await openAlertingTypes(["llm_exceptions"]);

    fireEvent.click(save);

    await waitFor(() => expect(success).toHaveBeenCalledWith("Alerts updated successfully"));
  });

  it("shows only the error when a save fails, and sends the change again on retry", async () => {
    const success = vi.spyOn(toast, "success");
    const failed = vi.spyOn(toast, "fromError");
    const failure = new Error("database unavailable");
    vi.mocked(setCallbacksCall).mockRejectedValueOnce(failure);
    const { save, toggle } = await openAlertingTypes(["llm_exceptions"]);

    fireEvent.click(toggle);
    fireEvent.click(save);
    await waitFor(() => expect(failed).toHaveBeenCalledWith(failure));
    await waitFor(() => expect(save).toBeEnabled());
    expect(success).not.toHaveBeenCalled();

    fireEvent.click(save);
    await waitFor(() => expect(success).toHaveBeenCalledTimes(1));
    expect(sentSettings().map((settings) => settings.alert_types)).toEqual([[], []]);
  });

  it("keeps Save disabled while the settings are loading", async () => {
    mockGetCallbacksCall.mockReturnValue(new Promise(() => {}));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    expect(screen.getByRole("button", { name: "Save Changes", exact: true })).toBeDisabled();
  });

  it("says why Save is off when the settings fail to load, and loads them on retry", async () => {
    mockGetCallbacksCall.mockRejectedValueOnce(new Error("database unavailable"));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });
    const save = screen.getByRole("button", { name: "Save Changes", exact: true });

    const notice = await screen.findByRole("alert");
    expect(notice).toHaveTextContent(
      "Could not load the saved alert settings, so saving is turned off until they load",
    );
    expect(save).toBeDisabled();

    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [],
      available_callbacks: {},
      alerts: [{ name: "slack", variables: {}, active_alerts: ["llm_exceptions"] }],
    });
    fireEvent.click(within(notice).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(save).toBeEnabled());
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    const row = await screen.findByRole("row", { name: /LLM Exceptions/i });
    expect(within(row).getByRole("switch")).toBeChecked();
  });

  it("keeps the notice and Save off when the retry fails too", async () => {
    mockGetCallbacksCall.mockRejectedValue(new Error("database unavailable"));
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });

    fireEvent.click(within(await screen.findByRole("alert")).getByRole("button", { name: "Retry" }));

    await waitFor(() => expect(mockGetCallbacksCall).toHaveBeenCalledTimes(2));
    expect(await screen.findByRole("alert")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save Changes", exact: true })).toBeDisabled();
    expect(setCallbacksCall).not.toHaveBeenCalled();
  });

  it("loads the callback field details on retry, so an edit after a failed load saves under the right names", async () => {
    mockGetCallbacksCall.mockRejectedValueOnce(new Error("database unavailable"));
    mockGetCallbackConfigsCall.mockRejectedValueOnce(new Error("database unavailable"));
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });
    const notice = await screen.findByRole("alert");

    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [{ name: "langfuse", variables: { LANGFUSE_HOST: "https://test.langfuse.com" } }],
      available_callbacks: {
        langfuse: {
          litellm_callback_name: "langfuse",
          litellm_callback_params: ["LANGFUSE_HOST"],
          ui_callback_name: "Langfuse",
        },
      },
      alerts: [],
    });
    mockGetCallbackConfigsCall.mockResolvedValue([
      {
        id: "langfuse",
        displayName: "Langfuse",
        dynamic_params: { langfuse_host: { type: "text", ui_name: "Host URL", required: false } },
      },
    ]);
    fireEvent.click(within(notice).getByRole("button", { name: "Retry" }));

    await user.click(screen.getByRole("tab", { name: "Logging Callbacks" }));
    await user.click(await screen.findByTestId("callback-actions-langfuse-success"));
    await user.click(await screen.findByTestId("callback-action-edit"));
    fireEvent.change(await screen.findByLabelText("Host URL"), { target: { value: "https://edited.langfuse.com" } });
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() =>
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith("token", {
        environment_variables: { callback: "langfuse", langfuse_host: "https://edited.langfuse.com" },
        litellm_settings: { success_callback: ["langfuse"] },
      }),
    );
  });

  it("keeps Save disabled while a save is running", async () => {
    const pending = Promise.withResolvers<void>();
    vi.mocked(setCallbacksCall).mockReturnValueOnce(pending.promise);
    const { save } = await openAlertingTypes(["llm_exceptions"]);

    fireEvent.click(save);
    await waitFor(() => expect(save).toBeDisabled());
    fireEvent.click(save);
    await act(async () => pending.resolve());

    await waitFor(() => expect(save).toBeEnabled());
    expect(setCallbacksCall).toHaveBeenCalledTimes(1);
  });

  it("leaves alert_types out when the selection ends where it started", async () => {
    const { save, toggle } = await openAlertingTypes(["llm_exceptions"]);

    fireEvent.click(toggle);
    fireEvent.click(toggle);
    fireEvent.click(save);

    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    expect(sentSettings()[0]).not.toHaveProperty("alert_types");
  });

  it("sends a changed selection once, then leaves it out of the next save", async () => {
    const { save, toggle } = await openAlertingTypes(["llm_exceptions"]);

    fireEvent.click(toggle);
    fireEvent.click(save);
    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(save).toBeEnabled());
    fireEvent.click(save);
    await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(2));

    expect(sentSettings()[0]).toHaveProperty("alert_types", []);
    expect(sentSettings()[1]).not.toHaveProperty("alert_types");
  });

  describe("agent change alerts", () => {
    const changeAlerts = ["agent_change_proposed", "agent_change_decided"];
    const openWith = async (slack: Record<string, unknown>, response: Record<string, unknown> = {}) => {
      const alert = { name: "slack", variables: { SLACK_WEBHOOK_URL: null }, alerts_to_webhook: null, ...slack };
      const callbacks = { callbacks: [], available_callbacks: [], alerts: [alert], ...response };
      mockGetCallbacksCall.mockResolvedValue(callbacks);
      renderWithProviders(<Settings {...defaultProps} />, { searchParams: { tab: "alerting-types" } });
      const save = screen.getByRole("button", { name: "Save Changes" });
      await waitFor(() => expect(save).toBeEnabled());
      return save;
    };
    const savedOnce = async (save: HTMLElement) => {
      fireEvent.click(save);
      await waitFor(() => expect(setCallbacksCall).toHaveBeenCalledTimes(1));
      return sentSettings()[0];
    };
    const sentWebhooks = (settings: ReturnType<typeof sentSettings>[number]) =>
      Object.keys(settings?.alert_to_webhook_url ?? {}).filter((key) => changeAlerts.includes(key));

    it("are not offered or saved while change requests are off", async () => {
      const save = await openWith({ active_alerts: ["llm_exceptions"] });

      expect(screen.queryByText("Agent change proposed")).not.toBeInTheDocument();
      expect(screen.queryByText("Agent change decided")).not.toBeInTheDocument();
      expect(sentWebhooks(await savedOnce(save))).toEqual([]);
    });

    it("are offered while on, without joining a stored list or gaining a webhook", async () => {
      const save = await openWith({ active_alerts: ["llm_exceptions"] }, { agent_change_alerts: true });

      const row = screen.getByRole("row", { name: /Agent change proposed/i });
      expect(within(row).getByRole("switch")).not.toBeChecked();
      expect(screen.getByText("Agent change decided")).toBeInTheDocument();
      const unchanged = await savedOnce(save);
      expect(unchanged).not.toHaveProperty("alert_types");
      expect(sentWebhooks(unchanged)).toEqual([]);
    });

    it("are saved like the others when switched on", async () => {
      const save = await openWith({ active_alerts: ["llm_exceptions"] }, { agent_change_alerts: true });

      fireEvent.click(within(screen.getByRole("row", { name: /Agent change decided/i })).getByRole("switch"));

      expect(await savedOnce(save)).toHaveProperty("alert_types", ["llm_exceptions", "agent_change_decided"]);
    });

    it("keep what was stored for them while their rows are hidden", async () => {
      const urls = ["https://example.invalid/one", "https://example.invalid/two"];
      const save = await openWith({
        active_alerts: ["llm_exceptions", "agent_change_proposed"],
        alerts_to_webhook: { agent_change_proposed: urls },
      });

      fireEvent.click(within(screen.getByRole("row", { name: /LLM Exceptions/i })).getByRole("switch"));
      const settings = await savedOnce(save);

      expect(screen.queryByText("Agent change proposed")).not.toBeInTheDocument();
      expect(settings).toHaveProperty("alert_types", ["agent_change_proposed"]);
      expect(settings).not.toHaveProperty("alert_to_webhook_url");
    });
  });

  it("opens callback creation from inside the Logging Callbacks tab only", async () => {
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />);

    const panel = screen.getByRole("tabpanel", { name: "Logging Callbacks" });
    expect(within(panel).getByRole("heading", { name: "Active Logging Callbacks" })).toBeInTheDocument();
    await user.click(within(panel).getByRole("button", { name: "Add Callback" }));
    expect(screen.getByRole("dialog", { name: "Add Logging Callback" })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await user.click(screen.getByRole("tab", { name: "Alerting Types" }));
    expect(screen.queryByRole("button", { name: "Add Callback" })).not.toBeInTheDocument();
  });

  it("should display additional settings tabs", async () => {
    renderWithProviders(<Settings {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByText("CloudZero Cost Tracking")).toBeInTheDocument();
      expect(screen.getByText("Alerting Types")).toBeInTheDocument();
      expect(screen.getByText("Alerting Settings")).toBeInTheDocument();
      expect(screen.getByText("Email Alerts")).toBeInTheDocument();
    });
  });

  it("should load callback configs from the backend when access token is provided", async () => {
    renderWithProviders(<Settings {...defaultProps} />);

    await waitFor(() => {
      expect(mockGetCallbackConfigsCall).toHaveBeenCalledWith(defaultProps.accessToken);
    });
  });

  const openLangfuseEditModal = async () => {
    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [
        {
          name: "langfuse",
          variables: {
            LANGFUSE_PUBLIC_KEY: "test-public-key",
            LANGFUSE_SECRET_KEY: "test-secret-key",
            LANGFUSE_HOST: "https://test.langfuse.com",
            SLACK_WEBHOOK_URL: null,
            OPENMETER_API_KEY: null,
          },
        },
      ],
      available_callbacks: {
        langfuse: {
          litellm_callback_name: "langfuse",
          litellm_callback_params: ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST"],
          ui_callback_name: "Langfuse",
        },
      },
      alerts: [],
    });

    mockGetCallbackConfigsCall.mockResolvedValue([
      {
        id: "langfuse",
        displayName: "Langfuse",
        dynamic_params: {
          LANGFUSE_PUBLIC_KEY: { type: "text", ui_name: "Public Key", required: true },
          LANGFUSE_SECRET_KEY: { type: "password", ui_name: "Secret Key", required: true },
          LANGFUSE_HOST: { type: "text", ui_name: "Host", required: false },
        },
      },
    ]);

    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Logging & Alerts", level: 1 })).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText("Langfuse")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("callback-actions-langfuse-success"));
    await user.click(await screen.findByTestId("callback-action-edit"));

    await waitFor(() => {
      expect(screen.getByText("Edit Callback Settings")).toBeInTheDocument();
    });

    return user;
  };

  it("should display edit modal with fields when edit is clicked", async () => {
    await openLangfuseEditModal();

    await waitFor(() => {
      expect(screen.getByText("Public Key")).toBeInTheDocument();
      expect(screen.getByText("Secret Key")).toBeInTheDocument();
      expect(screen.getByText("Host")).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByLabelText("Public Key")).toHaveValue("test-public-key");
    });
    expect(screen.getByLabelText("Secret Key")).toHaveValue("test-secret-key");
    expect(screen.getByLabelText("Host")).toHaveValue("https://test.langfuse.com");

    const danglingLabels = [...document.querySelectorAll("label[for]")].filter(
      (label) => document.getElementById(label.getAttribute("for") as string) === null,
    );
    expect(danglingLabels).toEqual([]);
  });

  it("should post the edited callback variables when the edit modal is saved", async () => {
    const user = await openLangfuseEditModal();

    await waitFor(() => {
      expect(screen.getByLabelText("Host")).toHaveValue("https://test.langfuse.com");
    });

    await user.clear(screen.getByLabelText("Host"));
    fireEvent.change(screen.getByLabelText("Host"), { target: { value: "https://edited.langfuse.com" } });
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith("token", {
        environment_variables: {
          callback: "langfuse",
          LANGFUSE_PUBLIC_KEY: "test-public-key",
          LANGFUSE_SECRET_KEY: "test-secret-key",
          LANGFUSE_HOST: "https://edited.langfuse.com",
        },
        litellm_settings: { success_callback: ["langfuse"] },
      });
    });
  });

  it("should block the edit submit when a required field is emptied", async () => {
    const user = await openLangfuseEditModal();

    await waitFor(() => {
      expect(screen.getByLabelText("Public Key")).toHaveValue("test-public-key");
    });

    await user.clear(screen.getByLabelText("Public Key"));
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    expect(await screen.findByText("Please enter the public key")).toBeInTheDocument();
    expect(vi.mocked(setCallbacksCall)).not.toHaveBeenCalled();
  });

  const mockOtelCallback = (variables: Record<string, string | null>) => {
    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [{ name: "otel", variables }],
      available_callbacks: {
        otel: {
          litellm_callback_name: "otel",
          litellm_callback_params: ["OTEL_EXPORTER", "OTEL_EXPORTER_OTLP_PROTOCOL", "OTEL_ENDPOINT", "OTEL_HEADERS"],
          ui_callback_name: "OpenTelemetry",
        },
      },
      alerts: [],
    });
    mockGetCallbackConfigsCall.mockResolvedValue([
      {
        id: "otel",
        displayName: "Open Telemetry",
        dynamic_params: {
          otel_endpoint: { type: "text", ui_name: "Endpoint URL", required: true },
          otel_exporter_otlp_protocol: {
            type: "select",
            ui_name: "Export Protocol",
            options: ["http/protobuf", "http/json"],
            required: false,
          },
          LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS: {
            type: "boolean",
            ui_name: "Emit Background Service Spans",
            default: "true",
            required: false,
          },
        },
      },
    ]);
  };

  const openOtelEditModal = async () => {
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />);
    await user.click(await screen.findByTestId("callback-actions-otel-success"));
    await user.click(await screen.findByTestId("callback-action-edit"));
    return user;
  };

  it("shows the background service span toggle on by default and saves it off", async () => {
    const envVar = "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS";
    mockOtelCallback({ OTEL_ENDPOINT: "http://collector:4318", [envVar]: null });
    const user = await openOtelEditModal();

    const toggle = await screen.findByRole("switch", { name: "Emit Background Service Spans" });
    expect(toggle).toBeChecked();
    await user.click(toggle);
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({ environment_variables: expect.objectContaining({ [envVar]: "false" }) }),
      );
    });
  });

  it("should post the chosen export protocol when a select dynamic param is saved", async () => {
    mockOtelCallback({ OTEL_ENDPOINT: "http://collector:4318" });
    const user = await openOtelEditModal();

    expect(await screen.findByLabelText("Endpoint URL")).toHaveValue("http://collector:4318");
    await user.click(screen.getByLabelText("Export Protocol"));
    await user.click(await screen.findByRole("option", { name: "http/json" }));
    expect(screen.getByLabelText("Export Protocol")).toHaveTextContent("http/json");

    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          environment_variables: expect.objectContaining({
            callback: "otel",
            otel_endpoint: "http://collector:4318",
            otel_exporter_otlp_protocol: "http/json",
          }),
        }),
      );
    });
  });

  it("should show the saved export protocol in the edit modal and keep it on an unchanged save", async () => {
    mockOtelCallback({ OTEL_ENDPOINT: "http://collector:4318", OTEL_EXPORTER_OTLP_PROTOCOL: "http/json" });
    const user = await openOtelEditModal();

    expect(await screen.findByLabelText("Endpoint URL")).toHaveValue("http://collector:4318");
    expect(screen.getByLabelText("Export Protocol")).toHaveTextContent("http/json");

    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith("token", {
        environment_variables: {
          callback: "otel",
          otel_endpoint: "http://collector:4318",
          otel_exporter_otlp_protocol: "http/json",
        },
        litellm_settings: { success_callback: ["otel"] },
      });
    });
  });

  const mockS3Callback = (variables: Record<string, string | null>, callbackName = "s3") => {
    mockGetCallbacksCall.mockResolvedValue({
      callbacks: [{ name: callbackName, variables }],
      available_callbacks: {
        s3: {
          litellm_callback_name: "s3",
          litellm_callback_params: [
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_REGION_NAME",
            "S3_LOG_PROMPTS_ONLY",
            "S3_PARTITION_GRANULARITY",
          ],
          ui_callback_name: "s3 Bucket (AWS)",
        },
      },
      alerts: [],
    });
    mockGetCallbackConfigsCall.mockResolvedValue([
      {
        id: "s3",
        displayName: "S3",
        dynamic_params: {
          s3_bucket_name: { type: "text", ui_name: "S3 Bucket Name", required: false },
          s3_log_prompts_only: { type: "boolean", ui_name: "Log Prompts Only", required: false },
          s3_partition_granularity: {
            type: "select",
            ui_name: "Folder Partitioning",
            options: ["day", "hour"],
            required: false,
          },
        },
      },
    ]);
  };

  const openS3EditModal = async (callbackName = "s3") => {
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />);
    await user.click(await screen.findByTestId(`callback-actions-${callbackName}-success`));
    await user.click(await screen.findByTestId("callback-action-edit"));
    return user;
  };

  it("should render a saved boolean dynamic param as a checked switch and post false when toggled off", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: "true" });
    const user = await openS3EditModal();

    const promptsOnlySwitch = await screen.findByRole("switch", { name: "Log Prompts Only" });
    expect(promptsOnlySwitch).toBeChecked();

    await user.click(promptsOnlySwitch);
    expect(promptsOnlySwitch).not.toBeChecked();
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          environment_variables: expect.objectContaining({ callback: "s3", s3_log_prompts_only: "false" }),
        }),
      );
    });
  });

  it("should render an unset boolean dynamic param as an unchecked switch and post true when toggled on", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null });
    const user = await openS3EditModal();

    const promptsOnlySwitch = await screen.findByRole("switch", { name: "Log Prompts Only" });
    expect(promptsOnlySwitch).not.toBeChecked();

    await user.click(promptsOnlySwitch);
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          environment_variables: expect.objectContaining({ callback: "s3", s3_log_prompts_only: "true" }),
        }),
      );
    });
  });

  it.each(["True", "1"])("should render a boolean dynamic param stored as %s as a checked switch", async (stored) => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: stored });
    await openS3EditModal();

    expect(await screen.findByRole("switch", { name: "Log Prompts Only" })).toBeChecked();
  });

  it("should resolve the s3_v2 callback to the s3 dynamic params and post under the s3_v2 name", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null }, "s3_v2");
    const user = await openS3EditModal("s3_v2");

    const promptsOnlySwitch = await screen.findByRole("switch", { name: "Log Prompts Only" });
    expect(promptsOnlySwitch).not.toBeChecked();
    expect(within(screen.getByRole("dialog")).getByRole("combobox", { name: "Callback" })).toHaveValue("S3");

    await user.click(promptsOnlySwitch);
    await user.click(within(screen.getByRole("dialog")).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          environment_variables: expect.objectContaining({ callback: "s3_v2", s3_log_prompts_only: "true" }),
          litellm_settings: { success_callback: ["s3_v2"] },
        }),
      );
    });
  });

  it("should show the saved s3_v2 folder partitioning and post the newly selected value", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null, S3_PARTITION_GRANULARITY: "hour" }, "s3_v2");
    const user = await openS3EditModal("s3_v2");

    const dialog = screen.getByRole("dialog");
    const partitioning = await within(dialog).findByRole("combobox", { name: "Folder Partitioning" });
    expect(partitioning).toHaveTextContent("hour");

    await user.click(partitioning);
    await user.click(await screen.findByRole("option", { name: "day" }));
    await user.click(within(dialog).getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          environment_variables: expect.objectContaining({ callback: "s3_v2", s3_partition_granularity: "day" }),
          litellm_settings: { success_callback: ["s3_v2"] },
        }),
      );
    });
  });

  it("should post the saved s3_v2 folder partitioning when unchanged", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null, S3_PARTITION_GRANULARITY: "hour" }, "s3_v2");
    const user = await openS3EditModal("s3_v2");

    const dialog = screen.getByRole("dialog");
    const partitioning = await within(dialog).findByRole("combobox", { name: "Folder Partitioning" });
    expect(partitioning).toHaveTextContent("hour");

    await user.click(await within(dialog).findByRole("button", { name: "Save Changes" }));
    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.environment_variables.s3_partition_granularity).toBe("hour");
  });

  it("should leave an unset s3_v2 folder partitioning out of the save payload", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null, S3_PARTITION_GRANULARITY: null }, "s3_v2");
    const user = await openS3EditModal("s3_v2");

    const dialog = screen.getByRole("dialog");
    const partitioning = await within(dialog).findByRole("combobox", { name: "Folder Partitioning" });
    expect(partitioning).toHaveTextContent("Select folder partitioning");
    expect(partitioning).not.toHaveTextContent(/day|hour/i);

    await user.click(await within(dialog).findByRole("button", { name: "Save Changes" }));
    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(Object.keys(payload.environment_variables)).not.toContain("s3_partition_granularity");
    expect(payload.environment_variables.callback).toBe("s3_v2");
  });

  it("should not offer folder partitioning for the legacy s3 callback, which cannot honour it", async () => {
    mockS3Callback({ S3_LOG_PROMPTS_ONLY: null, S3_PARTITION_GRANULARITY: null });
    const user = await openS3EditModal();

    const dialog = screen.getByRole("dialog");
    await within(dialog).findByRole("switch", { name: "Log Prompts Only" });
    expect(within(dialog).queryByRole("combobox", { name: "Folder Partitioning" })).not.toBeInTheDocument();

    await user.click(within(dialog).getByRole("button", { name: "Save Changes" }));
    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledTimes(1);
    });
    const [, payload] = vi.mocked(setCallbacksCall).mock.calls[0];
    expect(payload.environment_variables).not.toHaveProperty("s3_partition_granularity");
    expect(payload.environment_variables).not.toHaveProperty("S3_PARTITION_GRANULARITY");
  });

  it("should send the typed webhook url for an alert type when the alerting tab is saved", async () => {
    const user = userEvent.setup();
    renderWithProviders(<Settings {...defaultProps} />);

    await user.click(await screen.findByRole("tab", { name: "Alerting Types" }));

    const webhookInput = document.querySelector('input[name="llm_exceptions"]') as HTMLInputElement;
    expect(webhookInput).not.toBeNull();
    fireEvent.change(webhookInput, { target: { value: "https://hooks.example.com/llm-exceptions" } });

    await user.click(screen.getByRole("button", { name: "Save Changes" }));

    await waitFor(() => {
      expect(vi.mocked(setCallbacksCall)).toHaveBeenCalledWith("token", {
        general_settings: expect.objectContaining({
          alert_to_webhook_url: expect.objectContaining({
            llm_exceptions: "https://hooks.example.com/llm-exceptions",
          }),
        }),
      });
    });
  });

  it("should hold the callbacks table in loading state until the fetch settles", async () => {
    let resolveCallbacks: (value: {
      callbacks: never[];
      available_callbacks: never[];
      alerts: never[];
    }) => void = () => {};
    mockGetCallbacksCall.mockReturnValue(
      new Promise((resolve) => {
        resolveCallbacks = resolve;
      }),
    );

    renderWithProviders(<Settings {...defaultProps} />);

    expect(screen.getAllByTestId("skeleton-row").length).toBeGreaterThan(0);

    await act(async () => {
      resolveCallbacks({ callbacks: [], available_callbacks: [], alerts: [] });
    });

    await waitFor(() => {
      expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument();
    });
    expect(screen.getByText("No callbacks configured")).toBeInTheDocument();
  });

  it("should resolve loading without fetching when the user id is missing", async () => {
    renderWithProviders(<Settings {...defaultProps} userID={null as unknown as string} />);

    await waitFor(() => {
      expect(screen.queryByTestId("skeleton-row")).not.toBeInTheDocument();
    });
    expect(mockGetCallbacksCall).not.toHaveBeenCalled();
    expect(screen.getByText("No callbacks configured")).toBeInTheDocument();
  });

  it("should display CloudZero Cost Tracking tab", async () => {
    renderWithProviders(<Settings {...defaultProps} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Logging & Alerts", level: 1 })).toBeInTheDocument();
    });

    expect(screen.getByText("CloudZero Cost Tracking")).toBeInTheDocument();
  });
});

describe("backendCallbackLogoSrc", () => {
  it("prefixes bare filenames with the assets logo folder", () => {
    expect(backendCallbackLogoSrc("datadog.png")).toBe("/ui/assets/logos/datadog.png");
  });

  it("passes through urls, data uris, and paths untouched", () => {
    expect(backendCallbackLogoSrc("https://logos.example.com/x.png")).toBe("https://logos.example.com/x.png");
    expect(backendCallbackLogoSrc("data:image/png;base64,abc")).toBe("data:image/png;base64,abc");
    expect(backendCallbackLogoSrc("/custom/path.png")).toBe("/custom/path.png");
  });

  it("returns undefined when the backend provides no logo", () => {
    expect(backendCallbackLogoSrc(undefined)).toBeUndefined();
    expect(backendCallbackLogoSrc(null)).toBeUndefined();
    expect(backendCallbackLogoSrc("")).toBeUndefined();
  });
});

const CallbackSelectorHarness = ({
  callbackConfigs,
}: {
  callbackConfigs: { id: string; displayName: string; logo?: string }[];
}) => {
  const form = useForm<Record<string, string>>();
  return (
    <FormProvider {...form}>
      <CallbackSelector callbackConfigs={callbackConfigs} selectedCallback={null} onCallbackChange={vi.fn()} />
    </FormProvider>
  );
};

describe("CallbackSelector logos", () => {
  it("resolves backend logos per entry: bare filename, external url, and missing logo", async () => {
    const callbackConfigs = [
      { id: "langfuse", displayName: "Langfuse", logo: "langfuse.png" },
      { id: "hosted", displayName: "Hosted", logo: "https://logos.example.com/hosted.png" },
      { id: "nologo", displayName: "NoLogo" },
    ];

    render(<CallbackSelectorHarness callbackConfigs={callbackConfigs} />);

    await userEvent.click(screen.getByRole("combobox"));

    expect(await screen.findByAltText("Langfuse logo")).toHaveAttribute("src", "/ui/assets/logos/langfuse.png");
    expect(screen.getByAltText("Hosted logo")).toHaveAttribute("src", "https://logos.example.com/hosted.png");
    expect(screen.queryByAltText("NoLogo logo")).not.toBeInTheDocument();
    expect(screen.getByText("N")).toBeInTheDocument();
  });
});
