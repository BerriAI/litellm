import {
  fireEvent,
  renderWithProviders,
  screen,
  testQueryClient,
  waitFor,
  within,
} from "../../../../../tests/test-utils";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GeneralSettings from "./GeneralSettings";
import { apiClient } from "@/components/networking";

vi.mock("@/components/networking", () => ({
  apiClient: {
    get: vi.fn(),
    post: vi.fn(),
  },
}));

vi.mock("@/components/router_settings", () => ({ default: () => null }));
vi.mock("@/components/Settings/RouterSettings/Fallbacks/Fallbacks", () => ({ default: () => null }));
vi.mock("@/components/routing_groups", () => ({ default: () => null }));

// Mirrors the /config/list ordering: the two prompt-caching rows sit between the
// General-tab rows in the unfiltered response but are filtered out of the General
// tab's table, so any index-based lookup into the unfiltered array reads the wrong
// row for every field rendered after them.
const SETTINGS_FIXTURE = [
  {
    field_name: "budget_exceeded_throttle_percentage",
    field_type: "Float",
    field_value: null,
    field_description: "throttle fraction",
    stored_in_db: null,
    field_default_value: null,
  },
  {
    field_name: "enable_anthropic_prompt_caching",
    field_type: "Boolean",
    field_value: true,
    field_description: "prompt caching toggle",
    stored_in_db: true,
    field_tab: "prompt_caching",
    field_default_value: false,
  },
  {
    field_name: "anthropic_prompt_caching_ttl",
    field_type: "Select",
    field_value: "5m",
    field_description: "prompt caching ttl",
    stored_in_db: true,
    field_options: ["5m", "1h"],
    field_tab: "prompt_caching",
    field_default_value: null,
  },
  {
    field_name: "openai_system_messages_first",
    field_type: "Boolean",
    field_value: false,
    field_description: "openai system first toggle",
    stored_in_db: null,
    field_tab: "prompt_caching",
    field_default_value: false,
  },
  {
    field_name: "max_ui_session_budget",
    field_type: "Dollar",
    field_value: 7.5,
    field_description: "dashboard session budget",
    stored_in_db: true,
    field_default_value: 1.0,
  },
];

const settingsRow = async (fieldName: string) => {
  const cell = await screen.findByText(fieldName);
  const row = cell.closest("tr");
  expect(row).not.toBeNull();
  return row as HTMLElement;
};

const numericValueIn = (row: HTMLElement) => Number((within(row).getByRole("spinbutton") as HTMLInputElement).value);

const mockGeneralSettingsList = (items: unknown[]) => {
  vi.mocked(apiClient.get).mockResolvedValue(items);
};

describe("GeneralSettings General tab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    mockGeneralSettingsList([...SETTINGS_FIXTURE.map((s) => ({ ...s }))]);
    vi.mocked(apiClient.post).mockResolvedValue({});
  });

  it.each([
    ["maximum_spend_logs_retention_period", null, "7d"],
    ["maximum_health_check_retention_period", "30d", "14d"],
    ["maximum_daily_tag_spend_retention_period", undefined, "90d"],
    ["maximum_spend_logs_cleanup_run_budget", "5m", "10m"],
    ["maximum_spend_logs_cleanup_batch_timeout", "", "45s"],
    ["mcp_client_id_header", "x-client-id", "X-MCP-Client.ID"],
    ["safeguards_classifier_model", null, "jev"],
  ])("displays, updates and resets the String setting %s", async (fieldName, initialValue, updatedValue) => {
    mockGeneralSettingsList([
      ...SETTINGS_FIXTURE,
      {
        field_name: fieldName,
        field_type: "String",
        field_value: initialValue,
        field_description: "string setting",
        stored_in_db: initialValue != null,
        field_default_value: null,
      },
    ]);
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));
    const input = await screen.findByRole("textbox", { name: fieldName });
    expect(input).toHaveValue(initialValue ?? "");
    fireEvent.change(input, { target: { value: updatedValue } });
    const row = screen.getByRole("row", { name: new RegExp(fieldName) });
    await user.click(within(row).getByRole("button", { name: "Update" }));
    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/field/update", {
        accessToken: "token",
        body: {
          field_name: fieldName,
          field_value: updatedValue,
          config_type: "general_settings",
        },
      });
    });
    expect(within(row).getByText("In DB")).toBeInTheDocument();
    expect(within(row).getByRole("status")).toHaveTextContent(/saved/i);
    await user.click(within(row).getByRole("button", { name: new RegExp(`reset ${fieldName}`, "i") }));
    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/field/delete", {
        accessToken: "token",
        body: {
          field_name: fieldName,
          config_type: "general_settings",
        },
      });
    });
    expect(input).toHaveValue("");
  });

  it("updates max_ui_session_budget with its own value, not the value at its filtered index", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(screen.getByText("General"));
    const row = await settingsRow("max_ui_session_budget");

    await user.click(within(row).getByRole("button", { name: /update/i }));

    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/field/update", {
        accessToken: "token",
        body: {
          field_name: "max_ui_session_budget",
          field_value: 7.5,
          config_type: "general_settings",
        },
      });
    });
  });

  it("reset shows the field's default value instead of an empty input", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(screen.getByText("General"));
    const row = await settingsRow("max_ui_session_budget");
    expect(numericValueIn(row)).toBe(7.5);

    await user.click(within(row).getByRole("button", { name: /reset max_ui_session_budget/i }));

    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/field/delete", {
        accessToken: "token",
        body: {
          field_name: "max_ui_session_budget",
          config_type: "general_settings",
        },
      });
    });
    expect(numericValueIn(row)).toBe(1);
  });

  it("locks Update while saving so rapid double-clicks only send one request", async () => {
    const user = userEvent.setup();
    let resolvePost!: (value: unknown) => void;
    vi.mocked(apiClient.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePost = resolve;
        }),
    );

    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));
    const row = await settingsRow("max_ui_session_budget");
    const updateButton = within(row).getByRole("button", { name: /update/i });

    await user.click(updateButton);
    await user.click(updateButton);

    expect(apiClient.post).toHaveBeenCalledTimes(1);
    expect(updateButton).toBeDisabled();
    expect(updateButton).toHaveAttribute("aria-busy", "true");

    resolvePost({});
    expect(await within(row).findByRole("status")).toHaveTextContent(/saved/i);
  });

  it("shows a FormErrorAlert and preserves user input when update fails", async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.post).mockRejectedValue(new Error("Invalid config field value"));

    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));
    const row = await settingsRow("max_ui_session_budget");
    const spinbutton = within(row).getByRole("spinbutton");
    fireEvent.change(spinbutton, { target: { value: "12.5" } });

    await user.click(within(row).getByRole("button", { name: /update/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/invalid config field value/i);
    expect(within(row).queryByRole("status")).not.toBeInTheDocument();
    expect(numericValueIn(row)).toBe(12.5);
  });

  it("preserves unsaved edits in another row when an Update or Reset completes", async () => {
    const user = userEvent.setup();
    let resolvePost!: (value: unknown) => void;
    vi.mocked(apiClient.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePost = resolve;
        }),
    );

    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));

    const budgetRow = await settingsRow("max_ui_session_budget");
    const throttleRow = await settingsRow("budget_exceeded_throttle_percentage");

    await user.click(within(budgetRow).getByRole("button", { name: /update/i }));
    expect(within(budgetRow).getByRole("spinbutton")).toBeDisabled();
    expect(within(throttleRow).getByRole("spinbutton")).toBeEnabled();
    fireEvent.change(within(throttleRow).getByRole("spinbutton"), { target: { value: "0.75" } });
    expect(numericValueIn(throttleRow)).toBe(0.75);

    resolvePost({});
    expect(await within(budgetRow).findByRole("status")).toHaveTextContent(/saved/i);
    expect(within(budgetRow).getByRole("spinbutton")).toBeEnabled();
    expect(numericValueIn(throttleRow)).toBe(0.75);

    vi.mocked(apiClient.post).mockImplementation(
      () =>
        new Promise((resolve) => {
          resolvePost = resolve;
        }),
    );
    await user.click(within(budgetRow).getByRole("button", { name: /reset max_ui_session_budget/i }));
    expect(within(budgetRow).getByRole("spinbutton")).toBeDisabled();
    fireEvent.change(within(throttleRow).getByRole("spinbutton"), { target: { value: "0.5" } });

    resolvePost({});
    expect(await within(budgetRow).findByRole("status")).toHaveTextContent(/saved/i);
    expect(numericValueIn(throttleRow)).toBe(0.5);
  });

  it("merges fresh refetched settings into untouched rows while preserving edited rows", async () => {
    const user = userEvent.setup();
    vi.mocked(apiClient.get)
      .mockResolvedValueOnce(SETTINGS_FIXTURE)
      .mockResolvedValueOnce(
        SETTINGS_FIXTURE.map((item) => {
          if (item.field_name === "max_ui_session_budget") {
            return { ...item, field_value: 99 };
          }
          if (item.field_name === "budget_exceeded_throttle_percentage") {
            return { ...item, field_value: 0.4 };
          }
          return item;
        }),
      );

    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));

    const budgetRow = await settingsRow("max_ui_session_budget");
    const throttleRow = await settingsRow("budget_exceeded_throttle_percentage");

    fireEvent.change(within(throttleRow).getByRole("spinbutton"), { target: { value: "0.85" } });
    expect(numericValueIn(throttleRow)).toBe(0.85);

    await testQueryClient.invalidateQueries();

    await waitFor(() => {
      expect(numericValueIn(budgetRow)).toBe(99);
    });
    expect(numericValueIn(throttleRow)).toBe(0.85);
  });

  it("synchronizes displayed List input text when a refetched value updates an untouched stored List", async () => {
    const user = userEvent.setup();
    const initialListRow = {
      field_name: "allowed_ips",
      field_type: "List",
      field_value: ["10.0.0.1", "10.0.0.2"],
      field_description: "Allowed IP list",
      stored_in_db: true,
      field_default_value: null,
    };
    vi.mocked(apiClient.get)
      .mockResolvedValueOnce([...SETTINGS_FIXTURE, initialListRow])
      .mockResolvedValueOnce([
        ...SETTINGS_FIXTURE,
        { ...initialListRow, field_value: ["10.0.0.9", "192.168.1.5"] },
      ]);

    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));

    const listInput = await screen.findByLabelText("allowed_ips");
    expect(listInput).toHaveValue("10.0.0.1, 10.0.0.2");

    await testQueryClient.invalidateQueries();

    await waitFor(() => {
      expect(listInput).toHaveValue("10.0.0.9, 192.168.1.5");
    });
  });
});

describe("GeneralSettings Prompt Caching tab", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    mockGeneralSettingsList([...SETTINGS_FIXTURE.map((s) => ({ ...s }))]);
    vi.mocked(apiClient.post).mockResolvedValue({});
  });

  it("persists openai_system_messages_first when its switch is turned on", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(await screen.findByRole("tab", { name: "Prompt Caching" }));
    const toggle = await screen.findByRole("switch", { name: "System messages first for OpenAI" });
    expect(toggle).not.toBeChecked();

    await user.click(toggle);

    expect(toggle).toBeChecked();
    await waitFor(() => {
      expect(apiClient.post).toHaveBeenCalledWith("/config/field/update", {
        accessToken: "token",
        body: {
          field_name: "openai_system_messages_first",
          field_value: true,
          config_type: "general_settings",
        },
      });
    });
    expect(await screen.findByRole("status")).toHaveTextContent(/saved/i);
  });

  it("keeps the prompt caching rows off the General tab table", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(screen.getByText("General"));
    await settingsRow("max_ui_session_budget");

    expect(screen.queryByText("openai_system_messages_first")).not.toBeInTheDocument();
  });
});

// The five tabs here are proxy-wide settings. Auto-routers moved to Models + Endpoints.
describe("GeneralSettings tabs", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.clearAllMocks();
    mockGeneralSettingsList([]);
  });

  it("renders the proxy-wide tabs and no auto-router tab", async () => {
    renderWithProviders(<GeneralSettings accessToken="token" userRole="proxy_admin" userID="u" />);

    for (const name of ["Loadbalancing", "Routing Groups", "Fallbacks", "Prompt Caching", "General"]) {
      expect(await screen.findByRole("tab", { name })).toBeInTheDocument();
    }
    expect(screen.queryByRole("tab", { name: /auto.?router/i })).not.toBeInTheDocument();
  });
});

it("persists a List setting typed as comma-separated text as a trimmed string array", async () => {
  testQueryClient.clear();
  vi.clearAllMocks();
  mockGeneralSettingsList([
    {
      field_name: "transcribe_media_buckets",
      field_type: "List",
      field_value: ["old-bucket"],
      field_description: "buckets",
      stored_in_db: true,
    },
  ]);
  vi.mocked(apiClient.post).mockResolvedValue({});
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  const input = await screen.findByRole("textbox", { name: "transcribe_media_buckets" });
  expect(input).toHaveValue("old-bucket");
  fireEvent.change(input, { target: { value: " team-audio, shared.audio ,, " } });
  await user.click(
    within(screen.getByRole("row", { name: /transcribe_media_buckets/ })).getByRole("button", { name: "Update" }),
  );
  await waitFor(() => {
    expect(apiClient.post).toHaveBeenCalledWith("/config/field/update", {
      accessToken: "token",
      body: {
        field_name: "transcribe_media_buckets",
        field_value: ["team-audio", "shared.audio"],
        config_type: "general_settings",
      },
    });
  });
});

it("clears a stored List setting when Update is clicked on an emptied input", async () => {
  testQueryClient.clear();
  vi.clearAllMocks();
  mockGeneralSettingsList([
    {
      field_name: "transcribe_media_buckets",
      field_type: "List",
      field_value: ["old-bucket"],
      field_description: "buckets",
      stored_in_db: true,
    },
  ]);
  vi.mocked(apiClient.post).mockResolvedValue({});
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  const input = await screen.findByRole("textbox", { name: "transcribe_media_buckets" });
  fireEvent.change(input, { target: { value: " , " } });
  await user.click(
    within(screen.getByRole("row", { name: /transcribe_media_buckets/ })).getByRole("button", { name: "Update" }),
  );
  await waitFor(() => {
    expect(apiClient.post).toHaveBeenCalledWith("/config/field/delete", {
      accessToken: "token",
      body: {
        field_name: "transcribe_media_buckets",
        config_type: "general_settings",
      },
    });
  });
  expect(apiClient.post).toHaveBeenCalledTimes(1);
  expect(screen.getByRole("textbox", { name: "transcribe_media_buckets" })).toHaveValue("");
});

it("should delete only the Default setting and retain explicit false and zero", async () => {
  testQueryClient.clear();
  vi.clearAllMocks();
  mockGeneralSettingsList([
    {
      field_name: "synthetic_choice",
      field_type: "Select",
      field_value: "enabled",
      field_options: ["enabled"],
      field_description: "choice",
      stored_in_db: true,
    },
    {
      field_name: "synthetic_flag",
      field_type: "Boolean",
      field_value: false,
      field_description: "flag",
      stored_in_db: true,
    },
    {
      field_name: "synthetic_count",
      field_type: "Integer",
      field_value: 0,
      field_description: "count",
      stored_in_db: true,
    },
  ]);
  vi.mocked(apiClient.post).mockResolvedValue({});
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  const row = await screen.findByRole("row", { name: /synthetic_choice/ });
  await user.click(within(row).getByRole("combobox"));
  await user.click(await screen.findByRole("option", { name: "Default" }));
  await user.click(within(row).getByRole("button", { name: "Update" }));
  await user.click(within(screen.getByRole("row", { name: /synthetic_flag/ })).getByRole("button", { name: "Update" }));
  await user.click(
    within(screen.getByRole("row", { name: /synthetic_count/ })).getByRole("button", { name: "Update" }),
  );
  await waitFor(() => {
    expect(apiClient.post).toHaveBeenCalledTimes(3);
  });
  expect(apiClient.post).toHaveBeenNthCalledWith(1, "/config/field/delete", {
    accessToken: "token",
    body: {
      field_name: "synthetic_choice",
      config_type: "general_settings",
    },
  });
  expect(apiClient.post).toHaveBeenNthCalledWith(2, "/config/field/update", {
    accessToken: "token",
    body: {
      field_name: "synthetic_flag",
      field_value: false,
      config_type: "general_settings",
    },
  });
  expect(apiClient.post).toHaveBeenNthCalledWith(3, "/config/field/update", {
    accessToken: "token",
    body: {
      field_name: "synthetic_count",
      field_value: 0,
      config_type: "general_settings",
    },
  });
});

it("keeps a new baggage mapping unsaved until every field the backend requires is filled in", async () => {
  testQueryClient.clear();
  vi.clearAllMocks();
  mockGeneralSettingsList([
    {
      field_name: "request_tag_mappings",
      field_type: "List",
      field_value: [],
      field_description: "baggage mappings",
      stored_in_db: true,
      editable: true,
    },
  ]);
  vi.mocked(apiClient.post).mockResolvedValue({});
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  await user.click(await screen.findByRole("button", { name: "Add mapping" }));
  const update = within(screen.getByRole("row", { name: /request_tag_mappings/ })).getByRole("button", {
    name: "Update",
  });
  expect(update).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Mapping 1 baggage key"), { target: { value: "service" } });
  fireEvent.change(screen.getByLabelText("Mapping 1 match value"), { target: { value: "a" } });
  expect(update).toBeDisabled();
  fireEvent.change(screen.getByLabelText("Mapping 1 tag"), { target: { value: "app:support" } });
  await user.click(update);
  await waitFor(() => {
    expect(apiClient.post).toHaveBeenCalledWith("/config/field/update", {
      accessToken: "token",
      body: {
        field_name: "request_tag_mappings",
        field_value: [{ header: "baggage", key: "service", value: "a", tag: "app:support" }],
        config_type: "general_settings",
      },
    });
  });
});
