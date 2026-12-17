import { fireEvent, renderWithProviders, screen, within } from "../../../../../tests/test-utils";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GeneralSettings from "./general_settings";
import { deleteConfigFieldSetting, getGeneralSettingsCall, updateConfigFieldSetting } from "@/components/networking";

vi.mock("@/components/networking", () => ({
  getGeneralSettingsCall: vi.fn(),
  updateConfigFieldSetting: vi.fn().mockResolvedValue({}),
  deleteConfigFieldSetting: vi.fn().mockResolvedValue({}),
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

describe("GeneralSettings General tab", () => {
  beforeEach(() => {
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([...SETTINGS_FIXTURE.map((s) => ({ ...s }))]);
    vi.mocked(updateConfigFieldSetting).mockClear();
    vi.mocked(deleteConfigFieldSetting).mockClear();
  });

  const nameSetting = "mcp_unprefixed_single_server_tools";

  async function renderNameSetting(configValue: boolean | null, storedInDb: boolean | null = null) {
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([
      ...SETTINGS_FIXTURE,
      {
        field_name: nameSetting,
        field_type: "Boolean",
        field_description: "Use upstream tool names",
        field_default_value: false,
        field_value: configValue,
        editable: configValue === null,
        stored_in_db: storedInDb,
      },
    ]);
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
    await user.click(screen.getByRole("tab", { name: "General" }));
    const row = within(await settingsRow(nameSetting));
    const toggle = row.getByRole("switch", { name: nameSetting });
    return { user, row, toggle, update: row.getByRole("button", { name: "Update" }) };
  }

  it("saves upstream MCP tool names as a boolean only after Update", async () => {
    const { user, toggle, update } = await renderNameSetting(null);
    expect(toggle).not.toBeChecked();
    await user.click(toggle);
    expect(updateConfigFieldSetting).not.toHaveBeenCalled();
    await user.click(update);
    expect(vi.mocked(updateConfigFieldSetting).mock.calls).toEqual([["token", nameSetting, true]]);
  });

  it.each([false, true])("leaves the MCP naming switch read-only when YAML sets it to %s", async (value) => {
    const { user, row, toggle, update } = await renderNameSetting(value, true);
    expect(row.getByText("In Config")).toBeInTheDocument();
    expect(toggle).toHaveAttribute("aria-checked", String(value));
    expect(update).toBeDisabled();
    await user.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", String(value));
    expect(updateConfigFieldSetting).not.toHaveBeenCalled();
  });

  it.each([
    ["maximum_spend_logs_retention_period", null, "7d"],
    ["maximum_health_check_retention_period", "30d", "14d"],
    ["maximum_daily_tag_spend_retention_period", undefined, "90d"],
    ["maximum_spend_logs_cleanup_run_budget", "5m", "10m"],
    ["maximum_spend_logs_cleanup_batch_timeout", "", "45s"],
    ["mcp_client_id_header", "x-client-id", "X-MCP-Client.ID"],
  ])("displays, updates and resets the String setting %s", async (fieldName, initialValue, updatedValue) => {
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([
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
    expect(vi.mocked(updateConfigFieldSetting).mock.calls).toEqual([["token", fieldName, updatedValue]]);
    expect(within(row).getByText("In DB")).toBeInTheDocument();
    const resetIcon = row.querySelectorAll("td")[3].querySelector("svg");
    expect(resetIcon).not.toBeNull();
    await user.click(resetIcon as unknown as Element);
    expect(vi.mocked(deleteConfigFieldSetting).mock.calls).toEqual([["token", fieldName]]);
    expect(input).toHaveValue("");
  });

  it("updates max_ui_session_budget with its own value, not the value at its filtered index", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(screen.getByText("General"));
    const row = await settingsRow("max_ui_session_budget");

    await user.click(within(row).getByRole("button", { name: /update/i }));

    expect(updateConfigFieldSetting).toHaveBeenCalledWith("token", "max_ui_session_budget", 7.5);
  });

  it("reset shows the field's default value instead of an empty input", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(screen.getByText("General"));
    const row = await settingsRow("max_ui_session_budget");
    expect(numericValueIn(row)).toBe(7.5);

    const actionCell = row.querySelectorAll("td")[3];
    const resetIcon = actionCell.querySelector("svg");
    expect(resetIcon).not.toBeNull();
    await user.click(resetIcon as unknown as Element);

    expect(deleteConfigFieldSetting).toHaveBeenCalledWith("token", "max_ui_session_budget");
    expect(numericValueIn(row)).toBe(1);
  });
});

describe("GeneralSettings Prompt Caching tab", () => {
  beforeEach(() => {
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([...SETTINGS_FIXTURE.map((s) => ({ ...s }))]);
    vi.mocked(updateConfigFieldSetting).mockClear();
    vi.mocked(deleteConfigFieldSetting).mockClear();
  });

  it("persists openai_system_messages_first when its switch is turned on", async () => {
    const user = userEvent.setup();
    renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);

    await user.click(await screen.findByRole("tab", { name: "Prompt Caching" }));
    const toggle = await screen.findByRole("switch", { name: "System messages first for OpenAI" });
    expect(toggle).not.toBeChecked();

    await user.click(toggle);

    expect(toggle).toBeChecked();
    expect(updateConfigFieldSetting).toHaveBeenCalledWith("token", "openai_system_messages_first", true);
    expect(deleteConfigFieldSetting).not.toHaveBeenCalled();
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
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([]);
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
  vi.mocked(getGeneralSettingsCall).mockResolvedValue([
    {
      field_name: "transcribe_media_buckets",
      field_type: "List",
      field_value: ["old-bucket"],
      field_description: "buckets",
      stored_in_db: true,
    },
  ]);
  vi.mocked(updateConfigFieldSetting).mockClear();
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  const input = await screen.findByRole("textbox", { name: "transcribe_media_buckets" });
  expect(input).toHaveValue("old-bucket");
  fireEvent.change(input, { target: { value: " team-audio, shared.audio ,, " } });
  await user.click(
    within(screen.getByRole("row", { name: /transcribe_media_buckets/ })).getByRole("button", { name: "Update" }),
  );
  expect(vi.mocked(updateConfigFieldSetting).mock.calls).toEqual([
    ["token", "transcribe_media_buckets", ["team-audio", "shared.audio"]],
  ]);
});

it("clears a stored List setting when Update is clicked on an emptied input", async () => {
  vi.mocked(getGeneralSettingsCall).mockResolvedValue([
    {
      field_name: "transcribe_media_buckets",
      field_type: "List",
      field_value: ["old-bucket"],
      field_description: "buckets",
      stored_in_db: true,
    },
  ]);
  vi.mocked(updateConfigFieldSetting).mockClear();
  vi.mocked(deleteConfigFieldSetting).mockClear();
  const user = userEvent.setup();
  renderWithProviders(<GeneralSettings accessToken="token" userRole="Admin" userID="user" />);
  await user.click(screen.getByRole("tab", { name: "General" }));
  const input = await screen.findByRole("textbox", { name: "transcribe_media_buckets" });
  fireEvent.change(input, { target: { value: " , " } });
  await user.click(
    within(screen.getByRole("row", { name: /transcribe_media_buckets/ })).getByRole("button", { name: "Update" }),
  );
  expect(vi.mocked(deleteConfigFieldSetting).mock.calls).toEqual([["token", "transcribe_media_buckets"]]);
  expect(updateConfigFieldSetting).not.toHaveBeenCalled();
  expect(screen.getByRole("textbox", { name: "transcribe_media_buckets" })).toHaveValue("");
});

it("should delete only the Default setting and retain explicit false and zero", async () => {
  vi.mocked(getGeneralSettingsCall).mockResolvedValue([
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
  vi.mocked(updateConfigFieldSetting).mockClear();
  vi.mocked(deleteConfigFieldSetting).mockClear();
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
  expect(vi.mocked(deleteConfigFieldSetting).mock.calls).toEqual([["token", "synthetic_choice"]]);
  expect(vi.mocked(updateConfigFieldSetting).mock.calls).toEqual([
    ["token", "synthetic_flag", false],
    ["token", "synthetic_count", 0],
  ]);
});

it("keeps a new baggage mapping unsaved until every field the backend requires is filled in", async () => {
  vi.mocked(getGeneralSettingsCall).mockResolvedValue([
    {
      field_name: "request_tag_mappings",
      field_type: "List",
      field_value: [],
      field_description: "baggage mappings",
      stored_in_db: true,
      editable: true,
    },
  ]);
  vi.mocked(updateConfigFieldSetting).mockClear();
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
  expect(vi.mocked(updateConfigFieldSetting).mock.calls).toEqual([
    ["token", "request_tag_mappings", [{ header: "baggage", key: "service", value: "a", tag: "app:support" }]],
  ]);
});
