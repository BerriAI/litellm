import {
  act,
  chooseSelectOption,
  fireEvent,
  render,
  renderWithProviders,
  screen,
  waitFor,
} from "@/../tests/test-utils";
import * as networking from "@/components/networking";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GuardrailInfoView from "./guardrail_info";
import { populateGuardrailProviderMap } from "./guardrail_info_helpers";

vi.mock("@/components/networking", () => ({
  getGuardrailInfo: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  getGuardrailProviderSpecificParams: vi.fn(),
  updateGuardrailCall: vi.fn(),
}));

const stored = (nested: Record<string, unknown>) => ({
  guardrail_id: "123",
  guardrail_name: "Test Guardrail",
  litellm_params: {
    guardrail: "bedrock",
    mode: "pre_call",
    default_on: true,
    severity_threshold: 2,
    optional_params: { severity_threshold: 2, ...nested },
  },
  created_at: "2024-01-01T00:00:00Z",
  updated_at: "2024-01-01T00:00:00Z",
  guardrail_definition_location: "database",
});

const FIELDS = {
  severity_threshold: { description: "Severity threshold", required: false, type: "number" },
  block_on_detection: { description: "Block", required: false, type: "boolean", default_value: true },
  sampling_rate: { description: "Sampling rate", required: false, type: "number", default_value: 5 },
};

const UI_SETTINGS = {
  supported_entities: [],
  supported_actions: [],
  pii_entity_categories: [],
  supported_modes: ["pre_call"],
  providers_without_directional_logging_only_scope: [],
};

const saveWhileChangedElsewhere = async (
  opened: Record<string, unknown>,
  newer: Record<string, unknown>,
  edits: Record<string, string>,
) => {
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue({
    bedrock: {
      optional_params: { description: "Optional parameters", required: false, type: "nested", fields: FIELDS },
    },
  });
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  vi.mocked(networking.getGuardrailInfo).mockResolvedValueOnce(stored(opened)).mockResolvedValue(stored(newer));
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));

  await screen.findByPlaceholderText("Severity threshold");
  Object.entries(edits).forEach(([placeholder, value]) =>
    fireEvent.change(screen.getByPlaceholderText(placeholder), { target: { value } }),
  );
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  return vi.mocked(networking.updateGuardrailCall).mock.calls[0][2].litellm_params.optional_params;
};

it("keeps an optional_params value that was changed elsewhere while the form was open", async () => {
  const saved = await saveWhileChangedElsewhere({ other: "opened" }, { other: "newer" }, { "Severity threshold": "4" });
  expect(saved).toEqual({ severity_threshold: 4, other: "newer" });
});

it("keeps settings added elsewhere when the form only showed their defaults", async () => {
  const added = { block_on_detection: false, sampling_rate: 9 };
  const saved = await saveWhileChangedElsewhere({}, added, { "Severity threshold": "4" });
  expect(saved).toEqual({ severity_threshold: 4, ...added });
});

it("saves the admin's own edit to a setting that was also added elsewhere", async () => {
  const edits = { "Severity threshold": "4", "Sampling rate": "7" };
  const saved = await saveWhileChangedElsewhere({}, { sampling_rate: 9 }, edits);
  expect(saved).toEqual({ severity_threshold: 4, sampling_rate: 7 });
});

it("keeps a value typed before the page's own field list arrives", async () => {
  const rate = { description: "Sampling rate", required: false, type: "number", default_value: 5 };
  const providerParams = { openai_moderation: { streaming_sampling_rate: rate } };
  populateGuardrailProviderMap({ openai_moderation: { ui_friendly_name: "OpenAI Moderation" } });
  const pageList = Promise.withResolvers<typeof providerParams>();
  vi.mocked(networking.getGuardrailProviderSpecificParams)
    .mockReset()
    .mockReturnValueOnce(pageList.promise)
    .mockResolvedValue(providerParams);
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  const guardrail = stored({});
  const litellmParams = { guardrail: "openai_moderation", optional_params: { streaming_sampling_rate: 7 } };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue({ ...guardrail, litellm_params: litellmParams });
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));

  const input = await screen.findByPlaceholderText("Sampling rate");
  expect(input).toHaveValue(7);
  fireEvent.change(input, { target: { value: "9" } });
  await act(async () => pageList.resolve(providerParams));
  expect(screen.getByPlaceholderText("Sampling rate")).toHaveValue(9);
});

const settings = { supported_modes: ["pre_call", "post_call"] };
const providerFields = {
  bedrock: {
    guardrailIdentifier: { description: "Identifier", required: true },
    optional_params: {
      type: "nested",
      fields: {
        severity_threshold: { type: "number", description: "Severity threshold" },
        timeout: { type: "number", description: "Timeout" },
      },
    },
  },
};

const detail = (params: Record<string, unknown>) => ({
  guardrail_id: "filter",
  guardrail_name: "Filter",
  guardrail_definition_location: "db",
  litellm_params: { guardrail: "bedrock", guardrailIdentifier: "original", mode: "pre_call", ...params },
});

const renderDetail = (params: Record<string, unknown>) => {
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue(detail(params));
  renderWithProviders(
    <GuardrailInfoView guardrailId="filter" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="<API_KEY>" isAdmin />,
  );
};

const openEditor = async (params: Record<string, unknown> = {}) => {
  const user = userEvent.setup({ delay: null });
  renderDetail(params);
  await user.click(await screen.findByRole("tab", { name: "Settings" }));
  await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
  return user;
};

const toggleMode = async (user: ReturnType<typeof userEvent.setup>, mode: string) => {
  await user.click(screen.getByLabelText("Mode"));
  await user.click(await screen.findByRole("option", { name: mode }));
  await user.keyboard("{Escape}");
};

const save = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(screen.getByText("Save Changes"));
  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  return vi.mocked(networking.updateGuardrailCall).mock.calls[0][2];
};

describe("editing guardrail modes", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(settings);
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue({});
    vi.mocked(networking.updateGuardrailCall).mockResolvedValue({ status: "success" });
  });

  it.each([{ mode: [] }, { mode: "" }])(
    "allows renaming without filling in an empty mode ($mode)",
    async ({ mode }) => {
      const user = await openEditor({ mode });
      fireEvent.change(screen.getByLabelText("Guardrail Name"), { target: { value: "Renamed" } });
      expect(await save(user)).toEqual({ guardrail_name: "Renamed" });
    },
  );

  it.each([{ mode: [] }, { mode: "" }])(
    "offers the provider's only mode when the saved mode is $mode",
    async ({ mode }) => {
      vi.mocked(networking.getGuardrailUISettings).mockResolvedValue({
        supported_modes_by_provider: { bedrock: ["pre_call"] },
      });
      const user = await openEditor({ mode });
      await toggleMode(user, "pre_call");
      expect(await save(user)).toEqual({ litellm_params: { mode: "pre_call" } });
    },
  );

  it.each([
    ["streaming", "Streaming only"],
    [{ post_call: "non_streaming" }, "Non-streaming only"],
    [undefined, "Streaming and non-streaming"],
  ] as const)("inherits the saved scope %j when adding a mode", async (stream_scope, label) => {
    const user = await openEditor({ stream_scope });
    await toggleMode(user, "post_call");
    expect(screen.getByLabelText("post_call applies to")).toHaveTextContent(label);
    expect(await save(user)).toEqual({ litellm_params: { mode: ["pre_call", "post_call"] } });
  });

  it("restores the saved modes and request types on cancel", async () => {
    const user = await openEditor({ mode: ["pre_call", "post_call"], stream_scope: { pre_call: "streaming" } });
    await toggleMode(user, "post_call");
    await chooseSelectOption(user, screen.getByLabelText("pre_call applies to"), "Non-streaming only");
    await user.click(screen.getByText("Cancel"));
    await user.click(await screen.findByText("Edit Settings"));
    expect(screen.getByLabelText("pre_call applies to")).toHaveTextContent("Streaming only");
    expect(screen.getByLabelText("post_call applies to")).toHaveTextContent("Streaming and non-streaming");
    expect(networking.updateGuardrailCall).not.toHaveBeenCalled();
  });

  it("discards temporary logging and streaming choices after saving an unchanged selection", async () => {
    const fields = Promise.withResolvers<typeof providerFields>();
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockReturnValue(fields.promise);
    vi.mocked(networking.getGuardrailUISettings).mockResolvedValue({ supported_modes: ["pre_call", "logging_only"] });
    const user = await openEditor();
    await toggleMode(user, "logging_only");
    fields.resolve(providerFields);
    await screen.findByLabelText("guardrailIdentifier");
    await chooseSelectOption(user, screen.getByLabelText("logging_only applies to"), "Streaming only");
    await chooseSelectOption(user, screen.getByLabelText("Logging only scope"), "Output only (response)");
    await toggleMode(user, "logging_only");
    expect(screen.queryByLabelText("Logging only scope")).not.toBeInTheDocument();
    await user.click(screen.getByText("Save Changes"));
    await user.click(await screen.findByText("Edit Settings"));
    expect(networking.updateGuardrailCall).not.toHaveBeenCalled();
    await toggleMode(user, "logging_only");
    expect(await save(user)).toEqual({ litellm_params: { mode: ["pre_call", "logging_only"] } });
  });

  it("shows only the active mode's request scope in the overview", async () => {
    renderDetail({ mode: "post_call", stream_scope: { pre_call: "streaming" } });
    const overview = await screen.findByRole("tabpanel", { name: "Overview" });
    expect(overview).toHaveTextContent("post_call: Streaming and non-streaming");
    expect(overview).not.toHaveTextContent("pre_call:");
  });

  it.each([
    ["tag-based mode", { tags: { internal: "post_call" } }, settings],
    ["unknown mode", "legacy", settings],
    ["fixed mode", "pre_call", { ...settings, supported_modes_by_provider: { bedrock: ["pre_call"] } }],
    ["no supported modes", "pre_call", { ...settings, supported_modes_by_provider: { bedrock: [] } }],
    ["unavailable settings", "pre_call", null],
  ] as const)("preserves the read-only selection for %s", async (_, mode, uiSettings) => {
    if (uiSettings) vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(uiSettings);
    else vi.mocked(networking.getGuardrailUISettings).mockRejectedValue(new Error("Unavailable"));
    const user = await openEditor({ mode });
    expect(screen.queryByRole("combobox", { name: /^Mode\b/ })).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Guardrail Name"), { target: { value: "Renamed" } });
    expect(await save(user)).toEqual({ guardrail_name: "Renamed" });
  });

  it("saves only the edited and cleared provider fields alongside the new mode", async () => {
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue(providerFields);
    const user = await openEditor({ severity_threshold: 4, timeout: 5, optional_params: { timeout: 2 } });
    fireEvent.change(screen.getByLabelText("guardrailIdentifier"), { target: { value: "changed" } });
    await user.clear(screen.getByPlaceholderText("Severity threshold"));
    await toggleMode(user, "post_call");
    expect(await save(user)).toEqual({
      litellm_params: { mode: ["pre_call", "post_call"], guardrailIdentifier: "changed", severity_threshold: null },
    });
  });

  it("saves an edit inside a dictionary setting alongside the new mode", async () => {
    const limits = { type: "dict", description: "Limits", dict_key_options: ["email"], dict_value_type: "number" };
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue({
      bedrock: { optional_params: { type: "nested", fields: { limits } } },
    });
    const stored = { limits: { email: 2 } };
    const user = await openEditor({ ...stored, optional_params: stored });
    fireEvent.change(await screen.findByPlaceholderText("Enter email value"), { target: { value: "5" } });
    await toggleMode(user, "post_call");
    const edited = { limits: { email: 5 } };
    expect(await save(user)).toEqual({
      litellm_params: { mode: ["pre_call", "post_call"], ...edited, optional_params: edited },
    });
  });

  it("saves an edited setting to both stored copies alongside the new mode and leaves the others alone", async () => {
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue(providerFields);
    const topLevel = { severity_threshold: 4, timeout: 5 };
    const user = await openEditor({ ...topLevel, optional_params: { severity_threshold: 2, timeout: 2 } });
    const newer = detail({ ...topLevel, optional_params: { severity_threshold: 2, timeout: 9 } });
    vi.mocked(networking.getGuardrailInfo).mockResolvedValue(newer);
    fireEvent.change(screen.getByPlaceholderText("Severity threshold"), { target: { value: "3" } });
    await toggleMode(user, "post_call");
    expect(await save(user)).toEqual({
      litellm_params: {
        mode: ["pre_call", "post_call"],
        severity_threshold: 3,
        optional_params: { severity_threshold: 3, timeout: 9 },
      },
    });
  });
});
