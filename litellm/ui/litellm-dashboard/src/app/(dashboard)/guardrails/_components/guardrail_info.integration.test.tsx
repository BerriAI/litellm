import { chooseSelectOption, fireEvent, renderWithProviders, screen, waitFor } from "@/../tests/test-utils";
import * as networking from "@/components/networking";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import GuardrailInfoView from "./guardrail_info";

vi.mock("@/components/networking", () => ({
  getGuardrailInfo: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  getGuardrailProviderSpecificParams: vi.fn(),
  updateGuardrailCall: vi.fn(),
}));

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

const renderDetail = (params: Record<string, unknown>) => {
  const guardrail = {
    guardrail_id: "filter",
    guardrail_name: "Filter",
    guardrail_definition_location: "db",
    litellm_params: { guardrail: "bedrock", guardrailIdentifier: "original", mode: "pre_call", ...params },
  };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue(guardrail);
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
});
