import { Toaster } from "@/components/ui/sonner";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import GuardrailInfoView from "./guardrail_info";

vi.unmock("@/lib/toast");

const settings = {
  supported_entities: [],
  supported_actions: [],
  pii_entity_categories: [],
  supported_modes: ["pre_call", "post_call", "logging_only", "pre_mcp_call"],
  supported_modes_by_provider: {
    tool_permission: ["pre_call", "post_call"],
    bedrock: ["pre_call", "post_call", "logging_only"],
    mcp_jwt_signer: ["pre_mcp_call"],
    disabled: [],
  },
  providers_without_directional_logging_only_scope: [],
};

async function openEditor(
  params: Record<string, unknown>,
  { providerFields = Promise.resolve({}), canEditMode = true, settingsStatus = 200 } = {},
) {
  const patch = vi.fn<(body: unknown) => Response>(() => Response.json({}));
  const guardrail = {
    guardrail_id: "guard-1",
    guardrail_name: "Text check",
    guardrail_definition_location: "db",
    litellm_params: { default_on: false, ...params },
  };
  vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(String(input), "http://proxy.test").pathname;
    switch (path) {
      case "/guardrails/guard-1/info":
        return Response.json(guardrail);
      case "/guardrails/ui/provider_specific_params":
        return Response.json(await providerFields);
      case "/guardrails/ui/add_guardrail_settings":
        return Response.json(settings, { status: settingsStatus });
      case "/guardrails/guard-1":
        if (init?.method === "PATCH") return patch(JSON.parse(String(init.body)));
    }
    throw new Error(`Unexpected request to ${path}`);
  });

  const user = userEvent.setup({ delay: null });
  render(
    <>
      <GuardrailInfoView
        guardrailId="guard-1"
        onClose={vi.fn()}
        onDeleted={vi.fn()}
        accessToken="test"
        isAdmin
        canEditMode={canEditMode}
      />
      <Toaster />
    </>,
  );
  await user.click(await screen.findByRole("tab", { name: "Settings" }));
  await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
  return { patch, user };
}

const modeInput = () => screen.getByRole("combobox", { name: /^Mode\b/i });
const save = () => screen.getByRole("button", { name: "Save Changes" });

async function selectMode(user: ReturnType<typeof userEvent.setup>, label: string) {
  await user.click(modeInput());
  await user.click(await screen.findByRole("option", { name: new RegExp(`^${label}`) }));
  await user.keyboard("{Escape}");
}

describe("editing guardrail modes", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("offers only the provider's modes and inherits the saved stream scope for a newly selected mode", async () => {
    const { patch, user } = await openEditor({
      guardrail: "tool_permission",
      mode: "pre_call",
      stream_scope: "streaming",
    });
    await user.click(screen.getByRole("button", { name: /^Clear all/i }));
    await user.click(modeInput());
    expect(await screen.findByRole("option", { name: /^pre_call/ })).toBeVisible();
    expect(screen.queryByRole("option", { name: /^logging_only/ })).not.toBeInTheDocument();
    await user.click(screen.getByRole("option", { name: /^post_call/ }));
    await user.keyboard("{Escape}");

    expect(screen.getByRole("combobox", { name: "post_call applies to" })).toHaveTextContent("Streaming only");
    await user.click(save());
    await waitFor(() => expect(patch.mock.calls).toEqual([[{ litellm_params: { mode: "post_call" } }]]));
  });

  it("keeps the draft when provider fields arrive and discards its mode and logging scope on Cancel", async () => {
    const fields = Promise.withResolvers<Record<string, unknown>>();
    const { patch, user } = await openEditor(
      { guardrail: "bedrock", mode: "pre_call", guardrailIdentifier: "rule" },
      { providerFields: fields.promise },
    );
    await selectMode(user, "logging_only");
    await user.click(screen.getByRole("combobox", { name: /^Logging only scope/i }));
    await user.click(await screen.findByRole("option", { name: "Input only (request)" }));

    fields.resolve({ bedrock: { guardrailIdentifier: { description: "Identifier", required: true, type: null } } });
    expect(await screen.findByLabelText("guardrailIdentifier")).toHaveValue("rule");
    expect(screen.getByRole("combobox", { name: /^Logging only scope/i })).toHaveTextContent("Input only");

    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
    expect(screen.queryByRole("combobox", { name: /^Logging only scope/i })).not.toBeInTheDocument();
    await user.click(save());
    expect(await screen.findByRole("button", { name: "Edit Settings" })).toBeVisible();
    expect(patch).not.toHaveBeenCalled();
  });

  it("validates an empty selection and lets the admin correct a server rejection without reopening", async () => {
    const { patch, user } = await openEditor({ guardrail: "tool_permission", mode: "pre_call" });
    const reason = "The configured tool description scan requires an input mode.";
    patch.mockReturnValueOnce(Response.json({ detail: reason }, { status: 422 }));
    await user.click(screen.getByRole("button", { name: /^Clear all/i }));
    await user.click(save());
    expect(await screen.findByText("Please select a mode")).toBeVisible();
    expect(patch).not.toHaveBeenCalled();

    await selectMode(user, "post_call");
    await user.click(save());
    expect(await screen.findByText(reason)).toBeVisible();
    expect(screen.getByLabelText("post_call")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /^Clear all/i }));
    await selectMode(user, "pre_call");
    await selectMode(user, "post_call");
    await user.click(save());
    await waitFor(() =>
      expect(patch.mock.calls).toEqual([
        [{ litellm_params: { mode: "post_call" } }],
        [{ litellm_params: { mode: ["pre_call", "post_call"] } }],
      ]),
    );
  });

  it.each([
    { state: "a tagged mode", guardrail: "bedrock", mode: { tags: { support: "post_call" }, default: "pre_call" } },
    { state: "a fixed mode", guardrail: "mcp_jwt_signer", mode: "pre_mcp_call" },
    { state: "unavailable mode settings", guardrail: "tool_permission", mode: "pre_call", settingsStatus: 503 },
    { state: "an explicitly empty list of modes", guardrail: "disabled", mode: "pre_call" },
  ])("preserves $state when another setting is saved", async ({ guardrail, mode, settingsStatus }) => {
    const { patch, user } = await openEditor({ guardrail, mode }, { settingsStatus });
    const editable = screen
      .queryAllByRole("combobox", { name: /^Mode\b/i })
      .filter((input) => !input.matches(":disabled, [aria-disabled=true]"));
    expect(editable).toHaveLength(0);
    fireEvent.change(screen.getByRole("textbox", { name: "Guardrail Name" }), { target: { value: "Updated check" } });
    await user.click(save());
    await waitFor(() => expect(patch.mock.calls).toEqual([[{ guardrail_name: "Updated check" }]]));
  });

  it("shows the saved mode to a viewer without offering a mode selector", async () => {
    await openEditor({ guardrail: "bedrock", mode: "post_call" }, { canEditMode: false });
    expect(within(screen.getByRole("tabpanel", { name: "Settings" })).getByText("post_call")).toBeVisible();
    expect(screen.queryByRole("combobox", { name: /^Mode\b/i })).not.toBeInTheDocument();
  });

  it("preserves stored nested settings and unedited provider defaults in a mode-only update", async () => {
    const providerFields = Promise.resolve({
      bedrock: {
        retries: { description: "Retries", required: false, type: "number", default_value: 3 },
        tuning: {
          description: "Tuning",
          type: "nested",
          fields: { threshold: { description: "Threshold", type: "number" } },
        },
      },
    });
    const { patch, user } = await openEditor(
      { guardrail: "bedrock", mode: "pre_call", tuning: { threshold: 2 } },
      { providerFields },
    );
    await screen.findByLabelText("retries");
    await selectMode(user, "post_call");
    await user.click(save());
    await waitFor(() => expect(patch.mock.calls).toEqual([[{ litellm_params: { mode: ["pre_call", "post_call"] } }]]));
  });

  it("preserves a legacy mode until the admin replaces it with a supported choice", async () => {
    const { patch, user } = await openEditor({ guardrail: "bedrock", mode: "legacy_mode" });
    await selectMode(user, "post_call");
    await user.click(save());
    expect(await screen.findByText("Remove the unsupported selection (legacy_mode).")).toBeVisible();
    expect(patch).not.toHaveBeenCalled();
    await user.click(screen.getByRole("button", { name: /^Clear all/i }));
    await selectMode(user, "post_call");
    await user.click(save());
    await waitFor(() => expect(patch.mock.calls).toEqual([[{ litellm_params: { mode: "post_call" } }]]));
  });
});
