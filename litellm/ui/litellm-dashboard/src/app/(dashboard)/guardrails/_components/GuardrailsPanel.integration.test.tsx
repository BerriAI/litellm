import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import GuardrailsPanel from "./GuardrailsPanel";
import {
  applyGuardrail,
  deleteGuardrailCall,
  getGuardrailInfo,
  getGuardrailProviderSpecificParams,
  getGuardrailsList,
  getGuardrailUISettings,
  updateGuardrailCall,
} from "@/components/networking";
import { fireEvent, renderWithProviders, screen, waitFor, within } from "@/../tests/test-utils";

vi.mock("@/components/networking", () => ({
  applyGuardrail: vi.fn(),
  getGuardrailsList: vi.fn(),
  deleteGuardrailCall: vi.fn(),
  getGuardrailInfo: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  getGuardrailProviderSpecificParams: vi.fn(),
  listGuardrailSubmissions: vi.fn().mockResolvedValue({
    submissions: [],
    summary: { total: 0, pending_review: 0, active: 0, rejected: 0 },
  }),
  modelAvailableCall: vi.fn().mockResolvedValue({ data: [] }),
  modelHubCall: vi.fn().mockResolvedValue({ data: [] }),
  updateGuardrailCall: vi.fn(),
}));

const DB_GUARDRAIL = {
  guardrail_id: "db-guardrail-1",
  guardrail_name: "db-word-block",
  litellm_params: { guardrail: "litellm_content_filter", mode: "pre_call", default_on: true },
  guardrail_info: null,
  created_at: "2024-01-01T00:00:00Z",
  updated_at: "2024-01-01T00:00:00Z",
  guardrail_definition_location: "db",
};

const CONFIG_GUARDRAIL = {
  ...DB_GUARDRAIL,
  guardrail_id: "config-guardrail-1",
  guardrail_name: "cfg-word-block",
  guardrail_definition_location: "config",
};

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

const UI_SETTINGS = {
  supported_entities: [],
  supported_actions: [],
  pii_entity_categories: [],
  supported_modes: ["pre_call", "post_call"],
};

describe("GuardrailsPanel guardrail details", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(getGuardrailsList).mockResolvedValue({ guardrails: [DB_GUARDRAIL, CONFIG_GUARDRAIL] });
    vi.mocked(getGuardrailInfo).mockImplementation(async (_token: string, id: string) =>
      id === CONFIG_GUARDRAIL.guardrail_id ? CONFIG_GUARDRAIL : DB_GUARDRAIL,
    );
    vi.mocked(getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
    vi.mocked(getGuardrailProviderSpecificParams).mockResolvedValue({});
  });

  const renderDetail = (guardrailId: string) =>
    renderWithProviders(<GuardrailsPanel accessToken="test-token" userRole="Admin" />, {
      searchParams: `?guardrail=${guardrailId}`,
    });

  it("refreshes the saved mode and keeps the renamed guardrail selected in the playground", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(applyGuardrail).mockResolvedValue({ response_text: "" });
    vi.mocked(updateGuardrailCall).mockImplementationOnce(async (_token, _id, patch) => {
      const saved = {
        ...DB_GUARDRAIL,
        ...patch,
        litellm_params: { ...DB_GUARDRAIL.litellm_params, ...patch.litellm_params },
      };
      vi.mocked(getGuardrailsList).mockResolvedValue({ guardrails: [saved] });
      vi.mocked(getGuardrailInfo).mockResolvedValue(saved);
      return { status: "success" };
    });
    renderDetail(DB_GUARDRAIL.guardrail_id);
    await user.click(await screen.findByRole("tab", { name: "Test Playground" }));
    const playground = within(await screen.findByRole("tabpanel", { name: "Test Playground" }));
    await user.click(await playground.findByText(DB_GUARDRAIL.guardrail_name));
    await user.click(screen.getByRole("tab", { name: "Guardrails" }));
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: "Edit Settings" }));
    fireEvent.change(screen.getByLabelText("Guardrail Name"), { target: { value: "renamed" } });
    await user.click(await screen.findByRole("button", { name: /^Clear all/i }));
    await user.click(screen.getByText("Save Changes"));
    expect(await screen.findByText("Please select a mode")).toBeVisible();
    expect(updateGuardrailCall).not.toHaveBeenCalled();
    await user.click(screen.getByLabelText("Mode"));
    await user.click(await screen.findByRole("option", { name: "post_call" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByText("Save Changes"));
    await user.click(await screen.findByRole("button", { name: "Back to Guardrails" }));
    const row = await screen.findByRole("row", { name: /renamed/ });
    expect(row).toHaveTextContent("post_call");
    await user.click(screen.getByRole("tab", { name: "Test Playground" }));
    fireEvent.change(playground.getByPlaceholderText(/Enter text to test/), { target: { value: "hello" } });
    await user.click(playground.getByRole("button", { name: "Test 1 guardrail" }));
    expect(vi.mocked(applyGuardrail).mock.calls[0][1]).toBe("renamed");
  });

  it("deletes a DB guardrail only after the admin types its name, then returns to the refreshed table", async () => {
    vi.mocked(deleteGuardrailCall).mockResolvedValue({});
    renderDetail(DB_GUARDRAIL.guardrail_id);

    fireEvent.click(await screen.findByRole("tab", { name: "Settings" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));

    const modal = within(await screen.findByRole("dialog"));
    expect(
      modal.getByText(/pipeline steps that use it will block every request with a 400 error/i),
    ).toBeInTheDocument();
    const confirmButton = modal.getByRole("button", { name: "Delete" });
    expect(confirmButton).toBeDisabled();

    const confirmationInput = modal.getByPlaceholderText(DB_GUARDRAIL.guardrail_name);
    fireEvent.change(confirmationInput, { target: { value: "db-word" } });
    expect(confirmButton).toBeDisabled();
    fireEvent.change(confirmationInput, { target: { value: DB_GUARDRAIL.guardrail_name } });
    expect(confirmButton).toBeEnabled();

    fireEvent.click(confirmButton);

    await waitFor(() => expect(deleteGuardrailCall).toHaveBeenCalledWith("test-token", DB_GUARDRAIL.guardrail_id));
    expect(await screen.findByRole("table")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Edit Settings" })).not.toBeInTheDocument();
    expect(getGuardrailsList).toHaveBeenCalledTimes(2);
  });

  it("keeps the admin on the detail page when the delete request fails", async () => {
    vi.mocked(deleteGuardrailCall).mockRejectedValue(new Error("boom"));
    renderDetail(DB_GUARDRAIL.guardrail_id);

    fireEvent.click(await screen.findByRole("tab", { name: "Settings" }));
    fireEvent.click(await screen.findByRole("button", { name: "Delete" }));
    const modal = within(await screen.findByRole("dialog"));
    fireEvent.change(modal.getByPlaceholderText(DB_GUARDRAIL.guardrail_name), {
      target: { value: DB_GUARDRAIL.guardrail_name },
    });
    fireEvent.click(modal.getByRole("button", { name: "Delete" }));

    await waitFor(() => expect(deleteGuardrailCall).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(screen.getByRole("button", { name: "Delete" })).toBeInTheDocument();
    expect(screen.queryByRole("table")).not.toBeInTheDocument();
  });

  it("does not offer Delete on a config guardrail's detail page", async () => {
    renderDetail(CONFIG_GUARDRAIL.guardrail_id);

    fireEvent.click(await screen.findByRole("tab", { name: "Settings" }));
    expect(await screen.findByRole("img", { name: "Config guardrail details" })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Delete" })).not.toBeInTheDocument();
  });
});
