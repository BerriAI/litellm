import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as networking from "@/components/networking";
import GuardrailGarden from "./guardrail_garden";

vi.mock("@/components/networking", () => ({
  createGuardrailCall: vi.fn().mockResolvedValue({ guardrail_id: "g-1" }),
  getGuardrailProviderSpecificParams: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  modelAvailableCall: vi.fn().mockResolvedValue({ data: [] }),
  modelHubCall: vi.fn().mockResolvedValue({ data: [] }),
}));

vi.mock("@/app/(dashboard)/hooks/uiConfig/useUIConfig", () => ({
  useUIConfig: () => ({ data: undefined }),
}));

vi.mock("@/components/molecules/notifications_manager", () => ({
  default: {
    success: vi.fn(),
    fromBackend: vi.fn(),
    error: vi.fn(),
  },
}));

describe("GuardrailGarden generated card flow", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    const uiSettings = {
      supported_entities: [],
      supported_actions: [],
      supported_modes: ["pre_call", "post_call"],
      supported_modes_by_provider: {
        crowdstrike_aidr: ["pre_call", "post_call"],
        acme_future_guard: ["pre_call", "post_call"],
      },
      providers_without_directional_logging_only_scope: [],
      pii_entity_categories: [],
      decision_model_providers: [],
      ui_catalog: [
        {
          provider_id: "crowdstrike_aidr",
          display_name: "CrowdStrike AIDR Guardrail",
          description: "AI detection and response for prompt injection and sensitive data.",
          category: "partner",
          show_in_garden: true,
          show_in_dropdown: true,
          default_mode: "pre_call",
          default_on: false,
          supported_modes: ["pre_call", "post_call"],
          logo_key: "CrowdStrike AIDR Guardrail",
          tags: ["AI Security"],
        },
        {
          provider_id: "acme_future_guard",
          display_name: "Acme Future Guard",
          description: "Dynamically discovered backend guardrail with no frontend override.",
          category: "partner",
          show_in_garden: true,
          show_in_dropdown: true,
          default_mode: "post_call",
          default_on: false,
          supported_modes: ["pre_call", "post_call"],
          logo_key: "Acme Future Guard",
          tags: ["Guardrail"],
        },
      ],
    };
    vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(uiSettings);
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue({
      crowdstrike_aidr: {
        ui_friendly_name: "CrowdStrike AIDR Guardrail",
        api_key: {
          description: "CrowdStrike AIDR API token",
          required: false,
          type: null,
        },
        api_base: {
          description: "CrowdStrike AIDR base URL",
          required: false,
          type: null,
        },
      },
      acme_future_guard: {
        ui_friendly_name: "Acme Future Guard",
        api_key: {
          description: "Acme API key",
          required: false,
          type: null,
        },
      },
    });
  });

  it("opens the CrowdStrike AIDR override card and submits crowdstrike_aidr", async () => {
    const user = userEvent.setup();
    const onGuardrailCreated = vi.fn();

    render(<GuardrailGarden accessToken="test-token" onGuardrailCreated={onGuardrailCreated} />);

    const crowdstrikeCard = await screen.findByText("CrowdStrike AIDR");
    await user.click(crowdstrikeCard);

    await user.click(await screen.findByRole("button", { name: "Create Guardrail" }));

    const dialog = await screen.findByRole("dialog");
    const nameInput = await within(dialog).findByLabelText(/Guardrail Name/i);
    fireEvent.change(nameInput, { target: { value: "my-crowdstrike-guardrail" } });

    const nextButton = within(dialog).queryByRole("button", { name: /Next/i });
    if (nextButton) {
      await user.click(nextButton);
    }

    await user.click(await within(dialog).findByRole("button", { name: /Create Guardrail/i }));

    await waitFor(() => {
      expect(networking.createGuardrailCall).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.createGuardrailCall).mock.calls[0];
    expect(payload.guardrail_name).toBe("my-crowdstrike-guardrail");
    expect(payload.litellm_params.guardrail).toBe("crowdstrike_aidr");
    expect(payload.litellm_params.mode).toEqual(["pre_call", "post_call"]);
  });

  it("opens a dynamically generated backend card with no frontend override and submits its provider ID", async () => {
    const user = userEvent.setup();
    const onGuardrailCreated = vi.fn();

    render(<GuardrailGarden accessToken="test-token" onGuardrailCreated={onGuardrailCreated} />);

    const generatedCard = await screen.findByText("Acme Future Guard");
    await user.click(generatedCard);

    await user.click(await screen.findByRole("button", { name: "Create Guardrail" }));

    const dialog = await screen.findByRole("dialog");
    const nameInput = await within(dialog).findByLabelText(/Guardrail Name/i);
    fireEvent.change(nameInput, { target: { value: "my-acme-guard" } });

    const nextButton = within(dialog).queryByRole("button", { name: /Next/i });
    if (nextButton) {
      await user.click(nextButton);
    }

    await user.click(await within(dialog).findByRole("button", { name: /Create Guardrail/i }));

    await waitFor(() => {
      expect(networking.createGuardrailCall).toHaveBeenCalledTimes(1);
    });

    const [, payload] = vi.mocked(networking.createGuardrailCall).mock.calls[0];
    expect(payload.guardrail_name).toBe("my-acme-guard");
    expect(payload.litellm_params.guardrail).toBe("acme_future_guard");
    expect(payload.litellm_params.mode).toBe("post_call");
  });
});
