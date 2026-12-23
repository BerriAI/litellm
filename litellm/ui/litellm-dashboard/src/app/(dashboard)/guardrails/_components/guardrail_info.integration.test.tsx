import * as networking from "@/components/networking";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import GuardrailInfoView from "./guardrail_info";

vi.mock("@/components/networking", () => ({
  getGuardrailInfo: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  getGuardrailProviderSpecificParams: vi.fn(),
  updateGuardrailCall: vi.fn(),
}));

const stored = (other: string) => ({
  guardrail_id: "123",
  guardrail_name: "Test Guardrail",
  litellm_params: {
    guardrail: "bedrock",
    mode: "pre_call",
    default_on: true,
    severity_threshold: 2,
    optional_params: { severity_threshold: 2, other },
  },
  created_at: "2024-01-01T00:00:00Z",
  updated_at: "2024-01-01T00:00:00Z",
  guardrail_definition_location: "database",
});

it("keeps an optional_params value that was changed elsewhere while the form was open", async () => {
  const fields = { severity_threshold: { description: "Severity threshold", required: false, type: "number" } };
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockResolvedValue({
    bedrock: { optional_params: { description: "Optional parameters", required: false, type: "nested", fields } },
  });
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue({
    supported_entities: [],
    supported_actions: [],
    pii_entity_categories: [],
    supported_modes: ["pre_call"],
    providers_without_directional_logging_only_scope: [],
  });
  vi.mocked(networking.getGuardrailInfo).mockResolvedValueOnce(stored("opened")).mockResolvedValue(stored("newer"));
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));

  fireEvent.change(await screen.findByPlaceholderText("Severity threshold"), { target: { value: "4" } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { severity_threshold: 4, optional_params: { severity_threshold: 4, other: "newer" } },
  });
});
