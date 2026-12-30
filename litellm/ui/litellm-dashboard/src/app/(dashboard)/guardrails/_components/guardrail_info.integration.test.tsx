import * as networking from "@/components/networking";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import GuardrailInfoView from "./guardrail_info";
import { populateGuardrailProviderMap } from "./guardrail_info_helpers";

vi.mock("@/components/networking", () => ({
  getGuardrailInfo: vi.fn(),
  getGuardrailUISettings: vi.fn(),
  getGuardrailProviderSpecificParams: vi.fn(),
  modelAvailableCall: vi.fn(),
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

const openSavedJudgeGuardrail = async (
  criterion: { name: string; weight: number | string; description: string } | object[],
  overallThreshold: number | string = 80,
) => {
  const providerParams = { llm_as_a_judge: { ui_friendly_name: "LiteLLM LLM as a Judge" } };
  populateGuardrailProviderMap(providerParams);
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue(providerParams);
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  vi.mocked(networking.modelAvailableCall).mockResolvedValue({ data: [{ id: "judge-new" }] });
  const judgeParams = {
    guardrail: "llm_as_a_judge",
    mode: "post_call",
    judge_model: "judge-stored",
    overall_threshold: overallThreshold,
    on_failure: "block",
    criteria: Array.isArray(criterion) ? criterion : [criterion],
  };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue({ ...stored({}), litellm_params: judgeParams });
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));
  expect(await screen.findByLabelText(/Judge Model/)).toHaveValue("judge-stored");
  return user;
};

it("opens a saved LLM-as-a-Judge guardrail with its settings and saves only what the admin changed", async () => {
  const criterion = { name: "Politeness", weight: 100, description: "The response is polite." };
  const user = await openSavedJudgeGuardrail(criterion);

  expect(screen.getByDisplayValue("Politeness")).toBeInTheDocument();
  expect(screen.getByDisplayValue("The response is polite.")).toBeInTheDocument();
  fireEvent.change(screen.getByLabelText(/Minimum Score/), { target: { value: "70" } });
  fireEvent.change(screen.getByDisplayValue("The response is polite."), { target: { value: "No insults." } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { overall_threshold: 70, criteria: [{ ...criterion, description: "No insults." }] },
  });
});

it("saves another judge model when a saved criterion has no description and the minimum score is cleared", async () => {
  const user = await openSavedJudgeGuardrail({ description: "", weight: "100", name: "Politeness" });

  fireEvent.change(screen.getByLabelText(/Minimum Score/), { target: { value: "" } });
  await user.click(screen.getByLabelText(/Judge Model/));
  await user.click(await screen.findByRole("option", { name: "judge-new" }));
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { judge_model: "judge-new" },
  });
});

it("keeps a minimum score saved as text and recounts the weight total as the admin types", async () => {
  const user = await openSavedJudgeGuardrail({ name: "Politeness", weight: 100, description: "Polite." }, "70");

  const minimumScore = screen.getByLabelText(/Minimum Score/);
  expect(minimumScore).toHaveValue(70);
  fireEvent.blur(minimumScore);
  fireEvent.change(screen.getByDisplayValue("100"), { target: { value: "60" } });
  expect(await screen.findByText(/60%/)).toBeInTheDocument();
  fireEvent.change(screen.getByDisplayValue("60"), { target: { value: "100" } });
  fireEvent.change(screen.getByDisplayValue("Polite."), { target: { value: "Kind." } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { criteria: [{ name: "Politeness", weight: 100, description: "Kind." }] },
  });
});

it("renames a judge guardrail whose saved criterion has no name", async () => {
  const user = await openSavedJudgeGuardrail({ name: "", weight: 100, description: "Polite." });

  fireEvent.change(screen.getByDisplayValue("Test Guardrail"), { target: { value: "renamed-guardrail" } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({ guardrail_name: "renamed-guardrail" });
});

it("saves a criterion edit, keeping extra saved keys, when the saved weights total 99.99", async () => {
  const thirds = ["Tone", "Accuracy", "Clarity"].map((name) => ({
    name,
    weight: 33.33,
    description: `${name} check`,
    examples: [name],
  }));
  const user = await openSavedJudgeGuardrail(thirds);

  fireEvent.change(screen.getByDisplayValue("Tone check"), { target: { value: "Kind." } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { criteria: [{ ...thirds[0], description: "Kind." }, thirds[1], thirds[2]] },
  });
});

it("renames a judge guardrail whose saved score is above 100 and whose saved weights are text", async () => {
  const halves = ["Tone", "Accuracy"].map((name) => ({ name, weight: "50", description: `${name} check` }));
  const user = await openSavedJudgeGuardrail(halves, 101);

  const minimumScore = screen.getByLabelText(/Minimum Score/);
  await user.click(minimumScore);
  await user.click(screen.getAllByDisplayValue("50")[0]);
  await user.tab();
  expect(minimumScore).toHaveValue(101);
  expect(screen.getAllByDisplayValue("50")).toHaveLength(2);
  fireEvent.change(screen.getByDisplayValue("Test Guardrail"), { target: { value: "renamed-guardrail" } });
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({ guardrail_name: "renamed-guardrail" });
});

it("drops a cancelled minimum score and refuses a newly typed weight total of 99.6", async () => {
  const user = await openSavedJudgeGuardrail({ name: "Politeness", weight: 100, description: "Polite." });

  fireEvent.change(screen.getByLabelText(/Minimum Score/), { target: { value: "5" } });
  await user.click(screen.getByText("Cancel"));
  await user.click(await screen.findByText("Edit Settings"));
  expect(await screen.findByLabelText(/Minimum Score/)).toHaveValue(80);

  fireEvent.change(screen.getByDisplayValue("100"), { target: { value: "99.6" } });
  await user.click(screen.getByText("Save Changes"));
  expect(await screen.findByText(/99.6%/)).toBeInTheDocument();
  expect(networking.updateGuardrailCall).not.toHaveBeenCalled();
});

it("leaves an untouched out-of-range weight alone after an edited criterion above it is removed", async () => {
  const saved = [
    { name: "Tone", weight: 0, description: "Tone check" },
    { name: "Accuracy", weight: 120, description: "Accuracy check" },
    { name: "Clarity", weight: -20, description: "Clarity check" },
  ];
  const user = await openSavedJudgeGuardrail(saved);

  fireEvent.change(screen.getByDisplayValue("0"), { target: { value: "0.1" } });
  fireEvent.change(screen.getByDisplayValue("0.1"), { target: { value: "0" } });
  await user.click(screen.getAllByRole("button", { name: /remove/i })[0]);
  await user.click(screen.getByDisplayValue("120"));
  await user.tab();
  expect(screen.getByDisplayValue("120")).toBeInTheDocument();
  await user.click(screen.getByText("Save Changes"));

  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { criteria: [saved[1], saved[2]] },
  });
});
