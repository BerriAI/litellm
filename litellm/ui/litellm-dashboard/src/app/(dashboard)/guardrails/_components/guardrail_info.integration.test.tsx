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
  updateGuardrailCall: vi.fn(),
  modelAvailableCall: vi.fn(),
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

it("loads and saves the existing judge configuration without replacing untouched fields", async () => {
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue({});
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  vi.mocked(networking.modelAvailableCall).mockResolvedValue({ data: [{ id: "judge-new" }] });
  const judge = {
    ...stored({}),
    litellm_params: {
      guardrail: "llm_as_a_judge",
      mode: "post_call",
      default_on: true,
      judge_model: "judge-stored",
      overall_threshold: 67,
      on_failure: "block",
      criteria: [{ name: "Accuracy", weight: 100, description: "Check the facts" }],
    },
  };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue(judge);
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));

  expect(await screen.findByLabelText("Judge Model")).toHaveValue("judge-stored");
  expect(screen.getByLabelText("Minimum Score to Pass")).toHaveValue(67);
  expect(screen.getByPlaceholderText("Criterion name (e.g. Policy accuracy)")).toHaveValue("Accuracy");
  expect(screen.getByPlaceholderText("What should the judge check for this criterion?")).toHaveValue("Check the facts");

  const weight = screen.getByPlaceholderText("e.g. 50");
  await user.clear(weight);
  await user.type(weight, "90");
  expect(weight).toHaveValue(90);
  await user.click(screen.getByText("Save Changes"));
  expect(weight).toHaveValue(90);
  expect(await screen.findByText(/Weights total: 90%/)).toBeVisible();
  expect(networking.updateGuardrailCall).not.toHaveBeenCalled();
  fireEvent.change(weight, { target: { value: "100" } });

  fireEvent.change(screen.getByLabelText("Minimum Score to Pass"), { target: { value: "75" } });
  fireEvent.change(screen.getByPlaceholderText("What should the judge check for this criterion?"), {
    target: { value: "Check every fact" },
  });
  await user.click(screen.getByText("Save Changes"));
  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2].litellm_params).toEqual({
    overall_threshold: 75,
    criteria: [{ name: "Accuracy", weight: 100, description: "Check every fact" }],
  });
});

it.each([
  { threshold: 67.5, nextThreshold: 68.5, weight: 49.9 },
  { threshold: 67, nextThreshold: 68, weight: 50 },
])(
  "saves threshold $nextThreshold without changing criteria that omit descriptions",
  async ({ threshold, nextThreshold, weight }) => {
    vi.mocked(networking.updateGuardrailCall).mockClear();
    vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue({});
    vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
    vi.mocked(networking.modelAvailableCall).mockResolvedValue({ data: [{ id: "judge-stored" }] });
    vi.mocked(networking.getGuardrailInfo).mockResolvedValue({
      ...stored({}),
      litellm_params: {
        guardrail: "llm_as_a_judge",
        mode: "post_call",
        default_on: true,
        judge_model: "judge-stored",
        overall_threshold: threshold,
        on_failure: "block",
        criteria: [
          { name: "Accuracy", weight },
          { name: "Coverage", weight: 50 },
        ],
      },
    });
    const user = userEvent.setup({ delay: null });
    render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
    await user.click(await screen.findByText("Settings"));
    await user.click(await screen.findByText("Edit Settings"));
    const thresholdInput = await screen.findByLabelText("Minimum Score to Pass");
    expect(thresholdInput).toHaveValue(threshold);
    expect(thresholdInput).toBeValid();
    expect(screen.getAllByPlaceholderText("e.g. 50")[0]).toBeValid();
    fireEvent.change(thresholdInput, { target: { value: String(nextThreshold) } });
    await user.click(screen.getByText("Save Changes"));
    await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2].litellm_params).toEqual({
      overall_threshold: nextThreshold,
    });

    await user.click(await screen.findByText("Edit Settings"));
    fireEvent.change(screen.getAllByPlaceholderText("What should the judge check for this criterion?")[0], {
      target: { value: "Check the facts" },
    });
    await user.click(screen.getByText("Save Changes"));
    await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(2));
    expect(vi.mocked(networking.updateGuardrailCall).mock.calls[1][2].litellm_params).toEqual({
      criteria: [
        { name: "Accuracy", weight, description: "Check the facts" },
        { name: "Coverage", weight: 50 },
      ],
    });
  },
);

it.each([
  { threshold: "67.5", criteria: [{ name: "Accuracy", weight: 100, description: "Check the facts" }] },
  { threshold: 67, criteria: [{ name: "Accuracy", weight: "100", description: "Check the facts" }] },
  { threshold: 67, criteria: [{ name: "Accuracy", weight: 100 }, { name: "Unweighted" }] },
  {
    threshold: 101,
    criteria: [
      { name: "Accuracy", weight: 101 },
      { name: "Offset", weight: -1 },
    ],
  },
  { threshold: "67.5", criteria: [{ name: "Accuracy", weight: "100" }, {}] },
])("preserves saved judge values during unrelated edits: $threshold, $criteria", async ({ threshold, criteria }) => {
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue({});
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  vi.mocked(networking.modelAvailableCall).mockResolvedValue({ data: [{ id: "judge-stored" }] });
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue({
    ...stored({}),
    litellm_params: {
      guardrail: "llm_as_a_judge",
      mode: "post_call",
      default_on: true,
      judge_model: "judge-stored",
      overall_threshold: threshold,
      on_failure: "block",
      criteria,
    },
  });
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));
  const thresholdInput = await screen.findByLabelText("Minimum Score to Pass");
  await user.click(thresholdInput);
  for (const weight of screen.getAllByPlaceholderText("e.g. 50")) await user.click(weight);
  await user.click(screen.getByLabelText("Guardrail Name"));
  expect(thresholdInput).toHaveValue(Number(threshold));
  fireEvent.change(screen.getByLabelText("Guardrail Name"), { target: { value: "Renamed Guardrail" } });
  await user.click(screen.getByText("Save Changes"));
  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({ guardrail_name: "Renamed Guardrail" });

  if (criteria.length === 2 && criteria[1].weight === undefined) {
    await user.click(await screen.findByText("Edit Settings"));
    const descriptions = screen.getAllByPlaceholderText("What should the judge check for this criterion?");
    fireEvent.change(descriptions[1], { target: { value: "Optional criterion" } });
    await user.click(screen.getByText("Save Changes"));
    await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(2));
    expect(vi.mocked(networking.updateGuardrailCall).mock.calls[1][2].litellm_params).toEqual({
      criteria: [
        { name: "Accuracy", weight: 100 },
        { ...criteria[1], description: "Optional criterion" },
      ],
    });
  }
});

it("allows an authorized default-on edit on role-filtered judge details without changing hidden settings", async () => {
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.modelAvailableCall).mockReset().mockResolvedValue({ data: [] });
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue({});
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  const roleFilteredJudge = {
    guardrail_id: "123",
    guardrail_name: "Test Guardrail",
    guardrail_info: {},
    litellm_params: { guardrail: "llm_as_a_judge", mode: "post_call", default_on: true },
  };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue(roleFilteredJudge);
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));
  await user.click(await screen.findByLabelText("Default On"));
  await user.click(await screen.findByRole("option", { name: "No" }));
  await user.click(screen.getByText("Save Changes"));
  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({ litellm_params: { default_on: false } });
  expect(networking.modelAvailableCall).not.toHaveBeenCalled();
  expect(screen.queryByLabelText("Judge Model")).not.toBeInTheDocument();
});

it("keeps each saved judge weight valid when an earlier criterion is removed", async () => {
  vi.mocked(networking.updateGuardrailCall).mockClear();
  vi.mocked(networking.getGuardrailProviderSpecificParams).mockReset().mockResolvedValue({});
  vi.mocked(networking.getGuardrailUISettings).mockResolvedValue(UI_SETTINGS);
  vi.mocked(networking.modelAvailableCall).mockResolvedValue({ data: [{ id: "judge-stored" }] });
  const legacyCriteria = [
    { name: "Remove", weight: 0 },
    { name: "Accuracy", weight: 101 },
    { name: "Offset", weight: -1 },
  ];
  const judge = {
    ...stored({}),
    litellm_params: {
      guardrail: "llm_as_a_judge",
      mode: "post_call",
      default_on: true,
      judge_model: "judge-stored",
      overall_threshold: 67,
      on_failure: "block",
      criteria: legacyCriteria,
    },
  };
  vi.mocked(networking.getGuardrailInfo).mockResolvedValue(judge);
  const user = userEvent.setup({ delay: null });
  render(<GuardrailInfoView guardrailId="123" onClose={vi.fn()} onDeleted={vi.fn()} accessToken="123" isAdmin />);
  await user.click(await screen.findByText("Settings"));
  await user.click(await screen.findByText("Edit Settings"));
  await user.click(screen.getAllByRole("button", { name: "Remove criterion" })[0]);
  const weights = screen.getAllByPlaceholderText("e.g. 50");
  expect(weights).toHaveLength(2);
  expect(weights[0]).toHaveValue(101);
  expect(weights[1]).toHaveValue(-1);
  weights.forEach((weight) => expect(weight).toBeValid());
  await user.click(screen.getByRole("button", { name: "Add Criterion" }));
  const newWeight = screen.getAllByPlaceholderText("e.g. 50")[2];
  expect(newWeight).toHaveValue(0);
  fireEvent.change(newWeight, { target: { value: "101" } });
  fireEvent.blur(newWeight);
  expect(newWeight).toHaveValue(100);
  await user.click(screen.getAllByRole("button", { name: "Remove criterion" })[2]);
  screen.getAllByPlaceholderText("e.g. 50").forEach((weight) => expect(weight).toBeValid());
  await user.click(screen.getByText("Save Changes"));
  await waitFor(() => expect(networking.updateGuardrailCall).toHaveBeenCalledTimes(1));
  expect(vi.mocked(networking.updateGuardrailCall).mock.calls[0][2]).toEqual({
    litellm_params: { criteria: legacyCriteria.slice(1) },
  });
});
