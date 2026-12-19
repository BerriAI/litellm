vi.mock("@/app/(dashboard)/hooks/models/useModelCostMap", () => ({
  useModelCostMap: () => ({ data: { "typesafe/jev-latest": { litellm_provider: "typesafe", mode: "decisions" } } }),
}));

import {
  openAutoRouterAdvanced,
  selectAutoRouterOption,
  withSettledRouterAvailability,
} from "../../../tests/autoRouterSetup";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import {
  act,
  chooseSelectOption,
  fireEvent,
  renderWithProviders,
  screen,
  waitFor,
  within,
  testQueryClient,
} from "@/../tests/test-utils";
import { EMISSARY_ROUTER_MODELS_RESPONSE } from "@/../tests/mocks/emissaryRouterModels";

import { toast } from "@/lib/toast";
import EditAutoRouterModal from "./edit_auto_router_modal";
import { apiClient } from "../networking";
import { fetchAutoRouterModels, fetchAvailableModels } from "@/components/llm_calls/fetch_models";
vi.mock(
  "@/app/(dashboard)/hooks/autoRouter/useComplexityScorerDefaults",
  async () => await import("../../../tests/mocks/complexityScorerDefaults"),
);

const {
  modelPatchUpdateCall,
  modelAvailableCall,
  emissaryRouterModelsCall,
  getAutoRouterClassifierDefaultPromptCall,
  getAutoRouterAssembledPromptCall,
  validateAutoRouterConfig,
} = vi.hoisted(() => ({
  validateAutoRouterConfig: vi.fn().mockResolvedValue({ valid: true }),
  modelPatchUpdateCall: vi.fn().mockResolvedValue({}),
  modelAvailableCall: vi.fn().mockResolvedValue({ data: [] }),
  emissaryRouterModelsCall: vi.fn(),
  getAutoRouterClassifierDefaultPromptCall: vi.fn().mockResolvedValue("Classify the request into exactly one tier."),
  getAutoRouterAssembledPromptCall: vi.fn().mockResolvedValue("Classify the request into exactly one tier."),
}));

vi.mock("../networking", () => ({
  apiClient: { post: vi.fn().mockResolvedValue({ allowances: [], error: null }) },
  modelPatchUpdateCall,
  modelAvailableCall,
  emissaryRouterModelsCall,
  modelInfoCall: vi.fn().mockResolvedValue({
    data: [
      { model_name: "decision-one", litellm_params: { model: "typesafe/jev-latest" } },
      { model_name: "decision-two", litellm_params: { model: "typesafe/jev-latest" } },
    ],
  }),
  getAutoRouterClassifierDefaultPromptCall,
  getAutoRouterAssembledPromptCall,
  validateAutoRouterConfig,
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({ default: () => ({ accessToken: "sk-test" }) }));

vi.mock("@/components/llm_calls/fetch_models", () => ({
  fetchAvailableModels: vi.fn().mockResolvedValue([{ model_group: "gpt-4o-mini" }]),
  fetchAutoRouterModels: vi.fn().mockResolvedValue([{ model_group: "gpt-4o-mini" }]),
}));

const STORED_CONFIG = {
  tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o-mini"], COMPLEX: ["gpt-4o-mini"], REASONING: ["gpt-4o-mini"] },
  classifier_type: "heuristic",
  keyword_tier_rules: [{ keywords: ["invoice", "refund"], tier: "MEDIUM" }],
  escalation_keywords: ["urgent", "outage"],
  semantic_keyword_matching: true,
  embedding_model: "voyage-4-large",
  match_threshold: 0.72,
};

const MODEL_DATA = {
  model_name: "tri-tier-router",
  litellm_params: {
    model: "auto_router/complexity_router",
    complexity_router_config: STORED_CONFIG,
  },
  model_info: { id: "auto-1", access_groups: [] },
};

const renderModal = (props: Partial<React.ComponentProps<typeof EditAutoRouterModal>> = {}) =>
  renderWithProviders(
    <EditAutoRouterModal
      isVisible
      onCancel={vi.fn()}
      onSuccess={vi.fn()}
      modelData={MODEL_DATA}
      accessToken="token"
      userRole="Admin"
      {...props}
    />,
  );

const savedConfig = () => {
  const [, payload] = modelPatchUpdateCall.mock.calls.at(-1) ?? [];
  return payload?.litellm_params?.complexity_router_config;
};

describe("EditAutoRouterModal keyword matching", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  it("reopens saved cache settings and persists an explicit opt-out and cleared estimates", async () => {
    const user = userEvent.setup();
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: {
            ...STORED_CONFIG,
            cache_aware_routing: true,
            cache_aware_routing_output_tokens: 512,
            cache_aware_routing_timeout_ms: 750,
          },
        },
      },
    });
    await screen.findByRole("textbox", { name: "Auto Router Name" });
    openAutoRouterAdvanced("Cache-aware routing");
    const toggle = screen.getByRole("switch", { name: "Cache-aware routing" });
    expect(toggle).toBeChecked();
    expect(screen.getByLabelText("Expected output tokens")).toHaveValue(512);
    expect(screen.getByLabelText("Prediction timeout (ms)")).toHaveValue(750);
    fireEvent.change(screen.getByLabelText("Expected output tokens"), { target: { value: "" } });
    fireEvent.change(screen.getByLabelText("Prediction timeout (ms)"), { target: { value: "" } });
    await user.click(toggle);
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(savedConfig().cache_aware_routing).toBe(false);
    expect(savedConfig()).not.toHaveProperty("cache_aware_routing_output_tokens");
    expect(savedConfig()).not.toHaveProperty("cache_aware_routing_timeout_ms");
  });

  it("saves a member's changed routing config without resending administrator settings", async () => {
    const user = userEvent.setup();
    renderModal({
      userRole: "Internal User",
      isMemberManaged: true,
      modelData: {
        ...MODEL_DATA,
        model_info: {
          ...MODEL_DATA.model_info,
          team_id: "team-1",
          access_groups: ["restricted"],
        },
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          auto_router_routing_compression: "admin-compression",
          complexity_router_config: { ...STORED_CONFIG, deployment_affinity: true },
        },
      },
    });

    expect(await screen.findByRole("textbox", { name: "Auto Router Name" })).toHaveAttribute("readonly");
    expect(screen.queryByText("Compression")).not.toBeInTheDocument();
    expect(screen.queryByText("Model Access Groups")).not.toBeInTheDocument();
    openAutoRouterAdvanced("Affinity");
    await user.click(await screen.findByRole("switch", { name: "Pin one model deployment per tier" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(modelPatchUpdateCall).toHaveBeenLastCalledWith(
      "token",
      {
        litellm_params: {
          complexity_router_config: expect.objectContaining({ deployment_affinity: false, tiers: STORED_CONFIG.tiers }),
          complexity_router_default_model: "gpt-4o-mini",
        },
      },
      "auto-1",
    );
    expect(validateAutoRouterConfig).toHaveBeenLastCalledWith(
      "token",
      expect.objectContaining({ deployment_affinity: false }),
      "team-1",
    );
  });

  it("renders the advanced sections the create form offers", async () => {
    renderModal();

    await screen.findByRole("combobox", { name: "How often to classify" });
    openAutoRouterAdvanced("Escalation Keywords");
    expect(screen.getAllByText(/Escalation Keywords/i)).not.toHaveLength(0);
    expect(await screen.findByText(/Keyword\/Semantic Matching/i)).toBeInTheDocument();
  });

  it.each(["0", ""])("hydrates the saved threshold and saves an edit to '%s'", async (raw) => {
    const user = userEvent.setup();
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: {
            ...STORED_CONFIG,
            classifier_type: "heuristic_v2",
            heuristic_v2_success_threshold: 0.91,
          },
        },
      },
    });
    openAutoRouterAdvanced("Classification Method");
    const threshold = screen.getByRole("textbox", { name: "Success threshold" });
    expect(threshold).toHaveValue("0.91");
    fireEvent.change(threshold, { target: { value: raw } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled(), {
      timeout: 5000,
    });
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    if (raw === "") expect(savedConfig()).not.toHaveProperty("heuristic_v2_success_threshold");
    else expect(savedConfig().heuristic_v2_success_threshold).toBe(0);
  });

  it("saves custom tiers after an invalid conversation limit becomes hidden", async () => {
    testQueryClient.clear();
    vi.mocked(apiClient.post).mockResolvedValue({ allowances: [], error: null });
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: {
            ...STORED_CONFIG,
            classifier_type: "heuristic_first",
            heuristic_first_max_tier: "SIMPLE",
            classifier_llm_config: { model: "gpt-4o-mini" },
            heuristic_first_max_context_tokens: 8000,
          },
        },
      },
    });
    openAutoRouterAdvanced("Classification Method");
    fireEvent.change(screen.getByRole("textbox", { name: "Max conversation tokens before judge" }), {
      target: { value: "invalid" },
    });
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Edit tiers" }));
    await withSettledRouterAvailability(() => {
      fireEvent.change(screen.getByLabelText("Definition for tier 1"), { target: { value: "Short requests" } });
    });
    expect(screen.queryByRole("textbox", { name: "Max conversation tokens before judge" })).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled();
    await userEvent.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(savedConfig().classifier_type).toBe("llm");
    expect(savedConfig()).not.toHaveProperty("heuristic_first_max_context_tokens");
  });

  it("saves a legacy heuristic-first router with a v2 chain and an edited success threshold", async () => {
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: {
            ...STORED_CONFIG,
            classifier_type: "heuristic_first",
            heuristic_first_max_tier: "SIMPLE",
            classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
            token_thresholds: { simple: 12, complex: 800 },
          },
        },
      },
    });
    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("Heuristic before the judge", "Heuristic v2");
    fireEvent.change(screen.getByRole("textbox", { name: "Success threshold" }), { target: { value: "1.1" } });
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    fireEvent.change(screen.getByRole("textbox", { name: "Success threshold" }), { target: { value: "0.88" } });
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    await userEvent.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    const expected = {
      classifier_type: "heuristic_first",
      local_heuristic: "heuristic_v2",
      heuristic_v2_success_threshold: 0.88,
      token_thresholds: { simple: 12, complex: 800 },
      classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
    };
    expect(savedConfig()).toMatchObject(expected);
  });

  it("blocks an invalid threshold edit and retains a corrected value when switching classifiers", async () => {
    const user = userEvent.setup();
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: {
            ...STORED_CONFIG,
            classifier_type: "heuristic_v2",
            heuristic_v2_success_threshold: 0.91,
          },
        },
      },
    });
    openAutoRouterAdvanced("Classification Method");
    fireEvent.change(screen.getByRole("textbox", { name: "Success threshold" }), { target: { value: "-0.1" } });
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();

    fireEvent.change(screen.getByRole("textbox", { name: "Success threshold" }), { target: { value: "0.88" } });
    await selectAutoRouterOption("Heuristic", "Rule-based");
    expect(screen.queryByRole("textbox", { name: "Success threshold" })).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(savedConfig()).toMatchObject({ classifier_type: "heuristic", heuristic_v2_success_threshold: 0.88 });
  });

  it("clears an invalid inactive threshold before saving the router", async () => {
    const user = userEvent.setup();
    renderModal();
    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("Heuristic", "Heuristic v2");
    fireEvent.change(screen.getByRole("textbox", { name: "Success threshold" }), { target: { value: "1.1" } });
    await selectAutoRouterOption("Heuristic", "Rule-based");
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Clear Heuristic v2 threshold" }));
    expect(screen.queryByRole("region", { name: "Inactive Heuristic v2 threshold" })).not.toBeInTheDocument();
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(savedConfig()).not.toHaveProperty("heuristic_v2_success_threshold");
  });

  // These keys are rewritten from form state on save, so if the modal renders the controls
  // without hydrating them, an untouched save silently wipes the stored configuration. This
  // drives the real component; a test of the payload builder alone cannot see that bug.
  it("preserves stored keyword matching through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderModal();

    await screen.findByRole("combobox", { name: "How often to classify" });
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());

    const config = savedConfig();
    expect(config.keyword_tier_rules).toEqual([{ keywords: ["invoice", "refund"], tier: "MEDIUM" }]);
    expect(config.escalation_keywords).toEqual(["urgent", "outage"]);
    expect(config.semantic_keyword_matching).toBe(true);
    expect(config.embedding_model).toBe("voyage-4-large");
    expect(config.match_threshold).toBe(0.72);
  });

  // Same gate as the create form: the dry-run's verdict has to stop the PATCH, or an operator sees
  // a raw 400 instead of the inline message the dry-run was added to give them.
  it("does not PATCH when the backend's dry-run rejects the config", async () => {
    const user = userEvent.setup();
    validateAutoRouterConfig.mockResolvedValueOnce({
      valid: false,
      error: "tier_labels cannot be combined with tier_definitions",
    });

    renderModal();
    await screen.findByRole("combobox", { name: "How often to classify" });
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(validateAutoRouterConfig).toHaveBeenCalled());
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });

  // The create form blocks this; the edit modal renders the same controls, so it must block it
  // too. The backend raises on semantic_keyword_matching without an embedding model or keyword
  // rules, so skipping the guard turns a friendly inline message into a raw 400.
  it("blocks a save that enables semantic matching with no embedding model", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: {
              ...STORED_CONFIG,
              semantic_keyword_matching: true,
              embedding_model: undefined,
              keyword_tier_rules: [{ keywords: ["invoice"], tier: "MEDIUM" }],
            },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

    await screen.findByRole("combobox", { name: "How often to classify" });
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(toast.fromError).toHaveBeenCalled());
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });

  // LIT-5133, edit side. Semantic matching is off here on purpose: it used to be the only thing
  // that checked a rule for keywords, so with it on this save was already blocked and the test
  // would pass without the fix. Off, the unfilled row was dropped and the save reported success.
  it("blocks a save that adds a keyword rule and leaves it empty", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: {
              ...STORED_CONFIG,
              semantic_keyword_matching: false,
              embedding_model: undefined,
            },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

    await screen.findByRole("combobox", { name: "How often to classify" });
    openAutoRouterAdvanced("Keyword/Semantic Matching");
    await user.click(screen.getByRole("button", { name: /add keyword rule/i }));

    // The modal renders the same controls as the create form, so it owes the same treatment:
    // the row says what is missing and the save is not offered while it is.
    expect(await screen.findByText("At least one keyword is required")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /save changes/i })).toBeDisabled();
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });

  it("gives the save back once the added keyword rule is filled", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: {
              ...STORED_CONFIG,
              semantic_keyword_matching: false,
              embedding_model: undefined,
            },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

    await screen.findByRole("combobox", { name: "How often to classify" });
    openAutoRouterAdvanced("Keyword/Semantic Matching");
    await user.click(screen.getByRole("button", { name: /add keyword rule/i }));
    expect(screen.getByRole("button", { name: /save changes/i })).toBeDisabled();

    await user.type(
      within(screen.getByText("Keywords 2").closest("div") as HTMLElement).getByRole("combobox"),
      "chargeback",
    );
    await user.click(await screen.findByText('Create "chargeback"'));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    expect(screen.queryByText("At least one keyword is required")).not.toBeInTheDocument();
  });
});

describe("EditAutoRouterModal advanced field round trips", () => {
  const storedAdvancedConfig = {
    ...STORED_CONFIG,
    route_housekeeping_to_cheapest_tier: false,
    housekeeping_patterns: ["conversation title"],
    reminder_markers: [{ open: "<a>", close: "</a>" }],
    max_tokens_from_tier_model: false,
  };

  const renderAdvancedModal = (props: Partial<React.ComponentProps<typeof EditAutoRouterModal>> = {}) =>
    renderModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: storedAdvancedConfig },
      },
      ...props,
    });

  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  it("reopens clamp and saves the selected output policy without changing other advanced settings", async () => {
    const user = userEvent.setup();
    renderAdvancedModal({
      modelData: {
        ...MODEL_DATA,
        litellm_params: {
          ...MODEL_DATA.litellm_params,
          complexity_router_config: { ...storedAdvancedConfig, max_tokens_from_tier_model: "clamp" },
        },
      },
    });

    openAutoRouterAdvanced("Housekeeping Routing");
    expect(screen.getByRole("switch", { name: "Route housekeeping calls to the cheapest tier" })).not.toBeChecked();
    expect(screen.getByRole("combobox", { name: "e.g., conversation title" })).toHaveValue("");

    openAutoRouterAdvanced("Ignore Custom Tags");
    expect(screen.getByLabelText("Opening tag")).toHaveValue("<a>");
    expect(screen.getByLabelText("Closing tag")).toHaveValue("</a>");

    openAutoRouterAdvanced("Response Format");
    expect(screen.getByRole("radio", { name: /^Respect caller budget/ })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: /^Pass through caller limit/ }));
    expect(screen.getByRole("radio", { name: /^Pass through caller limit/ })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: /^Use model ceiling/ }));
    expect(screen.getByRole("radio", { name: /^Use model ceiling/ })).toBeChecked();
    await user.click(screen.getByRole("radio", { name: /^Respect caller budget/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());

    expect(savedConfig().max_tokens_from_tier_model).toBe("clamp");
    expect(savedConfig()).toMatchObject({
      route_housekeeping_to_cheapest_tier: false,
      housekeeping_patterns: ["conversation title"],
      reminder_markers: [{ open: "<a>", close: "</a>" }],
    });
  });

  it("does not PATCH when the edit is cancelled", async () => {
    const user = userEvent.setup();
    const onCancel = vi.fn();
    renderAdvancedModal({ onCancel });
    await user.click(screen.getByRole("button", { name: /cancel/i }));
    expect(onCancel).toHaveBeenCalledOnce();
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });

  it("preserves all stored advanced fields through an untouched save", async () => {
    const user = userEvent.setup();
    renderAdvancedModal();
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(savedConfig()).toMatchObject({
      route_housekeeping_to_cheapest_tier: false,
      housekeeping_patterns: ["conversation title"],
      reminder_markers: [{ open: "<a>", close: "</a>" }],
      max_tokens_from_tier_model: false,
    });
  });
});

describe("EditAutoRouterModal classifier context window", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const STORED_LLM_CONFIG = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o-mini"], COMPLEX: ["gpt-4o-mini"], REASONING: ["gpt-4o-mini"] },
    classifier_type: "llm",
    classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
    classifier_context_window_size: 5,
    classifier_context_per_turn_chars: 300,
  };

  const renderLlmModal = () =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: STORED_LLM_CONFIG },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  // Hydration bugs are invisible to the payload-builder unit tests, which only exercise
  // buildUpdatedComplexityRouterConfig with a form value the caller already assembled by hand.
  // Only driving the real component through open, then save with nothing touched, catches a
  // missing initializeForm hydration line.
  it("shows the stored classifier context values and preserves them through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderLlmModal();

    openAutoRouterAdvanced("Classification Method");
    await screen.findByText("Context Window Size");
    expect(screen.getByDisplayValue("5")).toBeInTheDocument();
    expect(screen.queryByText("Context Per-Turn Character Limit")).not.toBeInTheDocument();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    const config = savedConfig();
    expect(config.classifier_context_window_size).toBe(5);
    expect(config.classifier_context_per_turn_chars).toBe(300);
  });

  // The prompt editor is a base-ui Dialog at z-index 50. Housing this form in an antd Modal put a
  // z-index 1000 overlay between the operator and it, so the editor opened underneath and could
  // not be read or typed into. jsdom does not paint, so the assertion is the invariant behind the
  // stacking: both overlays come from the one Dialog primitive the create form already uses.
  it("opens the classifier prompt editor in the same overlay layer as the form", async () => {
    const user = userEvent.setup();
    const { baseElement } = renderLlmModal();

    openAutoRouterAdvanced("Classification Method");
    await user.click(await screen.findByRole("button", { name: /prompt/i }));

    expect(await screen.findByLabelText("Classification instructions")).toBeInTheDocument();
    expect(baseElement.querySelectorAll('[data-slot="dialog-content"]')).toHaveLength(2);
  });

  it("persists an edited classifier context window size", async () => {
    const user = userEvent.setup();
    renderLlmModal();

    openAutoRouterAdvanced("Classification Method");
    const input = await screen.findByLabelText("Context Window Size");
    fireEvent.change(input, { target: { value: "8" } });

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_context_window_size).toBe(8);
  });
});

describe("EditAutoRouterModal assistant turns", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const STORED_CONFIG = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o-mini"], COMPLEX: ["gpt-4o-mini"], REASONING: ["gpt-4o-mini"] },
    classifier_type: "llm",
    classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
    classifier_context_include_assistant_turns: true,
  };

  const renderModal = () =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: STORED_CONFIG },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  // The create and edit stacks share the rendered control but duplicate the serializer, the
  // hydrator and the managed-key set, so a field wired into only one of them fails here and
  // nowhere else: the payload-builder unit tests are handed a form value assembled by hand.
  it("shows the stored value and preserves it through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderModal();

    openAutoRouterAdvanced("Classification Method");
    await screen.findByText("Include Assistant Turns");
    expect(screen.getByRole("switch", { name: "Include Assistant Turns" })).toBeChecked();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_context_include_assistant_turns).toBe(true);
  });

  it("persists turning assistant turns off", async () => {
    const user = userEvent.setup();
    renderModal();

    openAutoRouterAdvanced("Classification Method");
    await screen.findByText("Include Assistant Turns");
    await user.click(screen.getByRole("switch", { name: "Include Assistant Turns" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_context_include_assistant_turns).toBe(false);
  });
});

describe("EditAutoRouterModal classification frequency", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const renderWithStoredConfig = (complexity_router_config: Record<string, unknown>) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{ ...MODEL_DATA, litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config } }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  // A stored config with neither key now runs with affinity OFF, because both backend fields
  // default that way. The picker has to render what the router actually does, and an untouched
  // save must not flip it.
  it("shows a stored config with neither key as every request", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Classification Method");
    expect(await screen.findByRole("combobox", { name: "How often to classify" })).toHaveTextContent("Every request");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity).toBe(false);
  });

  it("shows a stored session_affinity=true as once per session and preserves it through an untouched save", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, session_affinity: true });

    openAutoRouterAdvanced("Classification Method");
    expect(await screen.findByRole("combobox", { name: "How often to classify" })).toHaveTextContent(
      "Once per session",
    );

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity).toBe(true);
  });

  it("persists picking once per session", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("How often to classify", "Once per session");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity).toBe(true);
  });

  it("persists picking every request back over a stored session pin", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, session_affinity: true });

    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("How often to classify", "Every request");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity).toBe(false);
  });

  it("clears a stored session pin when the operator moves to every new user message", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, session_affinity: true });

    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("How often to classify", "Every new user message");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity).toBe(false);
    expect(savedConfig().classification_mode).toBe("user_turn");
  });

  it("shows a stored user_turn as selected and preserves it through an untouched save", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, classification_mode: "user_turn" });

    openAutoRouterAdvanced("Classification Method");
    expect(await screen.findByRole("combobox", { name: "How often to classify" })).toHaveTextContent(
      "Every new user message",
    );

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classification_mode).toBe("user_turn");
  });

  it("persists switching a stored config to every new user message", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("How often to classify", "Every new user message");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classification_mode).toBe("user_turn");
  });

  it("rewrites the stored mode to every_request when the operator picks it back", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, classification_mode: "user_turn" });

    openAutoRouterAdvanced("Classification Method");
    await selectAutoRouterOption("How often to classify", "Every request");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classification_mode).toBe("every_request");
  });
});

describe("EditAutoRouterModal deployment affinity", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const renderWithStoredConfig = (complexity_router_config: Record<string, unknown>) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{ ...MODEL_DATA, litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config } }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  it("shows a stored config with no deployment_affinity key as on, matching the backend default", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Affinity");
    expect(await screen.findByRole("switch", { name: "Pin one model deployment per tier" })).toBeChecked();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().deployment_affinity).toBe(true);
  });

  it("shows a stored deployment_affinity=false as off and preserves it through an untouched save", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, deployment_affinity: false });

    openAutoRouterAdvanced("Affinity");
    expect(await screen.findByRole("switch", { name: "Pin one model deployment per tier" })).not.toBeChecked();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().deployment_affinity).toBe(false);
  });

  it("persists turning deployment affinity off", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Affinity");
    await user.click(await screen.findByRole("switch", { name: "Pin one model deployment per tier" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().deployment_affinity).toBe(false);
  });

  it("preserves an idle TTL through an untouched save", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, session_affinity_ttl_seconds: 300 });

    openAutoRouterAdvanced("Affinity");
    expect(await screen.findByLabelText("How long a pin survives idle (seconds)")).toHaveValue("300");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity_ttl_seconds).toBe(300);
  });

  it("persists an edited idle TTL", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Affinity");
    const ttl = await screen.findByLabelText("How long a pin survives idle (seconds)");
    fireEvent.change(ttl, { target: { value: "300" } });
    fireEvent.blur(ttl);

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().session_affinity_ttl_seconds).toBe(300);
  });

  it("removes the idle TTL when cleared", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, session_affinity_ttl_seconds: 300 });

    openAutoRouterAdvanced("Affinity");
    const ttl = await screen.findByLabelText("How long a pin survives idle (seconds)");
    fireEvent.change(ttl, { target: { value: "" } });
    fireEvent.blur(ttl);

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).not.toHaveProperty("session_affinity_ttl_seconds");
  });

  // modality_pin_override is a managed key, so the modal rewrites it from form state on save. A
  // hydration gap would silently turn a stored override off on the next untouched save.
  it("shows a stored modality_pin_override=true as on and preserves it through an untouched save", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, modality_routing: true, modality_pin_override: true });

    openAutoRouterAdvanced("Modality Routing");
    expect(await screen.findByRole("switch", { name: "Override session pin for image requests" })).toBeChecked();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().modality_pin_override).toBe(true);
  });

  it("persists turning the modality pin override on", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig({ ...STORED_CONFIG, modality_routing: true });

    openAutoRouterAdvanced("Modality Routing");
    await user.click(await screen.findByRole("switch", { name: "Override session pin for image requests" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().modality_pin_override).toBe(true);
  });

  it("writes modality_pin_override=false for a stored config that never carried the key", async () => {
    const user = userEvent.setup();
    renderWithStoredConfig(STORED_CONFIG);

    openAutoRouterAdvanced("Modality Routing");
    expect(await screen.findByRole("switch", { name: "Override session pin for image requests" })).toHaveAttribute(
      "aria-disabled",
      "true",
    );

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().modality_pin_override).toBe(false);
  });
});

describe("EditAutoRouterModal custom classifier prompt and fallback", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const STORED_CUSTOM_CONFIG = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o-mini"], COMPLEX: ["gpt-4o-mini"], REASONING: ["gpt-4o-mini"] },
    classifier_type: "llm",
    classifier_llm_config: {
      model: "gpt-4o-mini",
      timeout_ms: 3000,
      system_prompt: "Grade data sensitivity, not difficulty.",
    },
    classifier_fallback: "default_model",
  };

  const renderCustomModal = () =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: STORED_CUSTOM_CONFIG },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  // Both keys are rewritten from form state on save, so a missing hydration line would silently
  // wipe an operator's custom prompt the first time they opened this modal for anything else.
  it("preserves a stored custom prompt and fallback through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderCustomModal();

    openAutoRouterAdvanced("Classification Method");
    expect(await screen.findByRole("button", { name: "Edit custom prompt" })).toBeInTheDocument();
    expect(screen.getByRole("radio", { name: /Route to the default model/ })).toBeChecked();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    const config = savedConfig();
    expect(config.classifier_llm_config.system_prompt).toBe("Grade data sensitivity, not difficulty.");
    expect(config.classifier_fallback).toBe("default_model");
  });

  it("persists a switch back to the heuristic fallback", async () => {
    const user = userEvent.setup();
    renderCustomModal();

    openAutoRouterAdvanced("Classification Method");
    await user.click(await screen.findByRole("radio", { name: /Score with the heuristic/ }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_fallback).toBe("heuristic");
  });

  it("drops the override when the prompt is reset to the default", async () => {
    const user = userEvent.setup();
    renderCustomModal();

    openAutoRouterAdvanced("Classification Method");
    await user.click(await screen.findByRole("button", { name: "Reset to default" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_llm_config).not.toHaveProperty("system_prompt");
  });
});

describe("EditAutoRouterModal default model", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const savedDefaultModel = () => {
    const [, payload] = modelPatchUpdateCall.mock.calls.at(-1) ?? [];
    return payload?.litellm_params?.complexity_router_default_model;
  };

  const renderWithStoredPin = (default_model?: string) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: { ...STORED_CONFIG, ...(default_model && { default_model }) },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  // No config blob marker — only litellm_params.complexity_router_default_model, as an untouched
  // router looked before this PR's marker existed, or one an external API call wrote directly to.
  const renderWithLitellmParamsDefaultOnly = (complexityRouterDefaultModel: string) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: STORED_CONFIG,
            complexity_router_default_model: complexityRouterDefaultModel,
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  it("preserves a stored pin through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderWithStoredPin("out-of-band-default");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedDefaultModel()).toBe("out-of-band-default");
    expect(savedConfig()).toMatchObject({ default_model: "out-of-band-default" });
  });

  it("shows a stored pin as the selection, so the saved value is not a hidden one", async () => {
    renderWithStoredPin("out-of-band-default");

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue("out-of-band-default");
  });

  // The pin is recorded in the config rather than inferred by comparing the stored default to a
  // re-derivation, so pinning the model the tiers already imply still reads back as a pin.
  it("keeps a pin that matches what the tiers derive", async () => {
    const user = userEvent.setup();
    renderWithStoredPin(STORED_CONFIG.tiers.MEDIUM[0]);

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue(STORED_CONFIG.tiers.MEDIUM[0]);

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).toMatchObject({ default_model: STORED_CONFIG.tiers.MEDIUM[0] });
  });

  // Greptile P1 on #36615: with no config blob marker, a litellm_params default that merely
  // matches what the tiers derive is indistinguishable from the pre-PR auto-derive-and-write
  // behavior (main always wrote a tier-derived value there on every save). Treating it as a pin
  // would freeze every pre-existing router's default away from its tiers, so it stays unpinned.
  it("treats a litellm_params default matching tier-derivation as unpinned, not a frozen-in pin", async () => {
    const user = userEvent.setup();
    renderWithLitellmParamsDefaultOnly(STORED_CONFIG.tiers.MEDIUM[0]);

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue("");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).not.toHaveProperty("default_model");
    expect(savedDefaultModel()).toBe(STORED_CONFIG.tiers.MEDIUM[0]);
  });

  // Greptile P1 on #36615: a litellm_params default that diverges from tier-derivation could only
  // have gotten there via an explicit override — set by the API directly, since this UI's own
  // save path keeps it in sync with tiers whenever there's no pin. That divergence must survive
  // the next save instead of being silently recomputed away.
  it("treats a diverging litellm_params default as an external pin and preserves it", async () => {
    const user = userEvent.setup();
    renderWithLitellmParamsDefaultOnly("claude-sonnet-4");

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue("claude-sonnet-4");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).toMatchObject({ default_model: "claude-sonnet-4" });
    expect(savedDefaultModel()).toBe("claude-sonnet-4");
  });

  // The config blob marker is this UI's own authoritative record of intent (see
  // hydratePinnedDefaultModel), so it wins even over a litellm_params value that disagrees —
  // e.g. a stale value from before the operator most recently changed the pin.
  it("prefers the config blob marker over a diverging litellm_params value", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: { ...STORED_CONFIG, default_model: "blob-pin" },
            complexity_router_default_model: "stale-litellm-params-value",
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue("blob-pin");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).toMatchObject({ default_model: "blob-pin" });
  });

  // This modal only requires one non-empty tier, so a COMPLEX-only router is reachable here even
  // though the backend raises on it. The block keeps that failure at save time instead of init.
  it("blocks a save when neither the tiers nor a pin give the backend a default", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: {
              ...STORED_CONFIG,
              tiers: { SIMPLE: [], MEDIUM: [], COMPLEX: ["complex-model"], REASONING: [] },
            },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("Simple or Medium tier")));
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });

  it("leaves a router with no stored pin tracking its tiers", async () => {
    const user = userEvent.setup();
    renderWithStoredPin();

    const select = await screen.findByRole("combobox", { name: "Default model" });
    expect(select).toHaveValue("");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedDefaultModel()).toBe(STORED_CONFIG.tiers.MEDIUM[0]);
    expect(savedConfig()).not.toHaveProperty("default_model");
  });
});

describe("EditAutoRouterModal plan-mode minimum tier", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const renderWithStoredTier = (plan_mode_min_tier?: string) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: { ...STORED_CONFIG, ...(plan_mode_min_tier && { plan_mode_min_tier }) },
          },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  const openPlanModePanel = async (user: ReturnType<typeof userEvent.setup>) => {
    openAutoRouterAdvanced("Plan-Mode Override");
  };

  it("shows a stored tier as an enabled override, so the saved value is not a hidden one", async () => {
    const user = userEvent.setup();
    renderWithStoredTier("MEDIUM");
    await openPlanModePanel(user);
    expect(await screen.findByRole("switch", { name: "Route plan-mode requests to a minimum tier" })).toBeChecked();
  });

  it("preserves a stored tier through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderWithStoredTier("MEDIUM");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).toMatchObject({ plan_mode_min_tier: "MEDIUM" });
  });

  it("turning the override off removes the stored tier from the saved config", async () => {
    const user = userEvent.setup();
    renderWithStoredTier("MEDIUM");
    await openPlanModePanel(user);
    await user.click(await screen.findByRole("switch", { name: "Route plan-mode requests to a minimum tier" }));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig()).not.toHaveProperty("plan_mode_min_tier");
  });
});

describe("EditAutoRouterModal with a stored custom tier set", () => {
  const CUSTOM_STORED = {
    tiers: { CASUAL: ["gpt-4o-mini"], SECURITY_REVIEW: ["gpt-4o-mini"] },
    tier_definitions: [
      { name: "CASUAL", description: "small talk" },
      { name: "SECURITY_REVIEW", description: "audits and vulnerability review" },
    ],
    fallback_tier: "CASUAL",
    classifier_type: "llm",
    classifier_llm_config: { model: "gpt-4o-mini", timeout_ms: 3000 },
    plan_mode_min_tier: "SECURITY_REVIEW",
    classification_prompt: "operator written preamble",
    tier_model_configs: {
      SECURITY_REVIEW: [{ model_name: "gpt-4o-mini", litellm_params: { reasoning_effort: "high" } }],
    },
  };

  const renderCustomModal = () =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: CUSTOM_STORED },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  it("shows the stored tier names rather than the built-in four", async () => {
    renderCustomModal();
    expect(await screen.findByText("SECURITY_REVIEW Tier")).toBeInTheDocument();
    expect(screen.queryByText("Simple Tier")).not.toBeInTheDocument();
  });

  it("saves an untouched custom-tier router back byte-identically, tier set and floor included", async () => {
    const user = userEvent.setup();
    renderCustomModal();

    await screen.findByText("SECURITY_REVIEW Tier");
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());

    const config = savedConfig();
    expect(config.tier_definitions).toEqual(CUSTOM_STORED.tier_definitions);
    expect(config.tiers).toEqual(CUSTOM_STORED.tiers);
    expect(config.fallback_tier).toBe("CASUAL");
    expect(config.plan_mode_min_tier).toBe("SECURITY_REVIEW");
    expect(config.classification_prompt).toBe("operator written preamble");
    expect(config.classifier_type).toBe("llm");
  });

  it("keeps the stored per-model reasoning effort, which hydrates by tier name and saves by row id", async () => {
    const user = userEvent.setup();
    renderCustomModal();

    await screen.findByText("SECURITY_REVIEW Tier");
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());

    expect(savedConfig().tier_model_configs).toEqual(CUSTOM_STORED.tier_model_configs);
  });
});
describe("EditAutoRouterModal prompt compression", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const savedLitellmParams = () => {
    const [, payload] = modelPatchUpdateCall.mock.calls.at(-1) ?? [];
    return payload?.litellm_params;
  };

  const renderWithStoredCompression = (compression?: {
    auto_router_routing_compression?: string;
    auto_router_model_compression?: string;
  }) =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, ...compression },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  it("should clear both saved compression overrides when inheritance is selected", async () => {
    const user = userEvent.setup();
    renderWithStoredCompression({
      auto_router_routing_compression: "routing-compressor",
      auto_router_model_compression: "model-compressor",
    });

    openAutoRouterAdvanced("Compression");
    await user.click(screen.getAllByRole("button", { name: "Clear" })[0]);
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(modelPatchUpdateCall).toHaveBeenCalledWith(
        "token",
        expect.objectContaining({
          litellm_params: expect.objectContaining({
            model: "auto_router/complexity_router",
            auto_router_routing_compression: null,
            auto_router_model_compression: null,
          }),
        }),
        "auto-1",
      ),
    );
  });

  it("should discard a cancelled clear and preserve compression when the saved choice is restored", async () => {
    const user = userEvent.setup();
    const stored = { auto_router_routing_compression: "none", auto_router_model_compression: "model-compressor" };
    const view = renderWithStoredCompression(stored);

    openAutoRouterAdvanced("Compression");
    await user.click(screen.getAllByRole("button", { name: "Clear" })[0]);
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
    view.unmount();

    renderWithStoredCompression(stored);
    openAutoRouterAdvanced("Compression");
    expect(screen.getByRole("combobox", { name: "Routing decision compression" })).toHaveValue("None (no compression)");
    await user.click(screen.getAllByRole("button", { name: "Clear" })[0]);
    await user.click(screen.getByRole("combobox", { name: "Routing decision compression" }));
    await user.click(screen.getByRole("option", { name: "None (no compression)" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedLitellmParams()).toMatchObject(stored);
  });

  it("leaves both compression keys out of an untouched save when none were stored", async () => {
    const user = userEvent.setup();
    renderWithStoredCompression();

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedLitellmParams()).not.toHaveProperty("auto_router_routing_compression");
    expect(savedLitellmParams()).not.toHaveProperty("auto_router_model_compression");
  });

  it.each([
    { auto_router_routing_compression: "headroom-a", auto_router_model_compression: "headroom-a" },
    { auto_router_routing_compression: "routing-compressor" },
    { auto_router_model_compression: "model-compressor" },
  ])("should preserve the exact stored compression fields through an untouched save: %j", async (stored) => {
    const user = userEvent.setup();
    await withSettledRouterAvailability(() => renderWithStoredCompression(stored));

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(
      Object.fromEntries(
        Object.entries(savedLitellmParams()).filter(
          ([key]) => key === "auto_router_routing_compression" || key === "auto_router_model_compression",
        ),
      ),
    ).toEqual(stored);
  });

  it("shows a stored different-compression choice as Use a different compression, not Same", async () => {
    const user = userEvent.setup();
    renderWithStoredCompression({
      auto_router_routing_compression: "headroom-a",
      auto_router_model_compression: "none",
    });

    openAutoRouterAdvanced("Compression");

    expect(await screen.findByRole("combobox", { name: "Routing decision compression" })).toHaveValue("headroom-a");
    expect(screen.getByRole("radio", { name: "Use a different compression" })).toBeChecked();
    expect(screen.getByRole("combobox", { name: "Model call compression" })).toHaveValue("None (no compression)");
  });

  it("preserves a stored different-compression choice through an untouched open-and-save", async () => {
    const user = userEvent.setup();
    renderWithStoredCompression({
      auto_router_routing_compression: "headroom-a",
      auto_router_model_compression: "none",
    });

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedLitellmParams()?.auto_router_routing_compression).toBe("headroom-a");
    expect(savedLitellmParams()?.auto_router_model_compression).toBe("none");
  });
});

describe("EditAutoRouterModal classifier vision", () => {
  beforeEach(() => {
    modelPatchUpdateCall.mockClear();
  });

  const STORED_CONFIG = {
    tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o-mini"], COMPLEX: ["gpt-4o-mini"], REASONING: ["gpt-4o-mini"] },
    classifier_type: "llm",
    classifier_llm_config: {
      model: "gpt-4o-mini",
      timeout_ms: 3000,
      vision: { enabled: true, max_images: 2 },
    },
  };

  const renderModal = () =>
    renderWithProviders(
      <EditAutoRouterModal
        isVisible
        onCancel={vi.fn()}
        onSuccess={vi.fn()}
        modelData={{
          ...MODEL_DATA,
          litellm_params: { ...MODEL_DATA.litellm_params, complexity_router_config: STORED_CONFIG },
        }}
        accessToken="token"
        userRole="Admin"
      />,
    );

  it("hydrates and keeps a stored vision setting through an untouched save", async () => {
    const user = userEvent.setup();
    await withSettledRouterAvailability(renderModal);

    openAutoRouterAdvanced("Classification Method");
    expect(screen.getByRole("switch", { name: "Use images for classification" })).toBeChecked();
    expect(screen.getByLabelText("Maximum images per request")).toHaveValue("2");

    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_llm_config).toMatchObject({ vision: { enabled: true, max_images: 2 } });
  });

  it("removes vision when the operator turns it off", async () => {
    const user = userEvent.setup();
    renderModal();

    openAutoRouterAdvanced("Classification Method");
    await user.click(screen.getByRole("switch", { name: "Use images for classification" }));
    await waitFor(() => expect(screen.getByRole("button", { name: /save changes/i })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
    expect(savedConfig().classifier_llm_config).not.toHaveProperty("vision");
  });
});

describe("EditAutoRouterModal availability checks", () => {
  it("blocks a rapid save while checking a changed definition and recovers after reset", async () => {
    testQueryClient.clear();
    modelPatchUpdateCall.mockClear();
    vi.mocked(apiClient.post).mockResolvedValue({ allowances: [], error: null });
    const user = userEvent.setup();
    renderModal();
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    let complete: ((result: unknown) => void) | undefined;
    vi.mocked(apiClient.post).mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          complete = resolve;
        }),
    );
    await user.click(screen.getByRole("button", { name: "Edit tiers" }));
    fireEvent.change(screen.getByLabelText("Definition for tier 1"), { target: { value: "Custom definition" } });
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(complete).toBeDefined());
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
    await act(async () => complete?.({ allowances: [], error: "Custom tiers have no available allowance" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Custom tiers have no available allowance");
    expect(screen.getByRole("button", { name: "Save Changes" })).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Restore defaults" }));
    await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
    await user.click(screen.getByRole("button", { name: "Save Changes" }));
    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
  });
});

describe("EditAutoRouterModal deployed decision classifier", () => {
  it.each(["decisions", undefined])(
    "shows and changes the saved deployment without ignored legacy model controls (mode=%s)",
    async (mode) => {
      vi.mocked(fetchAvailableModels).mockResolvedValueOnce([
        { model_group: "decision-one", mode },
        { model_group: "decision-two", mode },
        { model_group: "gpt-4o-mini", mode: "chat" },
      ]);
      modelPatchUpdateCall.mockClear();
      renderModal({
        modelData: {
          ...MODEL_DATA,
          litellm_params: {
            ...MODEL_DATA.litellm_params,
            complexity_router_config: {
              ...STORED_CONFIG,
              classifier_type: "oss_classifier",
              opensource_classifier_config: { provider: "jev", model: "jev-latest", deployment_name: "decision-one" },
            },
          },
        },
      });
      const picker = await screen.findByRole("combobox", { name: "Decision model" });
      expect(picker).toHaveValue("decision-one");
      await userEvent.click(picker);
      await userEvent.click(await screen.findByRole("option", { name: "decision-two" }));
      expect(picker).toHaveValue("decision-two");
      openAutoRouterAdvanced("Classification Method");
      expect(screen.queryByLabelText("Classifier Model")).not.toBeInTheDocument();
      fireEvent.change(screen.getByLabelText("Classifier Timeout (ms)"), { target: { value: "4500" } });
      await waitFor(() => expect(screen.getByRole("button", { name: "Save Changes" })).toBeEnabled());
      await userEvent.click(screen.getByRole("button", { name: "Save Changes" }));
      await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalled());
      expect(savedConfig().opensource_classifier_config).toEqual(
        expect.objectContaining({
          deployment_name: "decision-two",
          timeout_ms: 4500,
        }),
      );
    },
  );
});

describe("EditAutoRouterModal Switchyard", () => {
  const SWITCHYARD_MODEL = {
    model_name: "stage-router",
    litellm_params: {
      model: "auto_router/switchyard",
      switchyard_router_config: {
        algorithm: "stage_router",
        models: { capable: "strong", efficient: "fast" },
        options: { picker: "efficient_first" },
      },
    },
    model_info: { id: "switchyard-1", access_groups: [] },
  };

  it("hands the saved router back to the caller and closes, so reopening shows the new values", async () => {
    const onSuccess = vi.fn();
    const onCancel = vi.fn();
    renderModal({ modelData: SWITCHYARD_MODEL, onSuccess, onCancel });
    const name = await screen.findByLabelText("Router name");
    fireEvent.change(name, { target: { value: "renamed-router" } });
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(onSuccess).toHaveBeenCalledTimes(1));
    const saved = onSuccess.mock.calls[0][0];
    expect(saved.model_name).toBe("renamed-router");
    expect(saved.model_info.id).toBe("switchyard-1");
    expect(saved.litellm_params.switchyard_router_config.models).toEqual({ capable: "strong", efficient: "fast" });
    expect(onCancel).toHaveBeenCalled();
  });
});

describe("EditAutoRouterModal Emissary", () => {
  const EMISSARY_MODEL = {
    model_name: "emissary-coding",
    litellm_params: {
      model: "auto_router/emissary",
      emissary_router_config: {
        router_model: "emissary-model-router-shared-v4",
        models: [
          { label: "claude-opus-5.5", model_group: "claude-opus", effort_routing: true },
          { label: "claude-sonnet-5.5", model_group: "sonnet-prod", effort_routing: true },
        ],
        default: "claude-opus-5.5",
        confidence: 0.7,
        is_zdr: true,
        timeout_ms: 3000,
        circuit_breaker_enabled: true,
        circuit_breaker_cooldown_seconds: 30,
      },
    },
    model_info: { id: "emissary-1", access_groups: [] },
  };

  beforeEach(() => {
    testQueryClient.clear();
    modelPatchUpdateCall.mockClear();
    emissaryRouterModelsCall.mockReset();
    emissaryRouterModelsCall.mockResolvedValue(EMISSARY_ROUTER_MODELS_RESPONSE);
    vi.mocked(fetchAvailableModels).mockResolvedValue(
      ["claude-opus", "sonnet-prod"].map((model_group) => ({ model_group })),
    );
  });

  afterEach(() => {
    vi.mocked(fetchAvailableModels).mockResolvedValue([{ model_group: "gpt-4o-mini" }]);
  });

  it("emissary edit keeps the stored key when the key field is blank", async () => {
    const onSuccess = vi.fn();
    const onCancel = vi.fn();
    const user = userEvent.setup();
    renderModal({ modelData: EMISSARY_MODEL, onSuccess, onCancel });

    expect(await screen.findByRole("heading", { name: "Edit Emissary router" })).toBeInTheDocument();
    expect(screen.getByLabelText("Emissary key")).toHaveAttribute(
      "placeholder",
      "Leave blank to keep the current key.",
    );
    expect(
      screen.getByText(
        "The current key is the one saved with this router, or the proxy’s EMISSARY_API_KEY if none is saved.",
      ),
    ).toBeInTheDocument();
    expect(screen.queryByText(/Stored/)).not.toBeInTheDocument();
    expect(
      screen.queryByText("Leave blank to use the proxy’s EMISSARY_API_KEY. A custom API base needs its own key."),
    ).not.toBeInTheDocument();
    expect(screen.queryByPlaceholderText(/Stored/)).not.toBeInTheDocument();
    expect(screen.getByLabelText("Emissary key")).toHaveAttribute("autocomplete", "new-password");
    expect(await screen.findByRole("combobox", { name: "Model group for claude-sonnet-5.5" })).toHaveTextContent(
      "sonnet-prod",
    );
    await chooseSelectOption(user, screen.getByRole("combobox", { name: "Default" }), "claude-sonnet-5.5");
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    const [token, payload, modelId] = modelPatchUpdateCall.mock.calls[0];
    expect([token, modelId]).toEqual(["token", "emissary-1"]);
    expect(payload).toEqual({
      model_name: "emissary-coding",
      litellm_params: {
        model: "auto_router/emissary",
        emissary_router_config: {
          ...EMISSARY_MODEL.litellm_params.emissary_router_config,
          default: "claude-sonnet-5.5",
        },
      },
    });
    expect(emissaryRouterModelsCall).toHaveBeenCalledExactlyOnceWith("token", { model_id: "emissary-1" });
    expect(onSuccess.mock.calls[0][0]).toMatchObject({
      model_name: "emissary-coding",
      model_info: { id: "emissary-1" },
      litellm_params: { emissary_router_config: { default: "claude-sonnet-5.5" } },
    });
    expect(onCancel).toHaveBeenCalled();
  });

  it("loads with a newly typed key and saves it", async () => {
    renderModal({ modelData: EMISSARY_MODEL });
    await screen.findByRole("combobox", { name: "Model group for claude-opus-5.5" });
    fireEvent.change(screen.getByLabelText("Emissary key"), { target: { value: "k" } });
    fireEvent.click(screen.getByRole("button", { name: "Load router models" }));
    await waitFor(() => expect(emissaryRouterModelsCall).toHaveBeenLastCalledWith("token", { api_key: "k" }));
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));

    await waitFor(() => expect(modelPatchUpdateCall).toHaveBeenCalledOnce());
    expect(modelPatchUpdateCall.mock.calls[0][1].litellm_params.api_key).toBe("k");
  });

  it("refuses to load or save once a stored API base is cleared, since the PATCH would keep it", async () => {
    const baseRequired = "Enter an API base URL. The stored one can't be cleared here.";
    const litellm_params = { ...EMISSARY_MODEL.litellm_params, api_base: "https://emissary.internal" };
    renderModal({ modelData: { ...EMISSARY_MODEL, litellm_params } });
    await screen.findByRole("combobox", { name: "Model group for claude-opus-5.5" });
    const apiBase = screen.getByLabelText("API base (advanced)");
    expect(apiBase).toHaveValue("https://emissary.internal");
    fireEvent.change(apiBase, { target: { value: "" } });
    fireEvent.change(screen.getByLabelText("Emissary key"), { target: { value: "k" } });

    fireEvent.click(screen.getByRole("button", { name: "Load router models" }));
    expect(await screen.findByText(baseRequired)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
    await waitFor(() => expect(screen.getAllByText(baseRequired)).toHaveLength(2));

    // The one listing call is the dialog's own load through the stored connection, before the edit.
    expect(emissaryRouterModelsCall).toHaveBeenCalledExactlyOnceWith("token", { model_id: "emissary-1" });
    expect(modelPatchUpdateCall).not.toHaveBeenCalled();
  });
});

describe("EditAutoRouterModal tier model options", () => {
  afterEach(() => {
    vi.mocked(fetchAutoRouterModels).mockResolvedValue([{ model_group: "gpt-4o-mini" }]);
    vi.mocked(fetchAvailableModels).mockResolvedValue([{ model_group: "gpt-4o-mini" }]);
  });

  const simpleTierOptions = async () => {
    await userEvent.click(await screen.findByRole("combobox", { name: "Select model(s) for simple queries" }));
  };

  it("offers a team router's own models to an admin editing it, not the proxy-wide list", async () => {
    vi.mocked(fetchAutoRouterModels).mockResolvedValue([{ model_group: "team-byok" }]);
    vi.mocked(fetchAvailableModels).mockResolvedValue([{ model_group: "proxy-only" }]);
    renderModal({ modelData: { ...MODEL_DATA, model_info: { ...MODEL_DATA.model_info, team_id: "team-1" } } });

    await simpleTierOptions();

    expect(await screen.findByRole("option", { name: "team-byok" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "proxy-only" })).not.toBeInTheDocument();
    expect(fetchAutoRouterModels).toHaveBeenLastCalledWith("token", "team-1");
  });

  it("offers the caller's own models for a router that belongs to no team", async () => {
    vi.mocked(fetchAutoRouterModels).mockResolvedValue([{ model_group: "team-byok" }]);
    vi.mocked(fetchAvailableModels).mockResolvedValue([{ model_group: "proxy-only" }]);
    renderModal();

    await simpleTierOptions();

    expect(await screen.findByRole("option", { name: "proxy-only" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "team-byok" })).not.toBeInTheDocument();
  });
});
