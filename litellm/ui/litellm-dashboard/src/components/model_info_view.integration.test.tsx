import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React, { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import ModelInfoView from "./model_info_view";
import { EMPTY_DAILY_ACTIVITY_RESPONSE } from "./UsagePage/dailyActivityApi";
import { toast } from "@/lib/toast";
import * as networking from "./networking";
import { useUserLookup } from "@/app/(dashboard)/hooks/users/useUsers";
vi.mock("./model_info/KubernetesPodsCard", () => ({
  default: ({ modelId }: { modelId: string }) => <div data-testid="kubernetes-pods-card">{modelId}</div>,
}));
vi.mock(
  "@/app/(dashboard)/hooks/autoRouter/useComplexityScorerDefaults",
  async () => await import("../../tests/mocks/complexityScorerDefaults"),
);

vi.mock("../../utils/dataUtils", () => ({
  copyToClipboard: vi.fn().mockResolvedValue(true),
}));

vi.mock("./networking", () => ({
  dailyActivityAggregatedCall: vi.fn(),
  credentialGetCall: vi.fn(),
  credentialListCall: vi.fn(),
  getGuardrailsList: vi.fn(),
  tagListCall: vi.fn(),
  testConnectionRequest: vi.fn(),
  testModelGroupConnection: vi.fn(),
  modelPatchUpdateCall: vi.fn(),
  modelDeleteCall: vi.fn(),
  credentialCreateCall: vi.fn(),
  vectorStoreListCall: vi.fn(),
}));

const mockUseModelsInfo = vi.fn();
const mockUseModelHub = vi.fn();

vi.mock("@/app/(dashboard)/hooks/models/useModels", () => ({
  useModelsInfo: (...args: any[]) => mockUseModelsInfo(...args),
  useModelHub: (...args: any[]) => mockUseModelHub(...args),
}));

const mockUseModelCostMap = vi.fn();
vi.mock("@/app/(dashboard)/hooks/models/useModelCostMap", () => ({
  useModelCostMap: (...args: any[]) => mockUseModelCostMap(...args),
}));

const mockUseTeams = vi.fn();
vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useTeams: () => mockUseTeams(),
}));

vi.mock("@/app/(dashboard)/hooks/users/useUsers", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/app/(dashboard)/hooks/users/useUsers")>();
  return { ...actual, useUserLookup: vi.fn() };
});

vi.mock("next/navigation", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/navigation")>()),
  useRouter: () => ({ push: vi.fn() }),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    token: "123",
    accessToken: "123",
    userId: "user-1",
    userEmail: "user@example.com",
    userRole: "Admin",
    premiumUser: true,
    disabledPersonalKeyCreation: null,
    showSSOBanner: false,
  }),
}));

const mockUsePtuCostAttributionEnabled = vi.fn();
vi.mock("@/app/(dashboard)/hooks/uiSettings/usePtuCostAttributionEnabled", () => ({
  usePtuCostAttributionEnabled: () => mockUsePtuCostAttributionEnabled(),
}));

const mockToast = vi.mocked(toast);
const mockCredentialGetCall = vi.mocked(networking.credentialGetCall);
const mockCredentialListCall = vi.mocked(networking.credentialListCall);
const mockGetGuardrailsList = vi.mocked(networking.getGuardrailsList);
const mockTagListCall = vi.mocked(networking.tagListCall);
const mockTestConnectionRequest = vi.mocked(networking.testConnectionRequest);
const mockTestModelGroupConnection = vi.mocked(networking.testModelGroupConnection);
const mockModelPatchUpdateCall = vi.mocked(networking.modelPatchUpdateCall);
const mockModelDeleteCall = vi.mocked(networking.modelDeleteCall);
const mockCredentialCreateCall = vi.mocked(networking.credentialCreateCall);
const mockVectorStoreListCall = vi.mocked(networking.vectorStoreListCall);

describe("ModelInfoView", () => {
  let queryClient: QueryClient;

  const defaultModelData = {
    model_name: "GPT-4",
    litellm_params: {
      model: "gpt-4",
      api_base: "https://api.openai.com/v1",
      custom_llm_provider: "openai",
      litellm_credential_name: "selected-credential",
    },
    model_info: {
      id: "123",
      created_by: "123",
      created_at: "2024-01-01T00:00:00Z",
      db_model: true,
      input_cost_per_token: 0.00003,
      output_cost_per_token: 0.00006,
    },
  };

  const DEFAULT_ADMIN_PROPS = {
    modelId: "123",
    onClose: vi.fn(),
    accessToken: "test-token",
    userID: "123",
    userRole: "Admin",
    isViewOnly: false,
    onModelUpdate: vi.fn(),
    modelAccessGroups: ["group1", "group2"],
  };

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });
    vi.clearAllMocks();
    vi.mocked(useUserLookup).mockReturnValue({ data: null } as ReturnType<typeof useUserLookup>);
    mockUsePtuCostAttributionEnabled.mockReturnValue(false);
    mockUseTeams.mockReturnValue({ data: undefined, isLoading: false, error: null });

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [defaultModelData],
      },
      isLoading: false,
      error: null,
    });

    mockUseModelHub.mockReturnValue({
      data: {
        data: [],
      },
      isLoading: false,
      error: null,
    });

    mockUseModelCostMap.mockReturnValue({
      data: {},
      isLoading: false,
      error: null,
    });

    mockCredentialGetCall.mockResolvedValue({
      credential_name: "test-credential",
      credential_values: {},
      credential_info: {},
    });
    mockCredentialListCall.mockResolvedValue({
      credentials: [
        {
          credential_name: "selected-credential",
          credential_values: {},
          credential_info: {},
        },
      ],
    });

    mockGetGuardrailsList.mockResolvedValue({
      guardrails: [{ guardrail_name: "content_filter" }, { guardrail_name: "toxicity_filter" }],
    });

    mockTagListCall.mockResolvedValue({
      test_tag: {
        name: "test_tag",
        description: "A test tag",
        models: [],
        created_at: "2024-01-01T00:00:00Z",
        updated_at: "2024-01-01T00:00:00Z",
      },
      production_tag: {
        name: "production_tag",
        description: "Production ready models",
        models: [],
        created_at: "2024-01-01T00:00:00Z",
        updated_at: "2024-01-01T00:00:00Z",
      },
    });

    mockTestConnectionRequest.mockResolvedValue({
      status: "success",
    });

    mockVectorStoreListCall.mockResolvedValue({
      data: [
        { vector_store_id: "vs-alpha", vector_store_name: "Alpha" },
        { vector_store_id: "vs-beta", vector_store_name: "Beta" },
      ],
    } as never);
    mockModelPatchUpdateCall.mockResolvedValue({});
    mockModelDeleteCall.mockResolvedValue({});
    mockCredentialCreateCall.mockResolvedValue({});
  });

  const wrapper = ({ children }: { children: ReactNode }) => (
    <NuqsTestingAdapter hasMemory>
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    </NuqsTestingAdapter>
  );

  it("loads Activity for the underlying model only when its tab is opened", async () => {
    vi.mocked(networking.dailyActivityAggregatedCall).mockReset().mockResolvedValue(EMPTY_DAILY_ACTIVITY_RESPONSE);
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const activityTab = await screen.findByRole("tab", { name: "Activity" });
    expect(networking.dailyActivityAggregatedCall).not.toHaveBeenCalled();

    fireEvent.click(activityTab);

    expect(await screen.findByText("No daily details available")).toBeInTheDocument();
    expect(networking.dailyActivityAggregatedCall).toHaveBeenCalledWith(
      "user",
      expect.objectContaining({ model: defaultModelData.litellm_params.model }),
    );
    vi.stubGlobal("requestIdleCallback", (callback: () => void) => {
      callback();
      return 0;
    });
    fireEvent.click(screen.getByRole("button", { name: /\d.* - .*\d/ }));
    fireEvent.click(screen.getByRole("button", { name: /Last 7 Days/i }));
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(networking.dailyActivityAggregatedCall).toHaveBeenCalledTimes(2));
    const selected = vi.mocked(networking.dailyActivityAggregatedCall).mock.calls.at(-1)![1];
    fireEvent.click(screen.getByRole("tab", { name: "Overview" }));
    fireEvent.click(activityTab);
    await waitFor(() => expect(networking.dailyActivityAggregatedCall).toHaveBeenCalledTimes(3));
    expect(networking.dailyActivityAggregatedCall).toHaveBeenLastCalledWith(
      "user",
      expect.objectContaining({
        startTime: selected.startTime,
        endTime: selected.endTime,
      }),
    );
    vi.unstubAllGlobals();
  });

  it("should render", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });
  });

  it("should display the model metadata logo in the provider details", async () => {
    const logoUrl = "https://cdn.example.com/gateway.svg";
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [{ ...defaultModelData, model_info: { ...defaultModelData.model_info, logo_url: logoUrl } }],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByRole("img", { name: "openai logo" })).toHaveAttribute("src", logoUrl);
    expect(screen.getByRole("heading", { name: "openai" })).toBeInTheDocument();
  });

  it("shows Kubernetes pods for discovery-enabled models", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            litellm_params: { ...defaultModelData.litellm_params, kubernetes_pod_discovery: true },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByTestId("kubernetes-pods-card")).toHaveTextContent("123");
  });

  it("shows Kubernetes pods for admin viewers", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            litellm_params: { ...defaultModelData.litellm_params, kubernetes_pod_discovery: true },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} userRole="Admin Viewer" isViewOnly={true} />, { wrapper });

    expect(await screen.findByTestId("kubernetes-pods-card")).toHaveTextContent("123");
  });

  it("hides Kubernetes pods for non-admin users", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            litellm_params: { ...defaultModelData.litellm_params, kubernetes_pod_discovery: true },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} userRole="Internal User" />, { wrapper });

    expect(await screen.findByText("Model Settings")).toBeInTheDocument();
    expect(screen.queryByTestId("kubernetes-pods-card")).not.toBeInTheDocument();
  });

  it("hides Kubernetes pods when discovery is disabled", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            litellm_params: { ...defaultModelData.litellm_params, kubernetes_pod_discovery: false },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByText("Model Settings")).toBeInTheDocument();
    expect(screen.queryByTestId("kubernetes-pods-card")).not.toBeInTheDocument();
  });

  it("hides Kubernetes pods when discovery is not configured", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByText("Model Settings")).toBeInTheDocument();
    expect(screen.queryByTestId("kubernetes-pods-card")).not.toBeInTheDocument();
  });

  it("should display loading state when model data is loading", () => {
    mockUseModelsInfo.mockReturnValue({
      data: null,
      isLoading: true,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    expect(screen.getByText("Loading...")).toBeInTheDocument();
  });

  it("should display not found message when model data is not available", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Model not found")).toBeInTheDocument();
    });
  });

  it("should display model name in the header", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText(/Public Model Name:/)).toBeInTheDocument();
    });
  });

  it("should display back button that calls onClose when clicked", async () => {
    const mockOnClose = vi.fn();
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} onClose={mockOnClose} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });

    const backButton = screen.getByRole("button", { name: /back to models/i });
    await user.click(backButton);

    expect(mockOnClose).toHaveBeenCalledTimes(1);
  });

  it("should display test connection button", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /test connection/i })).toBeInTheDocument();
    });
  });

  it("should test connection when test connection button is clicked", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });

    const testButton = screen.getByRole("button", { name: /test connection/i });
    await user.click(testButton);

    await waitFor(() => {
      expect(mockTestConnectionRequest).toHaveBeenCalled();
      expect(mockToast.success).toHaveBeenCalledWith("Connection test successful!");
    });
  });

  it("should pass model_info.id to disambiguate duplicate model_name deployments", async () => {
    // Regression test: when two deployments share `model_name` (e.g.
    // wildcard `openai/*` with different `api_base` values), the UI
    // must forward the clicked row's `model_info.id` to the backend.
    // Otherwise /health/test_connection silently probes deployments[0]
    // instead of the deployment the user actually selected.
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });

    const testButton = screen.getByRole("button", { name: /test connection/i });
    await user.click(testButton);

    await waitFor(() => {
      expect(mockTestConnectionRequest).toHaveBeenCalled();
    });

    const callArgs = mockTestConnectionRequest.mock.calls[0];
    // Signature: (accessToken, litellm_params, model_info, mode)
    const modelInfoArg = callArgs[2] as Record<string, unknown>;
    expect(modelInfoArg).toBeDefined();
    expect(modelInfoArg.id).toBe("123");
  });

  it("does not echo the displayed mode into the test connection request", async () => {
    // /model/info fills model_info.mode in from the cost map for display. Sending that
    // value back would pin the probe to it and skip the mode the provider requires,
    // so the page forwards only the row's id and lets the proxy resolve the mode.
    const user = userEvent.setup();
    const displayedModel = {
      ...defaultModelData,
      litellm_params: { ...defaultModelData.litellm_params, model: "bedrock_mantle/anthropic.claude-haiku-4-5" },
      model_info: { ...defaultModelData.model_info, mode: "chat", key: "anthropic.claude-haiku-4-5" },
    };
    mockUseModelsInfo.mockReturnValue({ data: { data: [displayedModel] }, isLoading: false, error: null });
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /test connection/i }));

    await waitFor(() => {
      expect(mockTestConnectionRequest).toHaveBeenCalled();
    });

    const [, , modelInfoArg, modeArg] = mockTestConnectionRequest.mock.calls[0];
    expect(modelInfoArg).toEqual({ id: "123" });
    expect(modeArg).toBeUndefined();
  });

  it("should display error notification when connection test fails", async () => {
    const user = userEvent.setup();
    mockTestConnectionRequest.mockRejectedValue(new Error("Connection failed"));

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });

    const testButton = screen.getByRole("button", { name: /test connection/i });
    await user.click(testButton);

    await waitFor(() => {
      expect(mockToast.error).toHaveBeenCalled();
    });
  });

  it("should display reuse credentials button for admin users", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /re-use credentials/i })).toBeInTheDocument();
    });
  });

  it("should disable reuse credentials button for non-admin users", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} userRole="User" />, { wrapper });
    await waitFor(() => {
      const button = screen.getByRole("button", { name: /re-use credentials/i });
      expect(button).toBeDisabled();
    });
  });

  it("should display delete model button", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /delete model/i })).toBeInTheDocument();
    });
  });

  // A proxy_admin_viewer session reads "Admin" through effectiveSessionRole, but the update
  // and delete endpoints 403 it, so the write buttons must not be offered.
  it("should disable delete and update buttons for a view-only admin session", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} isViewOnly={true} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByTestId("delete-model-button")).toBeDisabled();
    });
    expect(screen.getByTestId("update-api-key-button")).toBeDisabled();
  });

  it("should disable delete button when model is not a DB model", async () => {
    const nonDbModelData = {
      ...defaultModelData,
      model_info: {
        ...defaultModelData.model_info,
        db_model: false,
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [nonDbModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      const deleteButton = screen.getByRole("button", { name: /delete model/i });
      expect(deleteButton).toBeDisabled();
    });
  });

  it("should disable delete button when user is not admin and did not create the model", async () => {
    const nonCreatedByUserModelData = {
      ...defaultModelData,
      model_info: {
        ...defaultModelData.model_info,
        created_by: "456",
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [nonCreatedByUserModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} userRole="User" />, { wrapper });
    await waitFor(() => {
      const deleteButton = screen.getByRole("button", { name: /delete model/i });
      expect(deleteButton).toBeDisabled();
    });
  });

  it("should display overview and raw JSON tabs", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: /overview/i })).toBeInTheDocument();
      expect(screen.getByRole("tab", { name: /raw json/i })).toBeInTheDocument();
    });
  });

  it("keeps the edit form and its touched fields alive across a tab switch", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(screen.getByRole("switch", { name: "Custom pricing" }));
    const costInput = screen.getByPlaceholderText("Enter input cost") as HTMLInputElement;
    await user.clear(costInput);
    await user.type(costInput, "5");

    await user.click(screen.getByRole("tab", { name: /raw json/i }));
    await user.click(screen.getByRole("tab", { name: /overview/i }));

    expect(screen.getByPlaceholderText("Enter input cost")).toBe(costInput);
    expect(Number(costInput.value)).toBe(5);
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
    });
    expect(mockModelPatchUpdateCall.mock.calls[0][1].litellm_params.input_cost_per_token).toBeCloseTo(5 / 1_000_000);
  });

  it("should display model information in overview tab", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Provider")).toBeInTheDocument();
      expect(screen.getByText("LiteLLM Model")).toBeInTheDocument();
      expect(screen.getByText("Pricing")).toBeInTheDocument();
    });
  });

  it("shows per-second pricing with resolution tiers instead of $0.00 per 1M tokens for a video model", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            model_name: "veo-3.1-fast",
            litellm_params: { model: "vertex_ai/veo-3.1-fast-generate-001" },
            model_info: {
              ...defaultModelData.model_info,
              input_cost_per_token: 0,
              output_cost_per_token: 0,
              output_cost_per_second: 0.1,
              output_cost_per_second_1080p: 0.12,
              output_cost_per_second_4k: 0.3,
            },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByText("Output: $0.10/s")).toBeInTheDocument();
    expect(screen.getByText("Output (1080p): $0.12/s")).toBeInTheDocument();
    expect(screen.getByText("Output (4k): $0.30/s")).toBeInTheDocument();
    expect(screen.queryByText(/\$0\.00\/1M tokens/)).not.toBeInTheDocument();
  });

  it("shows the server's reason when saving the model settings is rejected", async () => {
    const rejection = new Error("A strategy router cannot route to itself");
    mockModelPatchUpdateCall.mockRejectedValueOnce(rejection);
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(mockToast.fromError).toHaveBeenCalledWith(rejection));
  });

  it("should display edit settings button when user can edit model", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });
  });

  it("should not display edit settings button when model is not a DB model", async () => {
    const nonDbModelData = {
      ...defaultModelData,
      model_info: {
        ...defaultModelData.model_info,
        db_model: false,
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [nonDbModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: /edit settings/i })).not.toBeInTheDocument();
    });
  });

  it("should enter edit mode when edit settings button is clicked", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    const editButton = screen.getByRole("button", { name: /edit settings/i });
    await user.click(editButton);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
      expect(screen.getByRole("button", { name: /cancel/i })).toBeInTheDocument();
    });
  });

  it("should display form fields in edit mode", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    const editButton = screen.getByRole("button", { name: /edit settings/i });
    await user.click(editButton);

    await waitFor(() => {
      expect(screen.getByPlaceholderText("Enter model name")).toBeInTheDocument();
      expect(screen.getByPlaceholderText("Enter LiteLLM model name")).toBeInTheDocument();
    });
  });

  it("should allow editing model name in edit mode", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    const editButton = screen.getByRole("button", { name: /edit settings/i });
    await user.click(editButton);

    const modelNameInput = await screen.findByPlaceholderText("Enter model name");
    await user.clear(modelNameInput);
    fireEvent.change(modelNameInput, { target: { value: "Updated Model Name" } });

    expect(modelNameInput).toHaveValue("Updated Model Name");
  });

  it("should cancel editing when cancel button is clicked", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    const editButton = screen.getByRole("button", { name: /edit settings/i });
    await user.click(editButton);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /cancel/i })).toBeInTheDocument();
    });

    const cancelButton = screen.getByRole("button", { name: /cancel/i });
    await user.click(cancelButton);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /save changes/i })).not.toBeInTheDocument();
    });
  });

  it("should save model changes when save button is clicked", async () => {
    const user = userEvent.setup();
    const mockOnModelUpdate = vi.fn();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} onModelUpdate={mockOnModelUpdate} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    const editButton = screen.getByRole("button", { name: /edit settings/i });
    await user.click(editButton);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    const saveButton = screen.getByRole("button", { name: /save changes/i });
    await user.click(saveButton);

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
      expect(mockToast.success).toHaveBeenCalledWith("Model settings updated successfully");
      expect(mockOnModelUpdate).toHaveBeenCalled();
    });
  });

  it.each([
    { who: "a proxy admin", props: {}, sentGroups: ["group1"] },
    { who: "a team admin", props: { userRole: "Internal User", userID: "u-team-admin" }, sentGroups: undefined },
  ])("sends a team model's access groups on save only for $who", async ({ props, sentGroups }) => {
    const user = userEvent.setup();
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            model_info: { ...defaultModelData.model_info, team_id: "team-1", access_groups: ["group1"] },
          },
        ],
      },
      isLoading: false,
      error: null,
    });
    mockUseTeams.mockReturnValue({
      data: [
        {
          team_id: "team-1",
          team_alias: "alpha",
          members_with_roles: [{ user_id: "u-team-admin", user_email: "t@test.com", role: "admin" }],
        },
      ],
      isLoading: false,
      error: null,
    } as never);
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} {...props} />, { wrapper });

    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(await screen.findByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalled());
    const sentModelInfo = mockModelPatchUpdateCall.mock.calls[0][1].model_info as Record<string, unknown>;
    expect(sentModelInfo.access_groups).toEqual(sentGroups);
  });

  it("should display tags section", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Tags")).toBeInTheDocument();
    });
  });

  it("should display LiteLLM Params section", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("LiteLLM Params")).toBeInTheDocument();
    });
  });

  it("should show existing credentials field in edit mode", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    await waitFor(() => {
      expect(screen.getByText("Existing Credentials")).toBeInTheDocument();
    });
  });

  it("should keep selector credential and ignore litellm_credential_name from LiteLLM Params json", async () => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    const litellmParamsInput = screen.getByRole("textbox", { name: "LiteLLM Params" });
    expect((litellmParamsInput as HTMLTextAreaElement).value).not.toContain("litellm_credential_name");
    await user.clear(litellmParamsInput);
    await user.paste(`{"litellm_credential_name":"from-json","timeout":42}`);

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
    });

    const updatePayload = mockModelPatchUpdateCall.mock.calls[0][1];
    expect(updatePayload.litellm_params).not.toHaveProperty("litellm_credential_name");
    expect(updatePayload.litellm_params.litellm_credential_name).not.toBe("from-json");
  });

  it("removes JSON params without losing hidden settings and keeps them absent after reload and another save", async () => {
    const storedModel = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        api_key: "sk-****secret",
        input_cost_per_token: 0.00001,
        litellm_image_enabled: true,
      },
    };
    const retained = { drop_params: false, temperature: 0, allowed_openai_params: [] };
    mockUseModelsInfo.mockReturnValue({ data: { data: [storedModel] }, isLoading: false });
    const user = userEvent.setup();
    const { unmount } = render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.change(screen.getByRole("textbox", { name: "LiteLLM Params" }), {
      target: { value: JSON.stringify(retained) },
    });
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalledOnce());

    const payload = mockModelPatchUpdateCall.mock.calls[0][1];
    expect(payload.litellm_params_to_remove).toEqual(["litellm_image_enabled"]);
    expect(payload.litellm_params).toMatchObject(retained);
    expect(payload.litellm_params).not.toHaveProperty("api_key");
    const saved = DEFAULT_ADMIN_PROPS.onModelUpdate.mock.calls[0][0];
    expect(saved.litellm_params).toMatchObject({ api_key: "sk-****secret", input_cost_per_token: 0.00001 });
    expect(saved.litellm_params).not.toHaveProperty("litellm_image_enabled");

    unmount();
    mockUseModelsInfo.mockReturnValue({ data: { data: [saved] }, isLoading: false });
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    expect(JSON.parse((screen.getByRole("textbox", { name: "LiteLLM Params" }) as HTMLTextAreaElement).value)).toEqual(
      retained,
    );
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalledTimes(2));
    expect(mockModelPatchUpdateCall.mock.calls[1][1].litellm_params).not.toHaveProperty("litellm_image_enabled");
    expect(mockModelPatchUpdateCall.mock.calls[1][1]).not.toHaveProperty("litellm_params_to_remove");
  });

  it("resets form values when the selected model changes without unmounting the detail view", async () => {
    const { rerender } = render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    fireEvent.click(await screen.findByRole("button", { name: /edit settings/i }));
    const otherModel = {
      ...defaultModelData,
      litellm_params: { model: "openai/other-model" },
      model_info: { ...defaultModelData.model_info, id: "456" },
    };
    mockUseModelsInfo.mockReturnValue({ data: { data: [otherModel] }, isLoading: false });
    rerender(<ModelInfoView {...DEFAULT_ADMIN_PROPS} modelId="456" />);
    expect(screen.getByPlaceholderText("Enter LiteLLM model name")).toHaveValue("openai/other-model");
  });

  it("should not include vector_store_ids in update payload when model has none", async () => {
    // Regression: editing a model without vector stores used to inject
    // vector_store_ids: [] into litellm_params, which then propagated to
    // inference requests and broke Anthropic calls.
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
    });

    const updatePayload = mockModelPatchUpdateCall.mock.calls[0][1];
    expect(updatePayload.litellm_params).not.toHaveProperty("vector_store_ids");
  });

  describe("PTU cost attribution gate", () => {
    const ptuModelData = {
      ...defaultModelData,
      // Zero per-token pricing is what the backend stores for a PTU deployment, since the flat
      // cost of its reserved capacity already covers the traffic that capacity serves.
      litellm_params: { ...defaultModelData.litellm_params, input_cost_per_token: 0, output_cost_per_token: 0 },
      model_info: {
        ...defaultModelData.model_info,
        team_id: "team-1",
        input_cost_per_token: 0,
        output_cost_per_token: 0,
        ptu_count: 15,
        cost_per_ptu_per_hour: 2,
        ptu_effective_from: "2026-07-01T00:00:00+00:00",
        ptu_effective_to: "2026-08-01T00:00:00+00:00",
      },
    };

    const renderWithPtuModel = () => {
      mockUseModelsInfo.mockReturnValue({ data: { data: [ptuModelData] }, isLoading: false, error: null });
      return render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    };

    it("hides the PTU fields when disabled, even for a model that already stores PTU config", async () => {
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByText("Model Settings")).toBeInTheDocument();
      });

      expect(screen.queryByText("PTU Count")).not.toBeInTheDocument();
      expect(screen.queryByText("Cost per PTU / Hour (USD)")).not.toBeInTheDocument();
      expect(screen.queryByText("PTU Effective From (UTC)")).not.toBeInTheDocument();
      expect(screen.queryByText("PTU Effective To (UTC)")).not.toBeInTheDocument();
    });

    it("shows the PTU fields when enabled", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByText("PTU Count")).toBeInTheDocument();
      });
      expect(screen.getByText("Cost per PTU / Hour (USD)")).toBeInTheDocument();
      expect(screen.getByText("PTU Effective From (UTC)")).toBeInTheDocument();
      expect(screen.getByText("PTU Effective To (UTC)")).toBeInTheDocument();
    });

    it("omits PTU fields from the save payload when disabled, so an unrelated edit cannot clear stored config", async () => {
      const user = userEvent.setup();
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /edit settings/i }));

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(mockModelPatchUpdateCall).toHaveBeenCalled();
      });

      const modelInfo = mockModelPatchUpdateCall.mock.calls[0][1].model_info;
      expect(modelInfo).not.toHaveProperty("ptu_count");
      expect(modelInfo).not.toHaveProperty("cost_per_ptu_per_hour");
      expect(modelInfo).not.toHaveProperty("ptu_effective_from");
      expect(modelInfo).not.toHaveProperty("ptu_effective_to");
    });

    it("shows a zeroed PTU price as 0.0000 rather than Not Set", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByText("Input Cost (per 1M tokens)")).toBeInTheDocument();
      });
      for (const label of ["Input Cost (per 1M tokens)", "Output Cost (per 1M tokens)"]) {
        expect(screen.getByText(label).parentElement).toHaveTextContent("0.0000");
      }
    });

    it("blocks the save once the operator types a non-zero per-token cost alongside PTU config", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      const user = userEvent.setup();
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /edit settings/i }));

      await waitFor(() => {
        expect(screen.getByPlaceholderText("Enter input cost")).toBeInTheDocument();
      });
      await user.clear(screen.getByPlaceholderText("Enter input cost"));
      fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value: "2.5" } });
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(screen.getByText(/bills by reserved capacity/i)).toBeInTheDocument();
      });
      expect(mockModelPatchUpdateCall).not.toHaveBeenCalled();
    });

    it("lets the operator put a cost-map-priced deployment on PTU without clearing the seeded rate", async () => {
      // A rate the form seeded from /model/info is the server's own, so refusing it blocked
      // every attempt to enable PTU from the dashboard.
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      const seededModel = {
        ...defaultModelData,
        model_info: { ...defaultModelData.model_info, team_id: "team-1", input_cost_per_token: 0.0000003 },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [seededModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /edit settings/i }));

      await waitFor(() => {
        expect(screen.getByPlaceholderText("e.g. 15")).toBeInTheDocument();
      });
      fireEvent.change(screen.getByPlaceholderText("e.g. 15"), { target: { value: "15" } });
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(screen.queryByText(/bills by reserved capacity/i)).not.toBeInTheDocument();
      });
    });

    const enterPtuEdit = async (user: ReturnType<typeof userEvent.setup>) => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      renderWithPtuModel();
      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByPlaceholderText("e.g. 15")).toBeInTheDocument();
    };

    const expectBlocked = async (user: ReturnType<typeof userEvent.setup>, message: RegExp) => {
      await user.click(screen.getByRole("button", { name: /save changes/i }));
      expect(await screen.findAllByText(message)).not.toHaveLength(0);
      expect(mockModelPatchUpdateCall).not.toHaveBeenCalled();
    };

    it("skips PTU validation entirely when the feature is disabled, so a half-set stored record still saves", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(false);
      const halfSetPtuModel = {
        ...ptuModelData,
        model_info: { ...ptuModelData.model_info, cost_per_ptu_per_hour: null, ptu_effective_from: null },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [halfSetPtuModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByRole("button", { name: /save changes/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalled());
      expect(screen.queryByText(/must be set together/i)).not.toBeInTheDocument();
    });

    it("blocks a PTU count above the backend ceiling", async () => {
      const user = userEvent.setup();
      await enterPtuEdit(user);

      await user.clear(screen.getByPlaceholderText("e.g. 15"));
      await user.type(screen.getByPlaceholderText("e.g. 15"), "1000001");

      await expectBlocked(user, /PTU Count must be a whole number between 1 and 1,000,000/i);
    });

    it("blocks a cost per PTU hour above the backend ceiling", async () => {
      const user = userEvent.setup();
      await enterPtuEdit(user);

      await user.clear(screen.getByPlaceholderText("e.g. 2.00"));
      await user.type(screen.getByPlaceholderText("e.g. 2.00"), "2000000");

      await expectBlocked(user, /Cost per PTU \/ Hour must be between 0 and 1,000,000/i);
    });

    it("blocks a half-set PTU count and rate pair", async () => {
      const user = userEvent.setup();
      await enterPtuEdit(user);

      await user.clear(screen.getByPlaceholderText("e.g. 2.00"));

      await expectBlocked(user, /PTU Count and Cost per PTU \/ Hour must be set together/i);
    });

    it("blocks PTU config with no effective start", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      const undatedPtuModel = {
        ...ptuModelData,
        model_info: { ...ptuModelData.model_info, ptu_effective_from: null, ptu_effective_to: null },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [undatedPtuModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByPlaceholderText("e.g. 15")).toBeInTheDocument();

      await expectBlocked(user, /PTU Effective From is required when PTU Count is set/i);
    });

    it("blocks a PTU window whose end is not after its start", async () => {
      const user = userEvent.setup();
      await enterPtuEdit(user);

      fireEvent.change(screen.getByLabelText("PTU Effective To (UTC)"), {
        target: { value: "2026-06-01T00:00:00" },
      });

      await expectBlocked(user, /PTU Effective To must be after PTU Effective From/i);
    });

    it("sends the PTU fields on save when enabled", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      const user = userEvent.setup();
      renderWithPtuModel();

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /edit settings/i }));

      await waitFor(() => {
        expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
      });
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => {
        expect(mockModelPatchUpdateCall).toHaveBeenCalled();
      });

      const modelInfo = mockModelPatchUpdateCall.mock.calls[0][1].model_info;
      expect(modelInfo.ptu_count).toBe(15);
      expect(modelInfo.cost_per_ptu_per_hour).toBe(2);
    });

    it("routes each edited PTU field into its own model_info key", async () => {
      mockUsePtuCostAttributionEnabled.mockReturnValue(true);
      const user = userEvent.setup();
      renderWithPtuModel();

      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByRole("button", { name: /save changes/i })).toBeInTheDocument();

      await user.clear(screen.getByPlaceholderText("e.g. 15"));
      await user.type(screen.getByPlaceholderText("e.g. 15"), "20");
      await user.clear(screen.getByPlaceholderText("e.g. 2.00"));
      await user.type(screen.getByPlaceholderText("e.g. 2.00"), "3.5");

      const from = screen.getByLabelText("PTU Effective From (UTC)");
      const to = screen.getByLabelText("PTU Effective To (UTC)");
      expect(from).toHaveValue("2026-07-01T00:00");
      expect(to).toHaveValue("2026-08-01T00:00");

      fireEvent.change(to, { target: { value: "2026-10-03T02:00:00" } });
      fireEvent.change(from, { target: { value: "2026-09-02T01:00:00" } });

      await user.click(screen.getByRole("button", { name: /save changes/i }));
      await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalled());

      const modelInfo = mockModelPatchUpdateCall.mock.calls[0][1].model_info;
      expect(modelInfo.ptu_count).toBe(20);
      expect(modelInfo.cost_per_ptu_per_hour).toBe(3.5);
      expect(modelInfo.ptu_effective_from).toBe("2026-09-02T01:00:00.000Z");
      expect(modelInfo.ptu_effective_to).toBe("2026-10-03T02:00:00.000Z");
    });
  });

  it.each(["{not json", "null", "[]", '"value"'])("rejects non-object params %s", async (value) => {
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    const extraParams = screen.getByRole("textbox", { name: "LiteLLM Params" });
    await user.clear(extraParams);
    await user.paste(value);

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    expect(await screen.findByText("Please enter a valid JSON object")).toBeInTheDocument();
    expect(mockModelPatchUpdateCall).not.toHaveBeenCalled();
  });

  it("should not include input_cost_per_token or output_cost_per_token in update payload when user does not touch cost fields", async () => {
    // Regression: editing a model without touching cost fields used to inject
    // input_cost_per_token: 0 and output_cost_per_token: 0 into litellm_params,
    // overriding the built-in pricing table from model_prices_and_context_window.json.
    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
    });

    const updatePayload = mockModelPatchUpdateCall.mock.calls[0][1];
    expect(updatePayload.litellm_params).not.toHaveProperty("input_cost_per_token");
    expect(updatePayload.litellm_params).not.toHaveProperty("output_cost_per_token");
  });

  it("never re-sends a masked secret on save (regression: masked auth value must not overwrite the real secret)", async () => {
    // /model/info redacts secrets by masking (e.g. "azur****BBCC"), not removing them.
    // A plain save re-PATCHes the whole litellm_params blob; if the masked value were
    // sent, the backend would encrypt the asterisks over the real azure_ad_token and
    // silently destroy the credential. The edit form must strip masked values entirely.
    const maskedSecret = "azur********************************************BBCC";
    const maskedModelData = {
      ...defaultModelData,
      litellm_params: {
        model: "azure/gpt-4o",
        api_base: "https://example-az.openai.azure.com",
        custom_llm_provider: "azure",
        azure_ad_token: maskedSecret,
      },
    };
    mockUseModelsInfo.mockReturnValue({
      data: { data: [maskedModelData] },
      isLoading: false,
      error: null,
    });

    const user = userEvent.setup();
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit settings/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /edit settings/i }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
    });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => {
      expect(mockModelPatchUpdateCall).toHaveBeenCalled();
    });

    const updatePayload = mockModelPatchUpdateCall.mock.calls[0][1];
    expect(updatePayload.litellm_params.azure_ad_token).not.toBe(maskedSecret);
    // No masked value may appear anywhere in the outbound params.
    expect(JSON.stringify(updatePayload.litellm_params)).not.toContain("**");
  });

  it("should display health check model field for wildcard models", async () => {
    const wildcardModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "openai/gpt-4*",
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [wildcardModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Health Check Model")).toBeInTheDocument();
    });
  });

  it("should not display health check model field for non-wildcard models", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
      expect(screen.queryByText("Health Check Model")).not.toBeInTheDocument();
    });
  });

  it("should display edit auto router button for auto router models", async () => {
    const autoRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        auto_router_config: {},
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [autoRouterModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /edit auto router/i })).toBeInTheDocument();
    });
  });

  it("does not offer Test Connection for semantic auto router models (no tier-based test exists yet)", async () => {
    const semanticAutoRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        auto_router_config: {},
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [semanticAutoRouterModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Model Settings")).toBeInTheDocument();
    });
    expect(screen.queryByTestId("test-connection-button")).not.toBeInTheDocument();
  });

  it("tests each complexity tier's model group instead of sending the router pseudo-model to /health/test_connection (regression: raw test previously threw 'Unmapped LLM provider... model=complexity_router')", async () => {
    const complexityRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "auto_router/complexity_router",
        complexity_router_config: {
          tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o"], COMPLEX: [], REASONING: [] },
        },
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [complexityRouterModelData],
      },
      isLoading: false,
      error: null,
    });
    mockTestModelGroupConnection.mockResolvedValue({ status: "success" });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const testConnectionButton = await screen.findByTestId("test-connection-button");
    await userEvent.click(testConnectionButton);

    await waitFor(() => {
      expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o-mini", "chat");
    });
    expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o", "chat");
    expect(mockTestConnectionRequest).not.toHaveBeenCalled();
  });

  it("also tests the configured default model when an unconfigured tier would fall back to it in production", async () => {
    const complexityRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "auto_router/complexity_router",
        complexity_router_config: {
          tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
        },
        complexity_router_default_model: "gpt-4o",
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [complexityRouterModelData],
      },
      isLoading: false,
      error: null,
    });
    mockTestModelGroupConnection.mockResolvedValue({ status: "success" });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const testConnectionButton = await screen.findByTestId("test-connection-button");
    await userEvent.click(testConnectionButton);

    await waitFor(() => {
      expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o-mini", "chat");
    });
    expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o", "chat");
  });

  it("does not duplicate the default model as a test target when it is already covered by a configured tier", async () => {
    const complexityRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "auto_router/complexity_router",
        complexity_router_config: {
          tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: ["gpt-4o"], COMPLEX: [], REASONING: [] },
        },
        complexity_router_default_model: "gpt-4o",
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [complexityRouterModelData],
      },
      isLoading: false,
      error: null,
    });
    mockTestModelGroupConnection.mockResolvedValue({ status: "success" });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const testConnectionButton = await screen.findByTestId("test-connection-button");
    await userEvent.click(testConnectionButton);

    await waitFor(() => {
      expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o", "chat");
    });
    expect(mockTestModelGroupConnection).toHaveBeenCalledTimes(2);
  });

  it("warns instead of erroring when no complexity tiers are configured to test", async () => {
    const complexityRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "auto_router/complexity_router",
        complexity_router_config: {
          tiers: { SIMPLE: [], MEDIUM: [], COMPLEX: [], REASONING: [] },
        },
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [complexityRouterModelData],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const testConnectionButton = await screen.findByTestId("test-connection-button");
    await userEvent.click(testConnectionButton);

    await waitFor(() => {
      expect(mockToast.warning).toHaveBeenCalledWith(
        "No complexity tiers are configured yet, so there is nothing to test.",
      );
    });
    expect(mockTestModelGroupConnection).not.toHaveBeenCalled();
  });

  // Bugbot finding on #36615: complexity_router_config.default_model is a UI-only bookkeeping
  // marker — init_complexity_router_deployment (litellm/router.py) never reads it, falling back
  // to tier-derivation instead when litellm_params.complexity_router_default_model is absent.
  // Probing the blob field here would test a model the running router never calls.
  it("ignores an unused config blob pin when litellm_params has no default, matching the backend's own tier-derivation fallback", async () => {
    const complexityRouterModelData = {
      ...defaultModelData,
      litellm_params: {
        ...defaultModelData.litellm_params,
        model: "auto_router/complexity_router",
        complexity_router_config: {
          tiers: { SIMPLE: ["gpt-4o-mini"], MEDIUM: [], COMPLEX: [], REASONING: [] },
          default_model: "unused-blob-pin",
        },
        // no complexity_router_default_model
      },
    };

    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [complexityRouterModelData],
      },
      isLoading: false,
      error: null,
    });
    mockTestModelGroupConnection.mockResolvedValue({ status: "success" });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    const testConnectionButton = await screen.findByTestId("test-connection-button");
    await userEvent.click(testConnectionButton);

    await waitFor(() => {
      expect(mockTestModelGroupConnection).toHaveBeenCalledWith("test-token", "gpt-4o-mini", "chat");
    });
    expect(mockTestModelGroupConnection).not.toHaveBeenCalledWith("test-token", "unused-blob-pin", "chat");
    expect(mockTestModelGroupConnection).toHaveBeenCalledTimes(1);
  });

  it("should display model access groups field", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Model Access Groups")).toBeInTheDocument();
    });
  });

  it("should display guardrails field", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText("Guardrails")).toBeInTheDocument();
    });
  });

  it("should display pricing information", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText(/Input:/)).toBeInTheDocument();
      expect(screen.getByText(/Output:/)).toBeInTheDocument();
    });
  });

  it("should display created at and created by information", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
    await waitFor(() => {
      expect(screen.getByText(/Created At/)).toBeInTheDocument();
      expect(screen.getByText(/Created By/)).toBeInTheDocument();
    });
  });

  it("shows the creator alias as a link to the user page", async () => {
    vi.mocked(useUserLookup).mockReturnValue({
      data: { user_alias: "Alice", user_email: "alice@example.com" },
    } as ReturnType<typeof useUserLookup>);
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    expect(await screen.findByRole("link", { name: "Alice" })).toHaveAttribute(
      "href",
      expect.stringContaining("/users?user=123"),
    );
  });

  describe("team alias", () => {
    const teamModel = {
      ...defaultModelData,
      model_info: { ...defaultModelData.model_info, team_id: "team-1" },
    };

    beforeEach(() => {
      mockUseModelsInfo.mockReturnValue({ data: { data: [teamModel] }, isLoading: false, error: null });
    });

    const readRawJson = async (user: ReturnType<typeof userEvent.setup>) => {
      await user.click(await screen.findByRole("tab", { name: /raw json/i }));
      const pre = await screen.findByText(/"model_name": "GPT-4"/, { selector: "pre" });
      return JSON.parse(pre.textContent ?? "");
    };

    it("shows the team alias next to the team id and adds team_alias to the raw JSON", async () => {
      mockUseTeams.mockReturnValue({
        data: [
          { team_id: "team-0", team_alias: "other" },
          { team_id: "team-1", team_alias: "alpha" },
        ],
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByText("alpha (team-1)")).toBeInTheDocument();

      const raw = await readRawJson(user);
      expect(raw.model_info).toMatchObject({ team_id: "team-1", team_alias: "alpha" });
      const keys = Object.keys(raw.model_info);
      expect(keys.indexOf("team_alias")).toBe(keys.indexOf("team_id") + 1);
    });

    it("falls back to the bare team id when the team is not in the caller's team list", async () => {
      mockUseTeams.mockReturnValue({
        data: [{ team_id: "team-0", team_alias: "other" }],
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByText("team-1")).toBeInTheDocument();

      const raw = await readRawJson(user);
      expect(raw.model_info.team_id).toBe("team-1");
      expect(raw.model_info).not.toHaveProperty("team_alias");
    });

    it("shows Not Set and no team_alias for a model without a team", async () => {
      mockUseModelsInfo.mockReturnValue({ data: { data: [defaultModelData] }, isLoading: false, error: null });
      mockUseTeams.mockReturnValue({
        data: [{ team_id: "team-1", team_alias: "alpha" }],
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByText("Team")).toBeInTheDocument();
      expect(screen.queryByText(/alpha/)).not.toBeInTheDocument();

      const raw = await readRawJson(user);
      expect(raw.model_info).not.toHaveProperty("team_alias");
    });
  });

  it("renders the provider card logo from the bundled provider map", async () => {
    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    const logo = await screen.findByAltText("openai logo");
    expect(logo).toHaveAttribute("src", expect.stringContaining("openai_small"));
  });

  it("renders a letter avatar instead of an img for an unknown provider slug", async () => {
    mockUseModelsInfo.mockReturnValue({
      data: {
        data: [
          {
            ...defaultModelData,
            litellm_params: {
              ...defaultModelData.litellm_params,
              custom_llm_provider: "zzz-internal",
            },
          },
        ],
      },
      isLoading: false,
      error: null,
    });

    render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

    await waitFor(() => {
      expect(screen.getAllByText("zzz-internal").length).toBeGreaterThan(0);
    });
    expect(screen.queryByAltText("zzz-internal logo")).not.toBeInTheDocument();
    expect(screen.getByText("z")).toBeInTheDocument();
  });

  // EditAutoRouterModal only speaks complexity and semantic. Offering it for an adaptive or
  // quality router lets a save write auto_router_config onto a row that stores its settings
  // elsewhere. These rows stay reachable from Health Status and direct ?model= links even
  // though the Models table now excludes auto-routers, so the button itself has to be gated.
  describe("Edit Auto Router affordance", () => {
    const withRouter = (litellmParams: Record<string, unknown>) => {
      mockUseModelsInfo.mockReturnValue({
        data: { data: [{ ...defaultModelData, litellm_params: { ...litellmParams } }] },
        isLoading: false,
        error: null,
      });
    };

    it.each([
      ["auto_router/adaptive_router", "adaptive"],
      ["auto_router/quality_router", "quality"],
    ])("is absent for a %s router", async (model) => {
      withRouter({ model });
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByText("GPT-4")).toBeInTheDocument();
      expect(screen.queryByRole("button", { name: /edit auto router/i })).not.toBeInTheDocument();
    });

    it("is present for a complexity router, which the modal does understand", async () => {
      withRouter({ model: "auto_router/complexity_router", complexity_router_config: { tiers: {} } });
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByRole("button", { name: /edit auto router/i })).toBeInTheDocument();
    });
  });

  // An auto router has no upstream credential, so the credential actions are meaningless for
  // every strategy, and the destructive action should name what it actually removes.
  describe("auto-router header actions", () => {
    const withParams = (litellmParams: Record<string, unknown>) => {
      mockUseModelsInfo.mockReturnValue({
        data: { data: [{ ...defaultModelData, litellm_params: { ...litellmParams } }] },
        isLoading: false,
        error: null,
      });
    };

    it.each([
      ["auto_router/complexity_router"],
      ["auto_router/adaptive_router"],
      ["auto_router/quality_router"],
      ["auto_router/my-semantic"],
    ])("hides the credential actions and renames delete for %s", async (model) => {
      withParams({ model });
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByTestId("delete-model-button")).toHaveTextContent("Delete Auto-Router");
      expect(screen.queryByTestId("update-api-key-button")).not.toBeInTheDocument();
      expect(screen.queryByTestId("reuse-credentials-button")).not.toBeInTheDocument();
    });

    it("keeps both credential actions and the Delete Model label for an ordinary model", async () => {
      withParams({ model: "gpt-4", api_base: "https://api.openai.com/v1" });
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByTestId("delete-model-button")).toHaveTextContent("Delete Model");
      expect(screen.getByTestId("update-api-key-button")).toBeInTheDocument();
      expect(screen.getByTestId("reuse-credentials-button")).toBeInTheDocument();
    });

    it("names the attached credential by its display name in the re-use dialog", async () => {
      mockCredentialListCall.mockResolvedValue({
        credentials: [
          {
            credential_name: "selected-credential",
            display_name: "Selected Label",
            credential_values: {},
            credential_info: {},
          },
        ],
      } as never);
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      await user.click(await screen.findByTestId("reuse-credentials-button"));

      const dialog = await screen.findByRole("dialog", { name: "Using Existing Credential" });
      await vi.waitFor(() => expect(dialog).toHaveTextContent("Selected Label"));
      expect(dialog).toHaveTextContent("selected-credential");
    });

    it.each([["auto_router/adaptive_router"], ["auto_router/quality_router"]])(
      "offers no Test Connection for %s, whose targets it cannot build",
      async (model) => {
        withParams({ model });
        render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

        await screen.findByTestId("delete-model-button");
        expect(screen.queryByTestId("test-connection-button")).not.toBeInTheDocument();
      },
    );

    it("keeps Test Connection for a complexity router", async () => {
      withParams({ model: "auto_router/complexity_router", complexity_router_config: { tiers: {} } });
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

      expect(await screen.findByTestId("test-connection-button")).toBeInTheDocument();
    });
  });

  describe("payload parity pins", () => {
    const enterEditMode = async (user: ReturnType<typeof userEvent.setup>) => {
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });
      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /edit settings/i }));
      expect(await screen.findByRole("button", { name: /save changes/i })).toBeInTheDocument();
      const customPricing = screen.getByRole("switch", { name: "Custom pricing" });
      if (customPricing.getAttribute("aria-checked") !== "true") await user.click(customPricing);
    };

    const openSelect = async (user: ReturnType<typeof userEvent.setup>, triggerText: string) => {
      await user.click(await screen.findByText(triggerText));
      await screen.findByRole("combobox", { expanded: true });
    };

    const openCredentialSelect = async (user: ReturnType<typeof userEvent.setup>, triggerText?: string) => {
      const trigger = screen
        .getAllByRole("combobox")
        .filter((element) => element.getAttribute("placeholder") === "Select or search for existing credentials")
        .find((element) => triggerText === undefined || (element as HTMLInputElement).value.includes(triggerText));
      if (trigger === undefined) {
        throw new Error(`Could not find credential selector${triggerText ? ` with ${triggerText}` : ""}`);
      }
      await user.click(trigger);
      await screen.findByRole("option", { name: "None" });
    };

    const save = async (user: ReturnType<typeof userEvent.setup>) => {
      await user.click(screen.getByRole("button", { name: /save changes/i }));
      await waitFor(() => expect(mockModelPatchUpdateCall).toHaveBeenCalled());
      return mockModelPatchUpdateCall.mock.calls[0][1] as {
        model_name: string;
        litellm_params: Record<string, unknown>;
        model_info: Record<string, unknown>;
      };
    };

    it("sends the whole edit payload for an untouched save", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      const payload = await save(user);

      expect(payload).toEqual({
        model_name: "GPT-4",
        litellm_params: {
          model: "gpt-4",
          api_base: "https://api.openai.com/v1",
          custom_llm_provider: "openai",
          tags: [],
          guardrails: [],
        },
        model_info: {
          id: "123",
          created_by: "123",
          created_at: "2024-01-01T00:00:00Z",
          db_model: true,
          input_cost_per_token: 0.00003,
          output_cost_per_token: 0.00006,
          access_groups: [],
        },
      });
    });

    it("omits health_check_model for a model that is not a wildcard, whose field never renders", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      const payload = await save(user);

      expect(payload.model_info).not.toHaveProperty("health_check_model");
    });

    it("routes each edited field into its own payload key", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await user.clear(screen.getByPlaceholderText("Enter model name"));
      await user.type(screen.getByPlaceholderText("Enter model name"), "renamed-model");
      await user.clear(screen.getByPlaceholderText("Enter LiteLLM model name"));
      await user.type(screen.getByPlaceholderText("Enter LiteLLM model name"), "gpt-4o");
      await user.clear(screen.getByPlaceholderText("Enter API base"));
      await user.type(screen.getByPlaceholderText("Enter API base"), "https://example.test/v1");
      await user.clear(screen.getByPlaceholderText("Enter custom LLM provider"));
      await user.type(screen.getByPlaceholderText("Enter custom LLM provider"), "azure");
      await user.type(screen.getByPlaceholderText("Enter organization"), "org-9");
      await user.type(screen.getByPlaceholderText("Enter TPM"), "111");
      await user.type(screen.getByPlaceholderText("Enter RPM"), "222");
      await user.type(screen.getByPlaceholderText("Enter max retries"), "4");
      await user.type(screen.getByPlaceholderText("Enter timeout"), "33");
      await user.type(screen.getByPlaceholderText("Enter stream timeout"), "44");
      fireEvent.change(screen.getByPlaceholderText("Enter upstream keep-alive timeout"), { target: { value: "5" } });

      const payload = await save(user);

      expect(payload.model_name).toBe("renamed-model");
      const expectedLitellmParams = {
        model: "gpt-4o",
        api_base: "https://example.test/v1",
        custom_llm_provider: "azure",
        organization: "org-9",
        tpm: "111",
        rpm: "222",
        max_retries: "4",
        timeout: "33",
        stream_timeout: "44",
        keepalive_timeout: "5",
      };
      expect(payload.litellm_params).toMatchObject(expectedLitellmParams);
    });

    it("routes each edited pricing field into its own payload key", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await user.clear(screen.getByPlaceholderText("Enter output cost"));
      await user.type(screen.getByPlaceholderText("Enter output cost"), "12");
      const [cacheRead, cacheWrite] = screen.getAllByPlaceholderText("Defaults to Input Cost if blank");
      await user.type(cacheRead, "5");
      await user.type(cacheWrite, "9");
      await user.type(
        screen.getByPlaceholderText(
          "Defaults to the cost map 1 hour rate, else derived from Input Cost and Cache Write Cost",
        ),
        "15",
      );

      const payload = await save(user);

      const expectedPricing = {
        output_cost_per_token: 0.000012,
        cache_read_input_token_cost: 0.000005,
        cache_creation_input_token_cost: 0.000009,
        cache_creation_input_token_cost_above_1hr: 0.000015,
      };
      expect(payload.litellm_params).toMatchObject(expectedPricing);
    });

    describe("1 hour cache write tier", () => {
      const withCacheWriteTiers = {
        ...defaultModelData,
        litellm_params: {
          ...defaultModelData.litellm_params,
          cache_creation_input_token_cost: 0.00000375,
          cache_creation_input_token_cost_above_1hr: 0.000006,
        },
      };

      beforeEach(() => {
        mockUseModelsInfo.mockReturnValue({ data: { data: [withCacheWriteTiers] }, isLoading: false, error: null });
      });

      it("shows both configured cache write rates per million tokens", async () => {
        render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} />, { wrapper });

        expect(await screen.findByText("Cache Write Cost (1 hour, per 1M tokens)")).toBeInTheDocument();
        expect(screen.getByText("3.7500")).toBeInTheDocument();
        expect(screen.getByText("6.0000")).toBeInTheDocument();
      });

      it("clearing the 1 hour rate sends an explicit null and keeps the 5 minute rate", async () => {
        const user = userEvent.setup();
        await enterEditMode(user);

        const oneHour = screen.getByPlaceholderText(
          "Defaults to the cost map 1 hour rate, else derived from Input Cost and Cache Write Cost",
        );
        expect(oneHour).toHaveValue(6);
        await user.clear(oneHour);

        const payload = await save(user);

        expect(payload.litellm_params.cache_creation_input_token_cost_above_1hr).toBeNull();
        expect(payload.litellm_params).not.toHaveProperty("cache_creation_input_token_cost");
        expect(DEFAULT_ADMIN_PROPS.onModelUpdate.mock.calls[0][0].litellm_params.cache_creation_input_token_cost).toBe(
          0.00000375,
        );
      });
    });

    const addTag = async (user: ReturnType<typeof userEvent.setup>, placeholder: string, tag: string) => {
      const input = screen.getByPlaceholderText(placeholder);
      await user.type(input, tag);
      await user.keyboard("{Enter}");
    };

    it("routes each typed collection field into its own payload key", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await addTag(user, "Select existing groups or type to create new ones", "beta-testers");
      await addTag(user, "Select existing guardrails or type to create new ones", "content_filter");
      await addTag(user, "Select existing tags or type to create new ones", "production_tag");

      const payload = await save(user);

      expect(payload.model_info.access_groups).toEqual(["beta-testers"]);
      expect(payload.litellm_params.guardrails).toEqual(["content_filter"]);
      expect(payload.litellm_params.tags).toEqual(["production_tag"]);
    });

    it("saves a price typed into the Model Info box without the keys that mark a /model/info response", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      fireEvent.change(screen.getByRole("textbox", { name: "Model Info" }), {
        target: {
          value: JSON.stringify({
            id: "123",
            key: "gpt-4",
            pricing_overrides: [],
            output_cost_per_token: 0.000026,
          }),
        },
      });
      const payload = await save(user);

      expect(payload.model_info).toMatchObject({ id: "123", output_cost_per_token: 0.000026 });
      expect(payload.model_info).not.toHaveProperty("key");
      expect(payload.model_info).not.toHaveProperty("pricing_overrides");
    });

    it("saves a price typed in the Model Info box together with one set in the pricing boxes", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value: "9" } });
      fireEvent.change(screen.getByRole("textbox", { name: "Model Info" }), {
        target: { value: JSON.stringify({ id: "123", output_cost_per_token: 0.000026 }) },
      });
      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token).toBeCloseTo(0.000009);
      expect(payload.model_info.output_cost_per_token).toBe(0.000026);
      expect(payload.litellm_params).not.toHaveProperty("output_cost_per_token");
    });

    it("removes a custom price from the LiteLLM params when it is deleted from the Model Info box", async () => {
      const customPriced = {
        ...defaultModelData,
        litellm_params: { ...defaultModelData.litellm_params, output_cost_per_token: 0.00003 },
        model_info: {
          ...defaultModelData.model_info,
          output_cost_per_token: 0.00003,
          pricing_overrides: ["output_cost_per_token"],
        },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [customPriced] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);

      fireEvent.change(screen.getByRole("textbox", { name: "Model Info" }), {
        target: { value: JSON.stringify({ id: "123" }) },
      });
      const payload = await save(user);

      expect(payload.litellm_params_to_remove).toContain("output_cost_per_token");
      expect(payload.litellm_params).not.toHaveProperty("output_cost_per_token");
      expect(payload.model_info).not.toHaveProperty("output_cost_per_token");
    });

    it("removes the custom prices and sends none when Custom pricing is turned off", async () => {
      const customPriced = {
        ...defaultModelData,
        litellm_params: {
          ...defaultModelData.litellm_params,
          input_cost_per_token: 0.000004,
          output_cost_per_token_above_272k_tokens: 0.00003,
        },
        model_info: {
          ...defaultModelData.model_info,
          pricing_overrides: ["input_cost_per_token", "output_cost_per_token_above_272k_tokens"],
        },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [customPriced] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);
      fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value: "9" } });

      await user.click(screen.getByRole("switch", { name: "Custom pricing" }));
      expect(screen.queryByPlaceholderText("Enter input cost")).not.toBeInTheDocument();
      const payload = await save(user);

      expect([...payload.litellm_params_to_remove].sort()).toEqual([
        "input_cost_per_token",
        "output_cost_per_token_above_272k_tokens",
      ]);
      expect(payload.litellm_params).not.toHaveProperty("input_cost_per_token");
      expect(payload.litellm_params).not.toHaveProperty("output_cost_per_token_above_272k_tokens");
    });

    it("saves with Custom pricing turned off even when a hidden price box held a negative value", async () => {
      const customPriced = {
        ...defaultModelData,
        litellm_params: { ...defaultModelData.litellm_params, input_cost_per_token: 0.000004 },
        model_info: { ...defaultModelData.model_info, pricing_overrides: ["input_cost_per_token"] },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [customPriced] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);
      fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value: "-1" } });
      await user.click(screen.getByRole("switch", { name: "Custom pricing" }));
      const payload = await save(user);

      expect(payload.litellm_params_to_remove).toEqual(["input_cost_per_token"]);
    });

    it("saves an edited long context price under its own LiteLLM param", async () => {
      const tiered = {
        ...defaultModelData,
        model_info: {
          ...defaultModelData.model_info,
          input_cost_per_token_above_272k_tokens: 0.000005,
          output_cost_per_token_above_272k_tokens: 0.0000225,
        },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [tiered] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);
      fireEvent.change(screen.getByLabelText("Input Cost above 272k tokens (per 1M tokens)"), {
        target: { value: "6" },
      });

      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token_above_272k_tokens).toBe(6 / 1_000_000);
      expect(payload.litellm_params).not.toHaveProperty("output_cost_per_token_above_272k_tokens");
    });

    it("sends the team picked in the Team ID selector", async () => {
      mockUseTeams.mockReturnValue({
        data: [
          { team_id: "team-1", team_alias: "alpha" },
          { team_id: "team-2", team_alias: "beta" },
        ],
        isLoading: false,
        error: null,
      });
      const teamModel = {
        ...defaultModelData,
        model_info: { ...defaultModelData.model_info, team_id: "team-1" },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [teamModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);

      await openSelect(user, "alpha (team-1)");
      await user.click(await screen.findByText("beta (team-2)"));

      const payload = await save(user);

      expect(payload.model_info.team_id).toBe("team-2");
    });

    it("shows the picked team in read mode right after saving", async () => {
      mockUseTeams.mockReturnValue({
        data: [
          { team_id: "team-1", team_alias: "alpha" },
          { team_id: "team-2", team_alias: "beta" },
        ],
        isLoading: false,
        error: null,
      });
      const teamModel = {
        ...defaultModelData,
        model_info: { ...defaultModelData.model_info, team_id: "team-1" },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [teamModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);

      await openSelect(user, "alpha (team-1)");
      await user.click(await screen.findByText("beta (team-2)"));
      await save(user);

      expect(await screen.findByRole("button", { name: /edit settings/i })).toBeInTheDocument();
      expect(screen.getByText("beta (team-2)")).toBeInTheDocument();
      expect(screen.queryByText("alpha (team-1)")).not.toBeInTheDocument();
    });

    it("shows the Team ID placeholder for a model with no team", async () => {
      mockUseTeams.mockReturnValue({
        data: [{ team_id: "team-1", team_alias: "alpha" }],
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      await enterEditMode(user);

      expect(screen.getByText("Select a team")).toBeInTheDocument();
    });

    it.each(["Internal User", "Org Admin"])("only offers a %s the teams they administer", async (userRole) => {
      mockUseTeams.mockReturnValue({
        data: [
          { team_id: "team-1", team_alias: "alpha", members_with_roles: [{ user_id: "123", role: "admin" }] },
          { team_id: "team-2", team_alias: "beta", members_with_roles: [{ user_id: "123", role: "user" }] },
          { team_id: "team-3", team_alias: "gamma", members_with_roles: [{ user_id: "123", role: "admin" }] },
        ],
        isLoading: false,
        error: null,
      });
      const teamModel = {
        ...defaultModelData,
        model_info: { ...defaultModelData.model_info, team_id: "team-1" },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [teamModel] }, isLoading: false, error: null });
      const user = userEvent.setup();
      render(<ModelInfoView {...DEFAULT_ADMIN_PROPS} userRole={userRole} />, { wrapper });
      await user.click(await screen.findByRole("button", { name: /edit settings/i }));

      await user.click(await screen.findByText("alpha (team-1)"));

      expect(await screen.findByRole("option", { name: "gamma (team-3)" })).toBeInTheDocument();
      expect(screen.queryByRole("option", { name: "beta (team-2)" })).not.toBeInTheDocument();
    });

    it("sends the edited LiteLLM extra params", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      const extraParams = screen.getByRole("textbox", { name: "LiteLLM Params" });
      await user.clear(extraParams);
      await user.paste('{"drop_params":true}');

      const payload = await save(user);

      expect(payload.litellm_params.drop_params).toBe(true);
    });

    it("sends the credential picked in the selector", async () => {
      mockCredentialListCall.mockResolvedValue({
        credentials: [
          { credential_name: "selected-credential", credential_values: {}, credential_info: {} },
          { credential_name: "other-credential", credential_values: {}, credential_info: {} },
        ],
      } as never);
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "other-credential" }));

      const payload = await save(user);

      expect(payload.litellm_params.litellm_credential_name).toBe("other-credential");
    });

    it("sends explicit null when None is picked for a model with a stored credential", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "None" }));

      const payload = await save(user);

      expect(payload.litellm_params.litellm_credential_name).toBeNull();
      expect("litellm_credential_name" in payload.litellm_params).toBe(true);
    });

    it("omits the credential when it is cleared and then restored before saving", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "None" }));
      await openCredentialSelect(user);
      await user.click(await screen.findByRole("option", { name: "selected-credential" }));

      const payload = await save(user);

      expect(payload.litellm_params).not.toHaveProperty("litellm_credential_name");
    });

    it("omits the credential when None is picked for a model that never had one", async () => {
      const { litellm_credential_name: _storedCredential, ...litellmParamsWithoutCredential } =
        defaultModelData.litellm_params;
      const modelWithoutCredential = {
        ...defaultModelData,
        litellm_params: litellmParamsWithoutCredential,
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [modelWithoutCredential] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user);
      await user.click(await screen.findByRole("option", { name: "None" }));

      const payload = await save(user);

      expect(payload.litellm_params).not.toHaveProperty("litellm_credential_name");
      expect(payload.litellm_params.litellm_credential_name).not.toBe("");
    });

    it("restores the stored credential in the selector after cancel", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "None" }));
      await user.click(screen.getByRole("button", { name: /cancel/i }));
      await user.click(await screen.findByRole("button", { name: /edit settings/i }));

      const credentialTrigger = screen
        .getAllByRole("combobox")
        .find((element) => element.getAttribute("placeholder") === "Select or search for existing credentials");
      expect(credentialTrigger).toHaveValue("selected-credential");
    });

    it("shows Manual in read mode after saving None", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "None" }));
      await save(user);

      expect(await screen.findByText("Manual")).toBeInTheDocument();
      expect(screen.queryByText("selected-credential")).not.toBeInTheDocument();
    });

    it("keeps showing the stored credential in read mode after an untouched save", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      await save(user);

      expect(await screen.findByText("selected-credential")).toBeInTheDocument();
    });

    it("keeps the form open and surfaces the error when the backend rejects the detach", async () => {
      mockModelPatchUpdateCall.mockRejectedValueOnce(new Error("403 Only a proxy admin can detach"));
      const user = userEvent.setup();
      await enterEditMode(user);

      await openCredentialSelect(user, "selected-credential");
      await user.click(await screen.findByRole("option", { name: "None" }));
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      await waitFor(() => expect(mockToast.fromError).toHaveBeenCalled());
      expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
      expect(mockToast.success).not.toHaveBeenCalledWith("Model settings updated successfully");
    });

    it("sends the vector stores picked in the knowledge base selector", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await user.click(screen.getByPlaceholderText("Select knowledge bases (optional)"));
      await user.click(await screen.findByText("Beta (vs-beta)"));
      await user.keyboard("{Escape}");

      const payload = await save(user);

      expect(payload.litellm_params.vector_store_ids).toEqual(["vs-beta"]);
    });

    it("sends the health check model picked for a wildcard deployment", async () => {
      const wildcard = {
        ...defaultModelData,
        litellm_params: { ...defaultModelData.litellm_params, model: "openai/gpt-4*" },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [wildcard] }, isLoading: false, error: null });
      mockUseModelHub.mockReturnValue({
        data: { data: [{ model_group: "openai/gpt-4o", providers: ["openai"] }] },
        isLoading: false,
        error: null,
      });
      const user = userEvent.setup();
      await enterEditMode(user);

      await openSelect(user, "Select existing health check model");
      await user.click(await screen.findByText("openai/gpt-4o"));

      const payload = await save(user);

      expect(payload.model_info.health_check_model).toBe("openai/gpt-4o");
    });

    it("keeps a pricing field in the payload after the operator types a value and restores the original", async () => {
      // antd marks a field touched on change and never clears it, so retyping the seeded value
      // still ships the key. RHF's dirtyFields resets on a value returning to its default, which
      // would silently drop input_cost_per_token here.
      const user = userEvent.setup();
      await enterEditMode(user);

      const inputCost = screen.getByPlaceholderText("Enter input cost") as HTMLInputElement;
      const seeded = inputCost.value;
      expect(seeded).toBe("30");

      await user.clear(inputCost);
      await user.type(inputCost, "7");
      await user.clear(inputCost);
      await user.type(inputCost, seeded);

      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token).toBe(0.00003);
      expect(payload.litellm_params.cache_read_input_token_cost).toBe(0.00003);
    });

    it("clears a pricing override with an explicit null once the field is emptied", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);

      await user.clear(screen.getByPlaceholderText("Enter input cost"));
      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token).toBeNull();
      expect(payload.litellm_params).not.toHaveProperty("cache_read_input_token_cost");
    });

    describe("cache control injection points", () => {
      const withCachePoints = (points: unknown) => {
        const data = {
          ...defaultModelData,
          litellm_params: { ...defaultModelData.litellm_params, cache_control_injection_points: points },
        };
        mockUseModelsInfo.mockReturnValue({ data: { data: [data] }, isLoading: false, error: null });
      };

      it("omits the key when the deployment has none and the operator leaves the toggle alone", async () => {
        const user = userEvent.setup();
        await enterEditMode(user);
        const payload = await save(user);

        expect(payload.litellm_params).not.toHaveProperty("cache_control_injection_points");
      });

      it("hides the injection point rows until the toggle is on", async () => {
        const user = userEvent.setup();
        await enterEditMode(user);

        expect(screen.queryByRole("button", { name: /add injection point/i })).not.toBeInTheDocument();

        await user.click(screen.getByRole("switch", { name: /cache control/i }));

        expect(await screen.findByRole("button", { name: /add injection point/i })).toBeInTheDocument();
      });

      it("round-trips the stored injection points on an untouched save", async () => {
        withCachePoints([{ location: "message", role: "user" }]);
        const user = userEvent.setup();
        await enterEditMode(user);
        const payload = await save(user);

        expect(payload.litellm_params.cache_control_injection_points).toEqual([{ location: "message", role: "user" }]);
      });

      it("sends an explicit null when the operator turns the toggle off so the backend clears the stored points", async () => {
        withCachePoints([{ location: "message", role: "user" }]);
        const user = userEvent.setup();
        await enterEditMode(user);

        await user.click(screen.getByRole("switch", { name: /cache control/i }));
        const payload = await save(user);

        expect(payload.litellm_params.cache_control_injection_points).toBeNull();
      });

      it("adds a typed index as a string, matching what the deployment already stores", async () => {
        withCachePoints([{ location: "message" }]);
        const user = userEvent.setup();
        await enterEditMode(user);

        await user.type(screen.getByPlaceholderText("Optional"), "2");
        const payload = await save(user);

        expect(payload.litellm_params.cache_control_injection_points).toEqual([{ location: "message", index: "2" }]);
      });
    });

    const setInputCost = (value: string) => {
      fireEvent.change(screen.getByPlaceholderText("Enter input cost"), { target: { value } });
    };

    it("carries an edited input cost and the model identifier onto the wire", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      setInputCost("5");
      const payload = await save(user);

      expect(mockModelPatchUpdateCall.mock.calls[0][2]).toBe("123");
      expect(payload.litellm_params.input_cost_per_token).toBe(5 / 1_000_000);
    });

    const pricingInputs = () => [
      screen.getByPlaceholderText("Enter input cost"),
      screen.getByPlaceholderText("Enter output cost"),
      ...screen.getAllByPlaceholderText("Defaults to Input Cost if blank"),
      screen.getByPlaceholderText(
        "Defaults to the cost map 1 hour rate, else derived from Input Cost and Cache Write Cost",
      ),
    ];

    it("refuses a negative price on every pricing field and never calls the API", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      for (const input of pricingInputs()) {
        fireEvent.change(input, { target: { value: "-5" } });
      }

      await user.click(screen.getByRole("button", { name: /save changes/i }));

      expect(await screen.findAllByText("Enter a price of 0 or more")).toHaveLength(5);
      expect(mockModelPatchUpdateCall).not.toHaveBeenCalled();
    });

    it("sends a zero price as 0 and lets the cache read cost follow a zero input cost", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      setInputCost("0");
      fireEvent.change(screen.getByPlaceholderText("Enter output cost"), { target: { value: "0" } });

      const payload = await save(user);

      expect(payload.litellm_params).toMatchObject({
        input_cost_per_token: 0,
        output_cost_per_token: 0,
        cache_read_input_token_cost: 0,
      });
    });

    it("sends an explicit null for a cleared cache read cost instead of falling back to the input cost", async () => {
      const user = userEvent.setup();
      await enterEditMode(user);
      setInputCost("2");
      const [cacheRead] = screen.getAllByPlaceholderText("Defaults to Input Cost if blank");
      fireEvent.change(cacheRead, { target: { value: "1" } });
      fireEvent.change(cacheRead, { target: { value: "" } });

      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token).toBe(0.000002);
      expect(payload.litellm_params.cache_read_input_token_cost).toBeNull();
    });

    it("leaves a stored cache read cost untouched in the patch when only the input cost changes", async () => {
      const withCacheRead = {
        ...defaultModelData,
        litellm_params: { ...defaultModelData.litellm_params, cache_read_input_token_cost: 0.000001 },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [withCacheRead] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);
      setInputCost("2");

      const payload = await save(user);

      expect(payload.litellm_params.input_cost_per_token).toBe(0.000002);
      expect(payload.litellm_params).not.toHaveProperty("cache_read_input_token_cost");
      expect(payload).not.toHaveProperty("litellm_params_to_remove");
    });

    it.fails(
      "sends only the edited input cost (expected to fail until the forms revamp, tri-state PATCH tracker)",
      async () => {
        const user = userEvent.setup();
        await enterEditMode(user);
        setInputCost("5");
        const payload = await save(user);

        expect(payload).toStrictEqual({ litellm_params: { input_cost_per_token: 5 / 1_000_000 } });
      },
    );

    const savePayloadAfterCostEditOnResolvedModel = async () => {
      const resolved = {
        ...defaultModelData,
        model_info: {
          ...defaultModelData.model_info,
          max_input_tokens: 128_000,
          mode: "chat",
          supports_vision: true,
          supports_function_calling: true,
        },
      };
      mockUseModelsInfo.mockReturnValue({ data: { data: [resolved] }, isLoading: false, error: null });
      const user = userEvent.setup();
      await enterEditMode(user);
      setInputCost("5");
      return save(user);
    };

    it.fails(
      "leaves max_input_tokens off the wire when only the input cost is edited (expected to fail until the forms revamp, tri-state PATCH tracker)",
      async () => {
        const payload = await savePayloadAfterCostEditOnResolvedModel();

        expect(payload.model_info).not.toHaveProperty("max_input_tokens");
      },
    );

    it.fails(
      "leaves mode off the wire when only the input cost is edited (expected to fail until the forms revamp, tri-state PATCH tracker)",
      async () => {
        const payload = await savePayloadAfterCostEditOnResolvedModel();

        expect(payload.model_info).not.toHaveProperty("mode");
      },
    );

    it.fails(
      "leaves every supports_ capability off the wire when only the input cost is edited (expected to fail until the forms revamp, tri-state PATCH tracker)",
      async () => {
        const payload = await savePayloadAfterCostEditOnResolvedModel();

        expect(Object.keys(payload.model_info).filter((key) => key.startsWith("supports_"))).toStrictEqual([]);
      },
    );
  });
});
