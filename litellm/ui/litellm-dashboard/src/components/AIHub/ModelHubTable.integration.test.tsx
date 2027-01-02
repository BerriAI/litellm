import * as networking from "@/components/networking";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders, screen, testQueryClient, waitFor, within } from "../../../tests/test-utils";
import ModelHubTable from "./ModelHubTable";

const mockUseUISettings = vi.hoisted(() => vi.fn());
const PUBLIC_MODEL_HUB_INFO = vi.hoisted(() => ({
  docs_title: "Docs",
  custom_docs_description: null,
  litellm_version: "1.0.0",
  useful_links: {},
}));

vi.mock("@/components/networking", () => ({
  getUiConfig: vi.fn(),
  modelHubPublicModelsCall: vi.fn(),
  modelHubCall: vi.fn(),
  getConfigFieldSetting: vi.fn(),
  getGlobalLitellmHeaderName: vi.fn(() => "X-Litellm-Key"),
  getPublicModelHubInfo: vi.fn().mockResolvedValue(PUBLIC_MODEL_HUB_INFO),
  getProxyBaseUrl: vi.fn(() => "http://localhost:4000"),
  getGatewayBaseUrl: vi.fn(() => "http://gateway.local:5000"),
  getUiPageUrl: (url: string) => url,
  getAgentsList: vi.fn(),
  makeAgentsPublicCall: vi.fn(),
  fetchMCPServers: vi.fn(),
  makeMCPPublicCall: vi.fn(),
  getUiSettings: vi.fn(),
  getClaudeCodePluginsList: vi.fn(() => Promise.resolve({ plugins: [] })),
  modelCostMap: vi.fn(() => Promise.resolve({})),
  getProviderCreateMetadata: vi.fn(() => Promise.resolve([])),
  getGuardrailUISettings: vi.fn(() => Promise.resolve({})),
}));

vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace: vi.fn() }),
}));

vi.mock("@/components/public_model_hub", () => ({
  default: () => <div>Public Model Hub</div>,
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: mockUseUISettings,
}));

describe("ModelHubTable agent publishing", () => {
  afterEach(() => {
    vi.clearAllMocks();
    testQueryClient.clear();
  });

  it("keeps the agents an admin just published ticked when the publish pop-up opens again", async () => {
    const agent = (agent_id: string, name: string, is_public: boolean) => ({
      agent_id,
      agent_card_params: { name, description: `${name} card`, version: "1.0", skills: [] },
      litellm_params: { is_public },
    });
    vi.mocked(networking.modelHubCall).mockResolvedValue({ data: [] });
    vi.mocked(networking.getConfigFieldSetting).mockResolvedValue({ field_value: false });
    vi.mocked(networking.fetchMCPServers).mockResolvedValue([]);
    vi.mocked(networking.getUiSettings).mockResolvedValue({ values: {} });
    mockUseUISettings.mockReturnValue({ data: { values: {} }, isLoading: false });
    vi.mocked(networking.getAgentsList)
      .mockResolvedValueOnce({ agents: [agent("agent-1", "Agent One", true), agent("agent-2", "Agent Two", false)] })
      .mockResolvedValue({ agents: [agent("agent-1", "Agent One", true), agent("agent-2", "Agent Two", true)] });
    vi.mocked(networking.makeAgentsPublicCall).mockResolvedValue({});
    const user = userEvent.setup();

    renderWithProviders(
      <ModelHubTable
        accessToken="test-token"
        publicPage={false}
        premiumUser={false}
        userRole="Admin"
        canOpenPlayground
        canAddModels
      />,
    );

    await user.click(await screen.findByRole("tab", { name: "Agent Hub" }));
    await user.click(await screen.findByRole("button", { name: "Select Agents to Make Public" }));
    const firstSave = await screen.findByRole("dialog");
    await user.click(within(firstSave).getAllByRole("checkbox")[2]);
    await user.click(within(firstSave).getByRole("button", { name: "Next" }));
    await user.click(within(firstSave).getByRole("button", { name: "Make Public" }));
    await waitFor(() => expect(networking.getAgentsList).toHaveBeenCalledTimes(2));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "Select Agents to Make Public" }));
    const reopened = await screen.findByRole("dialog");
    const [, agentOne, agentTwo] = within(reopened).getAllByRole("checkbox");

    expect(agentOne).toBeChecked();
    expect(agentTwo).toBeChecked();
  });
});
