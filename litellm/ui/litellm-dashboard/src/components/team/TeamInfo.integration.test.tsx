import { useTeamMetadataSchema } from "@/app/(dashboard)/hooks/teams/useTeamMetadataSchema";
import * as networking from "@/components/networking";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { toast } from "@/lib/toast";
import { ApiError } from "@/lib/http/client";
import type { KeyResponse, Team } from "../key_team_helpers/key_list";
import { MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES } from "./memberBudgetReset";
import TeamInfoView, { type TeamData } from "./TeamInfo";

const authState = vi.hoisted(() => ({ userRole: "Admin" }));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({
    token: "123",
    accessToken: "123",
    userId: "user-1",
    userEmail: "user@example.com",
    userRole: authState.userRole,
    premiumUser: false,
    disabledPersonalKeyCreation: null,
    showSSOBanner: false,
  }),
}));

vi.mock("next/navigation", () => ({ useRouter: () => ({ push: vi.fn() }), usePathname: () => "/ui/alerts" }));

vi.mock("@/components/networking", () => ({
  serverRootPath: "",
  teamInfoCall: vi.fn(),
  teamListCall: vi.fn().mockResolvedValue([]),
  teamMemberDeleteCall: vi.fn(),
  teamMemberAddCall: vi.fn(),
  teamMemberUpdateCall: vi.fn(),
  teamUpdateCall: vi.fn(),
  getGuardrailsList: vi.fn(),
  getPoliciesList: vi.fn(),
  getPolicyInfoWithGuardrails: vi.fn(),
  fetchMCPAccessGroups: vi.fn(),
  getTeamPermissionsCall: vi.fn(),
  organizationInfoCall: vi.fn(),
  getRouterSettingsCall: vi.fn().mockResolvedValue({ fields: [] }),
  getPassThroughEndpointsCall: vi.fn().mockResolvedValue({ endpoints: [] }),
  fetchMCPServers: vi.fn().mockResolvedValue([]),
  fetchMCPToolsets: vi.fn().mockResolvedValue([]),
  listMCPTools: vi.fn().mockResolvedValue({ tools: [] }),
  vectorStoreListCall: vi.fn().mockResolvedValue({ data: [] }),
  getAgentsList: vi.fn().mockResolvedValue({ agents: [] }),
  getClaudeCodePluginsList: vi.fn().mockResolvedValue({ plugins: [], count: 0 }),
}));

const { bulkUpdatePOST, teamPATCH } = vi.hoisted(() => ({ bulkUpdatePOST: vi.fn(), teamPATCH: vi.fn() }));
vi.mock("@/lib/http/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/http/api")>();
  return { ...actual, fetchClient: { ...actual.fetchClient, POST: bulkUpdatePOST, PATCH: teamPATCH } };
});

const can = vi.fn();
vi.mock("@/app/(dashboard)/hooks/useCan", () => ({
  default: (...args: unknown[]) => can(...args),
}));

vi.mock("@/components/utils/dataUtils", () => ({
  copyToClipboard: vi.fn().mockResolvedValue(true),
  formatNumberWithCommas: vi.fn((value: number) => value.toLocaleString()),
}));

vi.mock("@/app/(dashboard)/hooks/teams/useTeamMetadataSchema", () => ({
  useTeamMetadataSchema: vi.fn(() => ({ data: [], isLoading: false })),
}));

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/models/useModels", () => ({
  useAllProxyModels: vi.fn(),
  useModelAccessGroupNames: vi.fn(() => new Set<string>()),
  useModelAccessGroupMembers: vi.fn(() => ({
    data: { membersByGroup: new Map<string, ReadonlySet<string>>(), deployedModelNames: new Set<string>() },
    isLoading: false,
  })),
}));

vi.mock("@/app/(dashboard)/hooks/teams/useTeams", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/app/(dashboard)/hooks/teams/useTeams")>()),
  useTeam: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/organizations/useOrganizations", () => ({
  organizationKeys: { all: ["organizations"] },
  useOrganization: vi.fn(),
  useOrganizations: vi.fn().mockReturnValue({ data: [], isLoading: false }),
}));

vi.mock("@/app/(dashboard)/hooks/users/useCurrentUser", () => ({
  useCurrentUser: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({
  useMCPServers: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPToolsets", () => ({
  useMCPToolsets: vi.fn(),
}));

vi.mock("@/components/mcp_server_management/MCPServerSelector", () => ({
  default: ({
    value,
    onChange,
  }: {
    value?: { servers: string[]; accessGroups: string[]; toolsets?: string[] };
    onChange: (next: { servers: string[]; accessGroups: string[]; toolsets: string[] }) => void;
  }) => (
    <>
      <button
        type="button"
        onClick={() =>
          onChange({ servers: [], accessGroups: value?.accessGroups ?? [], toolsets: value?.toolsets ?? [] })
        }
      >
        deselect all mcp servers
      </button>
      <button type="button" onClick={() => onChange({ servers: value?.servers ?? [], accessGroups: [], toolsets: [] })}>
        remove all access groups
      </button>
    </>
  ),
}));

vi.mock("@/components/team/TeamMemberTab", () => ({
  default: vi.fn(({ setIsAddMemberModalVisible, setSelectedEditMember, setIsEditMemberModalVisible }) => (
    <div>
      <button onClick={() => setIsAddMemberModalVisible(true)}>Add Member</button>
      <button
        type="button"
        onClick={() => {
          setSelectedEditMember({ user_id: "dev-example", user_email: "dev@example.com", role: "user" });
          setIsEditMemberModalVisible(true);
        }}
      >
        Edit dev@example.com
      </button>
    </div>
  )),
}));

vi.mock("@/components/common_components/user_search_modal", () => ({
  default: vi.fn(({ isVisible, onCancel, onSubmit }) =>
    isVisible ? (
      <div>
        <button onClick={onCancel}>Cancel</button>
        <button onClick={() => onSubmit({ user_email: "new@test.com", user_id: "new-user", role: "user" })}>
          Submit
        </button>
      </div>
    ) : null,
  ),
}));

vi.mock("@/components/common_components/DeleteResourceModal", () => ({
  default: vi.fn(({ isOpen, onCancel, onOk }) =>
    isOpen ? (
      <div>
        <button onClick={onCancel}>Cancel</button>
        <button onClick={onOk}>Confirm Delete</button>
      </div>
    ) : null,
  ),
}));

vi.mock("@/components/team/member_permissions", () => ({
  default: vi.fn(() => <div>Member Permissions</div>),
}));

vi.mock("@/components/common_components/ModelAliasManager", () => ({
  default: vi.fn(({ initialModelAliases, onAliasUpdate }) => (
    <div>
      <div data-testid="alias-editor-initial">{JSON.stringify(initialModelAliases)}</div>
      <button type="button" onClick={() => onAliasUpdate({ "gpt-4o": "gpt-4" })}>
        Set Alias
      </button>
      <button type="button" onClick={() => onAliasUpdate({})}>
        Clear Aliases
      </button>
    </div>
  )),
}));

vi.mock("@/app/(dashboard)/hooks/accessGroups/useAccessGroups", () => ({
  useAccessGroups: vi.fn().mockReturnValue({
    data: [
      { access_group_id: "ag-1", access_group_name: "Group 1", access_mcp_server_ids: [] },
      { access_group_id: "ag-2", access_group_name: "Group 2", access_mcp_server_ids: [] },
    ],
    isLoading: false,
    isError: false,
  }),
}));

vi.mock("@/components/common_components/AccessGroupSelector", () => ({
  default: ({ value, onChange }: { value?: string[]; onChange?: (next: string[]) => void }) => (
    <button type="button" onClick={() => onChange?.((value ?? []).slice(1))}>
      remove first unified access group
    </button>
  ),
}));

vi.mock("@/app/(dashboard)/hooks/keys/useKeys", () => {
  const useKeysResult = {
    data: { keys: [], total_count: 0, current_page: 1, total_pages: 1 },
    isPending: false,
    isFetching: false,
    refetch: vi.fn(),
  };
  return { useKeys: vi.fn().mockReturnValue(useKeysResult) };
});

vi.mock("../key_team_helpers/filter_helpers", () => ({
  fetchTeamFilterOptions: vi.fn().mockResolvedValue({
    keyAliases: [],
    organizationIds: [],
    userIds: [],
  }),
  fetchAllKeyAliases: vi.fn().mockResolvedValue([]),
}));

import { useAllProxyModels } from "@/app/(dashboard)/hooks/models/useModels";
import { useKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { useOrganization } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { useTeam } from "@/app/(dashboard)/hooks/teams/useTeams";
import { useCurrentUser } from "@/app/(dashboard)/hooks/users/useCurrentUser";
import { useMCPServers } from "@/app/(dashboard)/hooks/mcpServers/useMCPServers";
import { useMCPToolsets } from "@/app/(dashboard)/hooks/mcpServers/useMCPToolsets";
import { useAccessGroups } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";

const mockUseAllProxyModels = vi.mocked(useAllProxyModels);
const mockUseKeys = vi.mocked(useKeys);
const mockUseTeam = vi.mocked(useTeam);
const mockUseOrganization = vi.mocked(useOrganization);
const mockUseCurrentUser = vi.mocked(useCurrentUser);
const mockUseMCPServers = vi.mocked(useMCPServers);
const mockUseMCPToolsets = vi.mocked(useMCPToolsets);
const mockUseAccessGroups = vi.mocked(useAccessGroups);
const mockUseUISettings = vi.mocked(useUISettings);

const createMockTeamData = (overrides = {}) => ({
  team_id: "123",
  team_info: {
    team_alias: "Test Team",
    team_id: "123",
    organization_id: null,
    admins: ["admin@test.com"],
    members: ["user1@test.com"],
    members_with_roles: [
      {
        user_id: "user1@test.com",
        user_email: "user1@test.com",
        role: "member",
        spend: 0,
        budget_id: "budget1",
      },
    ],
    metadata: {},
    tpm_limit: null,
    rpm_limit: null,
    max_budget: null,
    budget_duration: null,
    models: [],
    blocked: false,
    spend: 0,
    max_parallel_requests: null,
    budget_reset_at: null,
    model_id: null,
    litellm_model_table: null,
    created_at: "2024-01-01T00:00:00Z",
    team_member_budget_table: null,
    guardrails: [],
    policies: [],
    object_permission: null,
    ...overrides,
  },
  keys: [],
  team_memberships: [],
});

const seedDefaultMocks = () => {
  mockUseAllProxyModels.mockReturnValue({
    data: { data: [] },
    isLoading: false,
  } as unknown as ReturnType<typeof useAllProxyModels>);
  mockUseTeam.mockReturnValue({
    data: undefined,
    isLoading: false,
  } as unknown as ReturnType<typeof useTeam>);
  mockUseOrganization.mockReturnValue({
    data: undefined,
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  mockUseCurrentUser.mockReturnValue({
    data: { models: [] },
    isLoading: false,
  } as unknown as ReturnType<typeof useCurrentUser>);
  mockUseMCPServers.mockReturnValue({ data: [], isLoading: false, isError: false } as unknown as ReturnType<
    typeof useMCPServers
  >);
  mockUseMCPToolsets.mockReturnValue({ data: [], isLoading: false, isError: false } as unknown as ReturnType<
    typeof useMCPToolsets
  >);
  mockUseAccessGroups.mockReturnValue({
    data: [
      { access_group_id: "ag-1", access_group_name: "Group 1", access_mcp_server_ids: [] },
      { access_group_id: "ag-2", access_group_name: "Group 2", access_mcp_server_ids: [] },
    ],
    isLoading: false,
    isError: false,
  } as unknown as ReturnType<typeof useAccessGroups>);
  mockUseUISettings.mockReturnValue({
    data: { values: {} },
    isLoading: false,
  } as unknown as ReturnType<typeof useUISettings>);
  mockUseKeys.mockReturnValue({
    data: { keys: [], total_count: 0, current_page: 1, total_pages: 1 },
    isPending: false,
    isFetching: false,
    refetch: vi.fn(),
  } as unknown as ReturnType<typeof useKeys>);
  vi.mocked(useTeamMetadataSchema).mockReturnValue({
    data: [],
    isLoading: false,
  } as unknown as ReturnType<typeof useTeamMetadataSchema>);

  can.mockReturnValue(true);
  vi.mocked(networking.getGuardrailsList).mockResolvedValue({ guardrails: [] });
  vi.mocked(networking.getPoliciesList).mockResolvedValue({ policies: [] });
  vi.mocked(networking.fetchMCPAccessGroups).mockResolvedValue([]);
  vi.mocked(networking.getTeamPermissionsCall).mockResolvedValue({
    all_available_permissions: [],
    team_member_permissions: [],
  });
};
describe("TeamInfoView - member budget reset prompt", () => {
  const props = {
    teamId: "123",
    onUpdate: vi.fn(),
    onClose: vi.fn(),
    accessToken: "test-token",
    is_team_admin: true,
    is_proxy_admin: true,
    userModels: ["gpt-4", "gpt-3.5-turbo"],
    editTeam: false,
    premiumUser: false,
  };

  const customBudgetMembership = (
    userId: string,
    maxBudget: number | null = 50,
  ): TeamData["team_memberships"][number] => ({
    user_id: userId,
    team_id: "123",
    budget_id: `budget-${userId}`,
    budget_source: "custom",
    spend: 0,
    total_spend: 0,
    litellm_budget_table: {
      budget_id: `budget-${userId}`,
      soft_budget: null,
      max_budget: maxBudget,
      max_parallel_requests: null,
      tpm_limit: null,
      rpm_limit: null,
      model_max_budget: null,
      budget_duration: null,
      budget_reset_at: null,
    },
  });

  const savedTeam: Team = {
    team_id: "123",
    team_alias: "Test Team",
    models: [],
    max_budget: null,
    budget_duration: null,
    tpm_limit: null,
    rpm_limit: null,
    organization_id: "org-1",
    created_at: "2024-01-01T00:00:00Z",
    keys: [],
    members_with_roles: [],
    spend: 0,
  };

  const openEditorWithCustomMembers = async (
    user: ReturnType<typeof userEvent.setup>,
    userIds: string[] = ["user-custom"],
    maxBudget: number | null = 50,
  ) => {
    const data = {
      ...createMockTeamData({
        team_member_budget_table: { max_budget: 10, budget_duration: null, tpm_limit: null, rpm_limit: null },
      }),
      team_memberships: userIds.map((id) => customBudgetMembership(id, maxBudget)),
    } as TeamData;
    vi.mocked(networking.teamInfoCall).mockResolvedValue(data);
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: savedTeam, team_id: "123" });

    renderWithProviders(<TeamInfoView {...props} />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    return await screen.findByLabelText("Default Budget (USD)");
  };

  const submitNewDefault = async (user: ReturnType<typeof userEvent.setup>, input: HTMLElement, value: string) => {
    fireEvent.change(input, { target: { value } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));
  };

  beforeEach(() => {
    seedDefaultMocks();
    bulkUpdatePOST.mockResolvedValue({ data: { data: [] } });
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it.each([
    ["members", "Members", true],
    ["member-defaults", "Member Defaults", true],
    ["member-defaults", "Member Defaults", false],
    ["member-permissions", "Member Permissions", true],
    ["settings", "Settings", true],
    ["settings", "Settings", false],
  ])("opens %s only when loaded team permissions allow it (%s, %s)", async (tab, label, allowed) => {
    const response = Promise.withResolvers<TeamData>();
    vi.mocked(networking.teamInfoCall).mockReturnValue(response.promise);
    renderWithProviders(<TeamInfoView {...props} is_team_admin={false} is_proxy_admin={false} />, {
      searchParams: { detail_tab: tab },
    });

    expect(screen.queryByRole("tab", { name: label })).not.toBeInTheDocument();
    await waitFor(() => expect(networking.teamInfoCall).toHaveBeenCalled());
    response.resolve(
      createMockTeamData({
        caller_edit_access: allowed ? { kind: "team_admin", editable_fields: [] } : { kind: "none" },
      }) as TeamData,
    );

    expect(await screen.findByRole("tab", { name: allowed ? label : "Overview" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    if (!allowed) expect(screen.queryByRole("tab", { name: label })).not.toBeInTheDocument();
  });

  it("keeps a team's key visible while switching its tabs and returning to the key list", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData() as TeamData);
    mockUseKeys.mockReturnValue({
      data: {
        keys: [
          {
            token: "example-key",
            token_id: "example-key",
            key_alias: "Research agent",
            team_id: "123",
            models: [],
            metadata: {},
            spend: 0,
            max_budget: 100,
          } as KeyResponse,
        ],
        total_count: 1,
        current_page: 1,
        total_pages: 1,
      },
      isPending: false,
      isFetching: false,
      refetch: vi.fn(),
    } as ReturnType<typeof useKeys>);
    renderWithProviders(<TeamInfoView {...props} />, { searchParams: { detail_tab: "virtual-keys" } });

    await user.click(await screen.findByRole("button", { name: "example-key" }));
    expect(await screen.findByRole("button", { name: "Back to Keys" })).toBeInTheDocument();
    const keyPanel = screen.getByRole("tabpanel", { name: "Virtual Keys" });
    await user.click(within(keyPanel).getByRole("tab", { name: "Settings" }));
    expect(screen.getByRole("tab", { name: "Virtual Keys" })).toHaveAttribute("aria-selected", "true");
    expect(within(keyPanel).getByRole("tab", { name: "Settings" })).toHaveAttribute("aria-selected", "true");
    await user.click(screen.getByRole("button", { name: "Back to Keys" }));
    expect(await screen.findByRole("button", { name: "example-key" })).toBeInTheDocument();
  });

  it("opens the inherited member's team keys without updating their model scope", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData() as TeamData);
    renderWithProviders(<TeamInfoView {...props} />, { searchParams: { detail_tab: "members" } });

    await user.click(await screen.findByRole("button", { name: "Edit dev@example.com" }));
    await user.click(await screen.findByRole("button", { name: "View member’s keys" }));

    expect(screen.getByRole("tab", { name: "Virtual Keys" })).toHaveAttribute("aria-selected", "true");
    expect(mockUseKeys).toHaveBeenCalledWith(
      1,
      50,
      expect.objectContaining({ teamID: "123", ownerUserID: "dev-example" }),
    );
    expect(networking.teamMemberUpdateCall).not.toHaveBeenCalled();
  });

  it("offers access-group models alongside the team's own models in a member's Allowed Models", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        models: ["gpt-4o", "claude-haiku-4-5"],
        access_group_models: ["claude-haiku-4-5", "gemini-2.5-pro"],
      }) as TeamData,
    );
    renderWithProviders(<TeamInfoView {...props} />, { searchParams: { detail_tab: "members" } });

    await user.click(await screen.findByRole("button", { name: "Edit dev@example.com" }));
    await user.click(await screen.findByPlaceholderText("Leave empty to inherit all team models"));

    expect(await screen.findByRole("option", { name: "gemini-2.5-pro" })).toBeInTheDocument();
    expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
      "gpt-4o",
      "claude-haiku-4-5",
      "gemini-2.5-pro",
    ]);
  });

  it("holds the save behind the prompt when the default changes while a member has a custom budget", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);

    await submitNewDefault(user, input, "20");

    expect(await screen.findByText("Reset member budgets?")).toBeInTheDocument();
    expect(screen.getByText(/1 member has a custom budget/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Reset to $20.00" })).toBeInTheDocument();
    expect(networking.teamUpdateCall).not.toHaveBeenCalled();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("saves the new default and leaves custom budgets alone on keep", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Keep custom budget" }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_budget).toBe(20);
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
  });

  it("saves the new default then clears each custom budget through the bulk endpoint on reset all", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user, ["user-a", "user-b"]);
    bulkUpdatePOST.mockResolvedValue({
      data: {
        data: [
          { success: true, user_id: "user-a" },
          { success: true, user_id: "user-b" },
        ],
      },
    });

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset all to $20.00" }));

    await waitFor(() => expect(bulkUpdatePOST).toHaveBeenCalledTimes(1));
    expect(networking.teamUpdateCall).toHaveBeenCalled();
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_budget).toBe(20);
    expect(bulkUpdatePOST).toHaveBeenCalledWith("/management/v1/teams/{team_id}/members/bulk_update", {
      params: { path: { team_id: "123" } },
      body: {
        members: [
          { user_id: "user-a", max_budget_in_team: null },
          { user_id: "user-b", max_budget_in_team: null },
        ],
      },
    });
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Reset 2 member budgets to the team default"));
  });

  it("keeps the prompt mounted while the member-budget reset is in flight", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);
    const bulk = Promise.withResolvers<{ data: { data: { success: boolean; user_id: string }[] } }>();
    vi.mocked(networking.teamInfoCall).mockImplementationOnce(() => new Promise(() => {}));
    bulkUpdatePOST.mockImplementationOnce(() => bulk.promise);

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset to $20.00" }));

    await waitFor(() => expect(bulkUpdatePOST).toHaveBeenCalled());
    expect(screen.getByText("Reset member budgets?")).toBeInTheDocument();
    expect(screen.queryByText("Loading...")).not.toBeInTheDocument();

    bulk.resolve({ data: { data: [{ success: true, user_id: "user-custom" }] } });
    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
  });

  it("offers a retry after a failed reset and never re-saves the team", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);
    bulkUpdatePOST
      .mockRejectedValueOnce(new Error("bulk update down"))
      .mockResolvedValueOnce({ data: { data: [{ success: true, user_id: "user-custom" }] } });

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset to $20.00" }));

    await waitFor(() =>
      expect(toast.fromError).toHaveBeenCalledWith("Team updated, but member budgets could not be reset"),
    );
    expect(screen.getByText("Reset member budgets?")).toBeInTheDocument();
    expect(screen.queryByText("Loading...")).not.toBeInTheDocument();
    await waitFor(() => expect(vi.mocked(networking.teamInfoCall).mock.calls.length).toBeGreaterThan(1));

    await user.click(screen.getByRole("button", { name: "Retry reset" }));

    await waitFor(() => expect(bulkUpdatePOST).toHaveBeenCalledTimes(2));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls).toHaveLength(1);
    await waitFor(() => expect(toast.success).toHaveBeenCalledWith("Reset 1 member budget to the team default"));
    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
  });

  it("returns to the prompt without its own toast when the team save fails", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);
    vi.mocked(networking.teamUpdateCall).mockRejectedValueOnce(new Error("save failed"));

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset to $20.00" }));

    expect(await screen.findByRole("button", { name: "Reset to $20.00" })).toBeEnabled();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
    expect(toast.fromError).not.toHaveBeenCalled();
    expect(toast.error).not.toHaveBeenCalled();
    expect(screen.queryByText("Loading...")).not.toBeInTheDocument();
  });

  it("reports how many budgets were already reset when a later batch fails", async () => {
    const user = userEvent.setup({ delay: null });
    const userIds = Array.from({ length: MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES + 1 }, (_, i) => `user-${i}`);
    const input = await openEditorWithCustomMembers(user, userIds);
    bulkUpdatePOST
      .mockResolvedValueOnce({
        data: {
          data: userIds.slice(0, MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES).map((user_id) => ({ success: true, user_id })),
        },
      })
      .mockRejectedValueOnce(new Error("second batch down"))
      .mockResolvedValueOnce({
        data: { data: [{ success: true, user_id: `user-${MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES}` }] },
      });

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset all to $20.00" }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith(
        `Reset ${MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES} of ${MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES + 1} member budgets; the rest could not be reset`,
      ),
    );
    expect(bulkUpdatePOST).toHaveBeenCalledTimes(2);

    await user.click(screen.getByRole("button", { name: "Retry reset" }));

    await waitFor(() => expect(bulkUpdatePOST).toHaveBeenCalledTimes(3));
    expect(vi.mocked(bulkUpdatePOST).mock.calls[2][1]).toEqual({
      params: { path: { team_id: "123" } },
      body: {
        members: [{ user_id: `user-${MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES}`, max_budget_in_team: null }],
      },
    });
    expect(vi.mocked(networking.teamUpdateCall).mock.calls).toHaveLength(1);
    await waitFor(() =>
      expect(toast.success).toHaveBeenCalledWith(
        `Reset ${MAX_BULK_TEAM_MEMBER_BUDGET_UPDATES + 1} member budgets to the team default`,
      ),
    );
  });

  it("surfaces a failure toast when some members cannot be reset", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user, ["user-a", "user-b"]);
    bulkUpdatePOST.mockResolvedValue({
      data: {
        data: [
          { success: true, user_id: "user-a" },
          { success: false, user_id: "user-b", error: "no such member" },
        ],
      },
    });

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset all to $20.00" }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith("Team updated, but 1 member budget could not be reset"),
    );
  });

  it("aborts the save entirely on cancel", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user);

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Cancel" }));

    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
    expect(networking.teamUpdateCall).not.toHaveBeenCalled();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("saves directly when no member carries a custom budget", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user, []);

    await submitNewDefault(user, input, "20");

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_budget).toBe(20);
    expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("saves directly when the default is resubmitted unchanged", async () => {
    const user = userEvent.setup({ delay: null });
    await openEditorWithCustomMembers(user);

    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_budget).toBe(10);
    expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("dismisses a pending prompt when the selected team changes", async () => {
    const user = userEvent.setup({ delay: null });
    const data = {
      ...createMockTeamData({
        team_member_budget_table: { max_budget: 10, budget_duration: null, tpm_limit: null, rpm_limit: null },
      }),
      team_memberships: [customBudgetMembership("user-custom")],
    } as TeamData;
    vi.mocked(networking.teamInfoCall).mockResolvedValue(data);
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: savedTeam, team_id: "123" });

    const { rerender } = renderWithProviders(<TeamInfoView {...props} />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    const input = await screen.findByLabelText("Default Budget (USD)");

    await submitNewDefault(user, input, "20");
    expect(await screen.findByText("Reset member budgets?")).toBeInTheDocument();

    rerender(<TeamInfoView {...props} teamId="456" />);

    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("does not reopen the dialog or refetch the old team when the team changes mid-reset", async () => {
    const user = userEvent.setup({ delay: null });
    const data = {
      ...createMockTeamData({
        team_member_budget_table: { max_budget: 10, budget_duration: null, tpm_limit: null, rpm_limit: null },
      }),
      team_memberships: [customBudgetMembership("user-custom")],
    } as TeamData;
    vi.mocked(networking.teamInfoCall).mockResolvedValue(data);
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: savedTeam, team_id: "123" });
    const bulkDone = Promise.withResolvers<{ data: { data: { success: boolean; user_id: string }[] } }>();
    bulkUpdatePOST.mockReturnValue(bulkDone.promise);

    const { rerender } = renderWithProviders(<TeamInfoView {...props} />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    const input = await screen.findByLabelText("Default Budget (USD)");

    await submitNewDefault(user, input, "20");
    await user.click(await screen.findByRole("button", { name: "Reset to $20.00" }));
    await waitFor(() => expect(bulkUpdatePOST).toHaveBeenCalled());

    const infoCallsBeforeSwitch = vi.mocked(networking.teamInfoCall).mock.calls.length;
    rerender(<TeamInfoView {...props} teamId="456" />);
    bulkDone.resolve({ data: { data: [{ success: true, user_id: "user-custom" }] } });

    await waitFor(() => expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument());
    await waitFor(() =>
      expect(
        vi
          .mocked(networking.teamInfoCall)
          .mock.calls.slice(infoCallsBeforeSwitch)
          .some((call) => call[1] === "456"),
      ).toBe(true),
    );
    const infoCallsAfterSwitch = vi.mocked(networking.teamInfoCall).mock.calls.slice(infoCallsBeforeSwitch);
    expect(infoCallsAfterSwitch.every((call) => call[1] === "456")).toBe(true);
    expect(screen.queryByRole("button", { name: "Retry reset" })).not.toBeInTheDocument();
  });

  it("saves directly when a custom member's cap is null and already inherits the default", async () => {
    const user = userEvent.setup({ delay: null });
    const input = await openEditorWithCustomMembers(user, ["user-limits-only"], null);

    await submitNewDefault(user, input, "20");

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_budget).toBe(20);
    expect(screen.queryByText("Reset member budgets?")).not.toBeInTheDocument();
    expect(bulkUpdatePOST).not.toHaveBeenCalled();
  });

  it("omits the default member model budget when it has not changed", async () => {
    const user = userEvent.setup({ delay: null });
    const storedBudget = { "gpt-4": { budget_limit: 3, time_period: "30d" } };
    const data = createMockTeamData({
      models: ["gpt-4"],
      team_member_budget_table: {
        max_budget: 10,
        budget_duration: null,
        tpm_limit: null,
        rpm_limit: null,
        model_max_budget: storedBudget,
      },
    });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(data);
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: savedTeam, team_id: "123" });

    renderWithProviders(<TeamInfoView {...props} premiumUser />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    await screen.findByPlaceholderText("Max Budget");
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1]).not.toHaveProperty("team_member_model_max_budget");
  });

  it("sends the default member model budget after an edit", async () => {
    const user = userEvent.setup({ delay: null });
    const storedBudget = { "gpt-4": { budget_limit: 3, time_period: "30d" } };
    const data = createMockTeamData({
      models: ["gpt-4"],
      team_member_budget_table: {
        max_budget: 10,
        budget_duration: null,
        tpm_limit: null,
        rpm_limit: null,
        model_max_budget: storedBudget,
      },
    });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(data);
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: savedTeam, team_id: "123" });

    renderWithProviders(<TeamInfoView {...props} premiumUser />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    fireEvent.change(await screen.findByPlaceholderText("Max Budget"), { target: { value: "7" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].team_member_model_max_budget).toStrictEqual({
      "gpt-4": { budget_limit: 7, time_period: "30d" },
    });
  });

  it("offers access-group models in the default member budget picker", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        models: ["gpt-4o"],
        access_group_models: ["claude-haiku-4-5"],
      }) as TeamData,
    );

    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4o", "claude-haiku-4-5"]} premiumUser />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    await user.click(screen.getAllByRole("button", { name: /add model budget/i })[0]);
    await user.click(screen.getByPlaceholderText("Select model"));

    expect(await screen.findByRole("option", { name: "claude-haiku-4-5" })).toBeInTheDocument();
  });

  it("offers user models in the default member budget picker when the team model list is empty", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData({ models: [] }) as TeamData);

    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4o", "claude-haiku-4-5"]} premiumUser />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(await screen.findByRole("tab", { name: "Member Defaults" }));
    await user.click(await screen.findByRole("button", { name: "Edit Defaults" }));
    await user.click(screen.getAllByRole("button", { name: /add model budget/i })[0]);
    await user.click(screen.getByPlaceholderText("Select model"));

    expect(await screen.findByRole("option", { name: "gpt-4o" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "claude-haiku-4-5" })).toBeInTheDocument();
  });
});

describe("TeamInfoView - team settings", () => {
  const props = {
    teamId: "123",
    onUpdate: vi.fn(),
    onClose: vi.fn(),
    accessToken: "test-token",
    is_team_admin: true,
    is_proxy_admin: true,
    editTeam: false,
  };

  beforeEach(() => {
    seedDefaultMocks();
  });

  it("shows custom team metadata without opening the settings editor", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        caller_edit_access: {
          kind: "team_admin",
          editable_fields: ["metadata"],
          proxy_controlled_metadata_keys: ["internal_setting"],
        },
        metadata: {
          region: "us",
          review_required: true,
          tags: ["dev"],
          require_trace_id: true,
          internal_setting: "enabled",
        },
      }),
    );
    renderWithProviders(<TeamInfoView {...props} is_proxy_admin={false} userModels={[]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));

    const settings = within(screen.getByRole("tabpanel", { name: "Settings" }));
    expect(settings.getByRole("heading", { name: "Metadata" })).toBeVisible();
    expect(settings.getByText("region")).toBeVisible();
    expect(settings.getByText("us")).toBeVisible();
    expect(settings.getByText("review_required")).toBeVisible();
    expect(settings.getByText("true")).toBeVisible();
    expect(settings.getByText("tags")).toBeVisible();
    expect(settings.getByText('["dev"]')).toBeVisible();
    expect(settings.queryByText("require_trace_id")).not.toBeInTheDocument();
    expect(settings.queryByText("internal_setting")).not.toBeInTheDocument();
  });

  it("submits the prompt storage restriction in team metadata", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData({ models: [] }));
    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4"]} />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(screen.getByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.click(screen.getByRole("switch", { name: "Store prompts in spend logs" }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1]).toEqual(
      expect.objectContaining({ metadata: expect.objectContaining({ store_prompts_in_spend_logs: false }) }),
    );
  });

  it("displays stored budget_limits in read-only Settings and sends updates or [] when cleared", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        models: [],
        budget_limits: [{ budget_duration: "24h", max_budget: 15, reset_at: "2026-12-12T00:00:00Z" }],
        budget_limits_usage: { "24h": { current_spend: 2.5 } },
      }),
    );
    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4"]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));

    const settings = within(screen.getByRole("tabpanel", { name: "Settings" }));
    expect(settings.getByText(/Budget Window \(24h\): \$15.*spent \$2\.5/i)).toBeVisible();

    await user.click(settings.getByRole("button", { name: /edit settings/i }));
    const windowInput = await screen.findByPlaceholderText("Max Budget");
    expect(windowInput).toHaveValue(15);

    fireEvent.change(windowInput, { target: { value: "40" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].budget_limits).toStrictEqual([
      { budget_duration: "24h", max_budget: 40 },
    ]);

    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(await screen.findByRole("button", { name: "✕" }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(2));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[1][1].budget_limits).toStrictEqual([]);
  });

  it("omits budget_limits when stored windows are left untouched", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        models: [],
        budget_limits: [{ budget_duration: "24h", max_budget: 15, reset_at: "2026-12-12T00:00:00Z" }],
      }),
    );
    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4"]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1]).not.toHaveProperty("budget_limits");
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it.each([
    { name: "unrestricted", models: [], organizationId: null },
    { name: "explicit all models", models: ["all-proxy-models"], organizationId: null },
    { name: "access groups only", models: ["no-default-models"], organizationId: null },
    { name: "retained explicit models", models: ["retired-model", "openai/*"], organizationId: null },
    { name: "unrestricted within an organization", models: [], organizationId: "org-1" },
  ])("preserves $name model grants when saving only a budget", async ({ models, organizationId }) => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({ models, organization_id: organizationId }),
    );
    mockUseTeam.mockReturnValue({
      data: { team_id: "123", organization_models: organizationId ? ["gpt-4"] : undefined },
      isLoading: false,
    } as unknown as ReturnType<typeof useTeam>);

    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4"]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    if (models.length === 0) {
      expect(await screen.findByLabelText("All Proxy Models")).toBeInTheDocument();
    }
    fireEvent.change(await screen.findByLabelText("Max Budget (USD)"), { target: { value: "100" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    const payload = vi.mocked(networking.teamUpdateCall).mock.calls[0][1];
    expect(payload).toMatchObject({ team_id: "123", max_budget: 100 });
    expect(payload).not.toHaveProperty("models");
  });

  it("submits a semantic cache threshold in team metadata", async () => {
    const user = userEvent.setup({ delay: null });
    mockUseUISettings.mockReturnValue({
      data: { values: {}, supports_similarity_threshold: true },
      isLoading: false,
    } as unknown as ReturnType<typeof useUISettings>);
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData({ metadata: { region: "us" } }));
    renderWithProviders(<TeamInfoView {...props} userModels={[]} />);

    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.change(await screen.findByLabelText("Similarity threshold"), { target: { value: "0" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].metadata).toMatchObject({
      region: "us",
      cache_params: { similarity_threshold: 0 },
    });
  });

  it("discards a cancelled model clear but saves an intentional clear of unrestricted access", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(createMockTeamData({ models: [] }));

    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4"]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(within(await screen.findByLabelText("All Proxy Models")).getByRole("button"));
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    expect(await screen.findByLabelText("All Proxy Models")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Max Budget (USD)"), { target: { value: "100" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1]).not.toHaveProperty("models");
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(within(await screen.findByLabelText("All Proxy Models")).getByRole("button"));
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(2));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[1][1].models).toEqual(["no-default-models"]);
  });

  it("offers access-group models, not no-default-models, in the model rate limit picker", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        models: ["no-default-models"],
        access_group_models: ["claude-haiku-4-5"],
      }) as TeamData,
    );

    renderWithProviders(<TeamInfoView {...props} userModels={["gpt-4o", "claude-haiku-4-5"]} premiumUser />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(screen.getByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    await user.click(screen.getByRole("button", { name: /add model limit/i }));
    await user.click(screen.getByPlaceholderText("Select model"));

    expect(await screen.findByRole("option", { name: "claude-haiku-4-5" })).toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "no-default-models" })).not.toBeInTheDocument();
    expect(screen.queryByRole("option", { name: "gpt-4o" })).not.toBeInTheDocument();
  });
});

describe("TeamInfoView - vector stores from access groups", () => {
  beforeEach(() => {
    seedDefaultMocks();
  });

  afterEach(() => {
    vi.clearAllMocks();
    vi.mocked(networking.vectorStoreListCall).mockResolvedValue({ data: [] });
  });

  it("lists the stores a team gets through its access groups and names the group", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.vectorStoreListCall).mockResolvedValue({
      data: [{ vector_store_id: "store-a", vector_store_name: "Parks knowledge base" }],
    });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        access_group_ids: ["ag-1"],
        access_group_vector_store_ids: ["store-a"],
        access_group_details: [
          { access_group_id: "ag-1", access_group_name: "kb-readers", models: [], vector_store_ids: ["store-a"] },
        ],
      }) as TeamData,
    );

    renderWithProviders(
      <TeamInfoView
        teamId="123"
        onUpdate={vi.fn()}
        onClose={vi.fn()}
        accessToken="test-token"
        is_team_admin
        is_proxy_admin
        editTeam={false}
        userModels={[]}
      />,
    );

    await waitFor(() =>
      expect(screen.getByTitle("Granted via access group kb-readers. Full ID: store-a")).toHaveTextContent(
        "Parks knowledge base (store-a) (access group)",
      ),
    );
    expect(screen.queryByText("No vector stores configured")).not.toBeInTheDocument();

    await user.click(screen.getByRole("tab", { name: "Settings" }));

    await waitFor(() =>
      expect(screen.getAllByTitle("Granted via access group kb-readers. Full ID: store-a")).toHaveLength(2),
    );
  });
});

describe("TeamInfoView saving a team with masked secret manager credentials", () => {
  const props = {
    teamId: "123",
    onUpdate: vi.fn(),
    onClose: vi.fn(),
    accessToken: "test-token",
    is_team_admin: true,
    is_proxy_admin: true,
    userModels: ["gpt-4", "gpt-3.5-turbo"],
    editTeam: false,
    premiumUser: false,
  };

  beforeEach(() => {
    seedDefaultMocks();
    teamPATCH.mockResolvedValue({ data: {} });
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it("patches only the change and keeps the masks out of the request", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        metadata: {
          secret_manager_settings: { aws_secret_access_key: "***REDACTED***", aws_region_name: "us-east-1" },
        },
      }),
    );

    renderWithProviders(<TeamInfoView {...props} premiumUser={true} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.change(await screen.findByLabelText("Team Name"), { target: { value: "Renamed Team" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(teamPATCH).toHaveBeenCalledTimes(1));
    const [path, { params, body }] = teamPATCH.mock.calls[0];
    expect(path).toBe("/team/{team_id}");
    expect(params).toEqual({ path: { team_id: "123" } });
    expect(body.team_alias).toBe("Renamed Team");
    expect(JSON.stringify(body)).not.toContain("***REDACTED***");
    expect(body.metadata).not.toHaveProperty("secret_manager_settings");
    expect(networking.teamUpdateCall).not.toHaveBeenCalled();
  });

  it("shows the proxy's reason and keeps the editor open when the patch is rejected", async () => {
    const user = userEvent.setup({ delay: null });
    const reason = "Team max_budget (500) exceeds organization's max_budget (100)";
    const wrapped = `{'error': "${reason}"}`;
    teamPATCH.mockRejectedValue(new ApiError(wrapped, 400, { error: { message: wrapped } }));
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({ metadata: { secret_manager_settings: { aws_secret_access_key: "***REDACTED***" } } }),
    );

    renderWithProviders(<TeamInfoView {...props} premiumUser={true} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.change(await screen.findByLabelText("Team Name"), { target: { value: "Renamed Team" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(toast.fromError).toHaveBeenCalledWith(`Failed to update team settings: ${reason}`));
    expect(toast.success).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
  });

  it("keeps a team admin on POST /team/update, since the patch route turns them away", async () => {
    const user = userEvent.setup({ delay: null });
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: createMockTeamData().team_info, team_id: "123" });
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({
        caller_edit_access: {
          kind: "team_admin",
          editable_fields: ["metadata"],
          proxy_controlled_metadata_keys: ["secret_manager_settings"],
        },
        metadata: { region: "us", secret_manager_settings: { aws_secret_access_key: "***REDACTED***" } },
      }),
    );

    renderWithProviders(<TeamInfoView {...props} is_proxy_admin={false} userModels={[]} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    fireEvent.change(await screen.findByDisplayValue("us"), { target: { value: "eu" } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalledTimes(1));
    expect(vi.mocked(networking.teamUpdateCall).mock.calls[0][1].metadata).toMatchObject({ region: "eu" });
    expect(teamPATCH).not.toHaveBeenCalled();
  });

  it("sends nothing when a list edit would carry a mask", async () => {
    const user = userEvent.setup({ delay: null });
    const settings = { profiles: [{ aws_region_name: "us-east-1", aws_secret_access_key: "***REDACTED***" }] };
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({ metadata: { secret_manager_settings: settings } }),
    );

    renderWithProviders(<TeamInfoView {...props} premiumUser={true} />);
    await user.click(await screen.findByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    const box = await screen.findByPlaceholderText(
      '{"namespace": "admin", "mount": "secret", "path_prefix": "litellm"}',
    );
    fireEvent.change(box, { target: { value: JSON.stringify(settings).replace("us-east-1", "eu-central-1") } });
    await user.click(screen.getByRole("button", { name: /save changes/i }));

    await waitFor(() =>
      expect(toast.error).toHaveBeenCalledWith(expect.stringContaining("Enter the credential again")),
    );
    expect(teamPATCH).not.toHaveBeenCalled();
    expect(networking.teamUpdateCall).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /save changes/i })).toBeInTheDocument();
  });
});
