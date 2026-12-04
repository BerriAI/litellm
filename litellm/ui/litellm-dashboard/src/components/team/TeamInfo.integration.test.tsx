import { useTeamMetadataSchema } from "@/app/(dashboard)/hooks/teams/useTeamMetadataSchema";
import * as networking from "@/components/networking";
import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { toast } from "@/lib/toast";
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

const { bulkUpdatePOST } = vi.hoisted(() => ({ bulkUpdatePOST: vi.fn() }));
vi.mock("@/lib/http/api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/lib/http/api")>();
  return { ...actual, fetchClient: { ...actual.fetchClient, POST: bulkUpdatePOST } };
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

describe("TeamInfoView - MCP auth profile grants", () => {
  const props = {
    teamId: "123",
    onUpdate: vi.fn(),
    onClose: vi.fn(),
    accessToken: "test-token",
    is_team_admin: true,
    is_proxy_admin: true,
    userModels: ["gpt-4"],
    editTeam: false,
    premiumUser: false,
  };
  const catalog = [
    {
      server_id: "srv-1",
      server_name: "deploy",
      additional_auth: [
        { id: "deploy-bots", auth_type: "api_key" },
        { id: "deploy-ci", auth_type: "api_key" },
      ],
    },
  ];

  const openEditor = async (
    user: ReturnType<typeof userEvent.setup>,
    objectPermission: Record<string, unknown>,
    servers: readonly unknown[] = catalog,
  ) => {
    mockUseMCPServers.mockReturnValue({ data: servers, isLoading: false, isError: false } as unknown as ReturnType<
      typeof useMCPServers
    >);
    vi.mocked(networking.teamInfoCall).mockResolvedValue(
      createMockTeamData({ object_permission: objectPermission }) as unknown as TeamData,
    );
    vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: {}, team_id: "123" });
    renderWithProviders(<TeamInfoView {...props} />);
    await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
    await user.click(screen.getByRole("tab", { name: "Settings" }));
    await user.click(await screen.findByRole("button", { name: /edit settings/i }));
  };

  const savedObjectPermission = async (user: ReturnType<typeof userEvent.setup>) => {
    await user.click(screen.getByRole("button", { name: /save changes/i }));
    await waitFor(() => expect(networking.teamUpdateCall).toHaveBeenCalled());
    return vi.mocked(networking.teamUpdateCall).mock.calls[0][1].object_permission;
  };

  beforeEach(() => {
    seedDefaultMocks();
    authState.userRole = "Admin";
  });

  afterEach(() => {
    vi.clearAllMocks();
  });

  it.each([
    ["G7-stored-grant-left-alone-sends-no-key", { "srv-1": "deploy-bots" }, null, undefined],
    ["G8-grant-returned-to-default-sends-an-empty-map", { "srv-1": "deploy-bots" }, "Default profile", {}],
    ["U2-grant-changed-sends-the-whole-map", { "srv-1": "deploy-bots" }, "deploy-ci", { "srv-1": "deploy-ci" }],
  ])("%s", async (_row, stored, choose, expected) => {
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: ["srv-1"], mcp_auth_profiles: stored });

    expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
    if (choose !== null) {
      await user.click(screen.getByLabelText("deploy"));
      await user.click(await screen.findByRole("option", { name: choose }));
    }

    const saved = await savedObjectPermission(user);
    if (expected === undefined) expect(saved).not.toHaveProperty("mcp_auth_profiles");
    else expect(saved.mcp_auth_profiles).toEqual(expected);
  });

  it("U2-picker-per-toolset-server", async () => {
    mockUseMCPToolsets.mockReturnValue({
      data: [{ toolset_id: "ts-1", toolset_name: "ts-1", tools: [{ server_id: "srv-1", tool_name: "ship" }] }],
      isLoading: false,
      isError: false,
    } as unknown as ReturnType<typeof useMCPToolsets>);
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_toolsets: ["ts-1"], mcp_auth_profiles: { "srv-1": "deploy-bots" } });

    expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
    expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
  });

  it("U2-no-picker-for-a-server-the-team-does-not-reach", async () => {
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: [] });

    expect(screen.queryByLabelText("deploy")).not.toBeInTheDocument();
    expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
  });

  it.each([
    { row: "U2-deselected-server-drops-its-grant-from-the-payload", role: "Admin", sent: {} },
    { row: "G7-team-admin-deselecting-a-server-sends-no-grant-key", role: "Internal User", sent: undefined },
  ])("$row", async ({ role, sent }) => {
    authState.userRole = role;
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: ["srv-1"], mcp_auth_profiles: { "srv-1": "deploy-bots" } });

    await user.click(screen.getByRole("button", { name: "deselect all mcp servers" }));

    const saved = await savedObjectPermission(user);
    if (sent === undefined) expect(saved).not.toHaveProperty("mcp_auth_profiles");
    else expect(saved.mcp_auth_profiles).toEqual(sent);
  });

  it("U2-team-picker-includes-allow-all-keys-servers", async () => {
    const user = userEvent.setup({ delay: null });
    await openEditor(
      user,
      { mcp_servers: [] },
      catalog.map((server) => ({ ...server, allow_all_keys: true })),
    );

    expect(await screen.findByLabelText("deploy")).toBeInTheDocument();
  });

  it("never sends back grants the proxy could not read, and says so", async () => {
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: ["srv-1"], mcp_auth_profiles: "unreadable" });

    expect(await screen.findAllByText(/could not be read/)).not.toHaveLength(0);
    expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
  });

  it("keeps a stored grant for a server missing from the loaded list when another grant is cleared", async () => {
    const user = userEvent.setup({ delay: null });
    const stored = { "srv-1": "deploy-bots", "srv-elsewhere": "ops" };
    await openEditor(user, { mcp_servers: ["srv-1"], mcp_auth_profiles: stored });

    await user.click(screen.getByRole("button", { name: "deselect all mcp servers" }));

    expect((await savedObjectPermission(user)).mcp_auth_profiles).toEqual({ "srv-elsewhere": "ops" });
  });

  describe("a server the team reaches only through a unified access group", () => {
    const openThroughGroup = async (user: ReturnType<typeof userEvent.setup>) => {
      mockUseAccessGroups.mockReturnValue({
        data: [{ access_group_id: "ag-1", access_group_name: "Group 1", access_mcp_server_ids: ["srv-1"] }],
        isLoading: false,
      } as unknown as ReturnType<typeof useAccessGroups>);
      mockUseMCPServers.mockReturnValue({ data: catalog, isLoading: false, isError: false } as unknown as ReturnType<
        typeof useMCPServers
      >);
      vi.mocked(networking.teamInfoCall).mockResolvedValue(
        createMockTeamData({
          access_group_ids: ["ag-1"],
          object_permission: { mcp_auth_profiles: { "srv-1": "deploy-bots" } },
        }) as unknown as TeamData,
      );
      vi.mocked(networking.teamUpdateCall).mockResolvedValue({ data: {}, team_id: "123" });
      renderWithProviders(<TeamInfoView {...props} />);
      await waitFor(() => expect(screen.queryAllByText("Test Team").length).toBeGreaterThan(0));
      await user.click(screen.getByRole("tab", { name: "Settings" }));
      await user.click(await screen.findByRole("button", { name: /edit settings/i }));
    };

    it("gets a picker row, and an unrelated save leaves its stored grant alone", async () => {
      const user = userEvent.setup({ delay: null });
      await openThroughGroup(user);

      expect(await screen.findByLabelText("deploy")).toHaveTextContent("deploy-bots");
      expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
    });

    it("loses its stored grant, which the proxy would refuse, once the group is removed", async () => {
      const user = userEvent.setup({ delay: null });
      await openThroughGroup(user);

      await user.click(screen.getByRole("button", { name: "remove first unified access group" }));

      expect((await savedObjectPermission(user)).mcp_auth_profiles).toEqual({});
    });
  });

  describe("a stored grant whose profile the server no longer lists", () => {
    const stored = { mcp_servers: ["srv-1"], mcp_auth_profiles: { "srv-1": "retired" } };
    const message = "This server's saved profile no longer exists. Choose another one before saving.";

    it("blocks the save and says so on its row", async () => {
      const user = userEvent.setup({ delay: null });
      await openEditor(user, stored);

      expect(await screen.findByText(message)).toBeInTheDocument();
      await user.click(screen.getByRole("button", { name: /save changes/i }));

      expect(networking.teamUpdateCall).not.toHaveBeenCalled();
    });

    it("saves once the admin picks one of the server's profiles", async () => {
      const user = userEvent.setup({ delay: null });
      await openEditor(user, stored);
      await user.click(await screen.findByLabelText("deploy"));
      await user.click(await screen.findByRole("option", { name: "deploy-ci" }));

      expect((await savedObjectPermission(user)).mcp_auth_profiles).toEqual({ "srv-1": "deploy-ci" });
    });

    it("does not stop a team admin who is not a proxy admin, who sees no picker", async () => {
      authState.userRole = "Internal User";
      const user = userEvent.setup({ delay: null });
      await openEditor(user, stored);

      expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
    });
  });

  it("G8-a-team-that-holds-no-grant-sends-no-key", async () => {
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: ["srv-1"] });

    expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
  });

  it("U2-hidden-from-a-team-admin-who-is-not-a-proxy-admin-and-sends-no-grant", async () => {
    authState.userRole = "Internal User";
    const user = userEvent.setup({ delay: null });
    await openEditor(user, { mcp_servers: ["srv-1"], mcp_auth_profiles: { "srv-1": "deploy-bots" } });

    expect(screen.queryByLabelText("deploy")).not.toBeInTheDocument();
    expect(await savedObjectPermission(user)).not.toHaveProperty("mcp_auth_profiles");
  });
});
