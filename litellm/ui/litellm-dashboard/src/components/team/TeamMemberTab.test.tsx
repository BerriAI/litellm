import { fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import { TeamData } from "./TeamInfo";
import TeamMembersComponent, { seedMemberBudgetFields } from "./TeamMemberTab";

vi.mock("@/app/(dashboard)/hooks/uiSettings/useUISettings", () => ({
  useUISettings: vi.fn(),
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: vi.fn(),
}));

const { POST } = vi.hoisted(() => ({ POST: vi.fn() }));
vi.mock("@/lib/http/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/http/api")>()),
  fetchClient: { POST },
}));

vi.mock("@/utils/roles", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/roles")>()),
  isUserTeamAdminForSingleTeam: vi.fn(() => false),
  isProxyAdminRole: vi.fn(() => false),
}));

import { useUISettings } from "@/app/(dashboard)/hooks/uiSettings/useUISettings";
import useAuthorized from "@/app/(dashboard)/hooks/useAuthorized";
import { isProxyAdminRole, isUserTeamAdminForSingleTeam } from "@/utils/roles";

const mockHandleMemberDelete = vi.fn();
const mockSetSelectedEditMember = vi.fn();
const mockSetIsEditMemberModalVisible = vi.fn();
const mockSetIsAddMemberModalVisible = vi.fn();
const mockOnMemberSpendReset = vi.fn();
const mockOnMemberBudgetReset = vi.fn();
const mockOnMemberKeysCreated = vi.fn();
const mockOnMembersAdded = vi.fn();

const budgetResetIso = "2026-07-15T12:00:00.000Z";

const createMockTeamData = (overrides: Partial<TeamData> = {}): TeamData => ({
  team_id: "team-123",
  team_info: {
    team_alias: "Test Team",
    team_id: "team-123",
    organization_id: null,
    admins: ["admin@test.com"],
    members: ["user1@test.com"],
    members_with_roles: [
      {
        user_id: "user1@test.com",
        user_email: "user1@test.com",
        role: "member",
      },
      {
        user_id: "user2@test.com",
        user_email: "user2@test.com",
        role: "admin",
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
  },
  keys: [],
  team_memberships: [
    {
      user_id: "user1@test.com",
      team_id: "team-123",
      budget_id: "budget1",
      budget_source: "custom",
      spend: 100.5,
      total_spend: 1538.2608,
      litellm_budget_table: {
        budget_id: "budget1",
        soft_budget: null,
        max_budget: 1000,
        max_parallel_requests: null,
        tpm_limit: 10000,
        rpm_limit: 100,
        model_max_budget: null,
        budget_duration: null,
        budget_reset_at: budgetResetIso,
      },
    },
  ],
  ...overrides,
});

describe("TeamMembersComponent", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(useUISettings).mockReturnValue({
      data: { values: { disable_team_admin_delete_team_user: false } },
      isLoading: false,
      isError: false,
      error: null,
      isSuccess: true,
      isFetching: false,
      refetch: vi.fn(),
    } as any);

    vi.mocked(useAuthorized).mockReturnValue({
      isLoading: false,
      isAuthorized: true,
      userId: "test-user-id",
      userRole: "Admin",
      accessToken: "test-token",
      token: "test-token",
      userEmail: "test@example.com",
      premiumUser: false,
      disabledPersonalKeyCreation: null,
      showSSOBanner: false,
    });
  });

  it("should render", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByRole("table")).toBeInTheDocument();
  });

  it("should render team members table with headers", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByRole("columnheader", { name: /user email/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /user id/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /team role/i })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /actions/i })).toBeInTheDocument();
  });

  it("should render team members data", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    // user1@test.com appears twice (User ID and User Email columns)
    expect(screen.getAllByText("user1@test.com").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("user2@test.com").length).toBeGreaterThanOrEqual(1);
    const table = screen.getByRole("table");
    expect(table).toHaveTextContent("member");
    expect(table).toHaveTextContent("admin");
  });

  it("clears the member search when a different team is shown", () => {
    const props = {
      canEditTeam: false,
      canCreateMemberKeys: false,
      handleMemberDelete: mockHandleMemberDelete,
      onMemberSpendReset: mockOnMemberSpendReset,
      onMemberBudgetReset: mockOnMemberBudgetReset,
      onMemberKeysCreated: mockOnMemberKeysCreated,
      onMembersAdded: mockOnMembersAdded,
      setSelectedEditMember: mockSetSelectedEditMember,
      setIsEditMemberModalVisible: mockSetIsEditMemberModalVisible,
      setIsAddMemberModalVisible: mockSetIsAddMemberModalVisible,
    };
    const { rerender } = renderWithProviders(<TeamMembersComponent teamData={createMockTeamData()} {...props} />);

    fireEvent.change(screen.getByTestId("datatable-search"), { target: { value: "user2" } });
    expect(screen.queryByText("user1@test.com")).not.toBeInTheDocument();

    const otherTeam = createMockTeamData({ team_id: "team-456" });
    rerender(<TeamMembersComponent teamData={otherTeam} {...props} />);

    expect(screen.getByTestId("datatable-search")).toHaveValue("");
    expect(screen.getAllByText("user1@test.com").length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText("user2@test.com").length).toBeGreaterThanOrEqual(1);
  });

  it("should render Add Member button", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("Add Member")).toBeInTheDocument();
  });

  it("should display dash when user email is null", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData({
          team_info: {
            ...createMockTeamData().team_info,
            members_with_roles: [
              {
                user_id: "user-without-email",
                user_email: null,
                role: "user",
              },
            ],
          },
        })}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getAllByText("-").length).toBeGreaterThanOrEqual(1);
  });

  it("should display Default Proxy Admin tag for default_user_id", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData({
          team_info: {
            ...createMockTeamData().team_info,
            members_with_roles: [
              {
                user_id: "default_user_id",
                user_email: "admin@proxy.com",
                role: "admin",
              },
            ],
          },
        })}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("Default Proxy Admin")).toBeInTheDocument();
  });

  it("should display spend and rate limits for member with membership", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("$100.50")).toBeInTheDocument();
    expect(screen.getByText("$1,538.26")).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "$100.50" })).toHaveClass("text-right");
    expect(screen.getByRole("columnheader", { name: /^Team Member Budget \(USD\)/ })).toHaveClass("text-right");
    expect(screen.getByRole("columnheader", { name: "User Email" })).not.toHaveClass("text-right");
    expect(screen.getByText(/100 RPM/)).toBeInTheDocument();
    expect(screen.getByText(/10000 TPM/)).toBeInTheDocument();
  });

  it("should display the budget reset date for member with a budget reset", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("Jul 15, 2026 12:00 UTC")).toBeInTheDocument();
  });

  it("shows the budget period date range instead of a bare reset date when the duration is known", () => {
    const teamData = createMockTeamData();
    teamData.team_memberships[0].litellm_budget_table!.budget_duration = "30d";
    renderWithProviders(
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByRole("columnheader", { name: /^Budget Period/ })).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: /^Current Period Spend \(USD\)/ })).toBeInTheDocument();
    expect(screen.getByText("Jun 15, 2026 12:00 - Jul 15, 2026 12:00 UTC")).toBeInTheDocument();
    expect(screen.queryByText("Jul 15, 2026 12:00 UTC")).not.toBeInTheDocument();
    expect(screen.queryByText(/cycle/i)).not.toBeInTheDocument();
  });

  it("shows Never resets for a member whose budget has no reset window", () => {
    const teamData = createMockTeamData();
    teamData.team_memberships[0].litellm_budget_table!.budget_reset_at = null;
    renderWithProviders(
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.queryByText("Jul 15, 2026 12:00 UTC")).not.toBeInTheDocument();
    expect(screen.getAllByText("Never resets").length).toBeGreaterThan(0);
  });

  it("shows Unknown for a member whose budget has a duration but no scheduled reset yet", () => {
    const teamData = createMockTeamData();
    teamData.team_memberships[0].litellm_budget_table!.budget_duration = "30d";
    teamData.team_memberships[0].litellm_budget_table!.budget_reset_at = null;
    renderWithProviders(
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("Unknown")).toBeInTheDocument();
  });

  it("shows each member the values from its own membership row", () => {
    const baseMembership = createMockTeamData().team_memberships[0];
    const teamData = createMockTeamData({
      team_memberships: [
        {
          ...baseMembership,
          spend: 1.25,
          total_spend: 10,
          litellm_budget_table: { ...baseMembership.litellm_budget_table, max_budget: 250 },
        },
        {
          ...baseMembership,
          user_id: "user2@test.com",
          spend: 7.5,
          total_spend: 20,
          litellm_budget_table: {
            ...baseMembership.litellm_budget_table,
            max_budget: 2500,
            rpm_limit: 7,
            tpm_limit: 70,
          },
        },
      ],
    });

    renderWithProviders(
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    const user1Row = screen.getByRole("row", { name: /user1@test\.com/ });
    expect(within(user1Row).getByText("$1.25")).toBeInTheDocument();
    expect(within(user1Row).getByText("$10.00")).toBeInTheDocument();
    expect(within(user1Row).getByText("$250.00")).toBeInTheDocument();
    expect(within(user1Row).getByText("100 RPM / 10000 TPM")).toBeInTheDocument();

    const user2Row = screen.getByRole("row", { name: /user2@test\.com/ });
    expect(within(user2Row).getByText("$7.50")).toBeInTheDocument();
    expect(within(user2Row).getByText("$20.00")).toBeInTheDocument();
    expect(within(user2Row).getByText("$2,500.00")).toBeInTheDocument();
    expect(within(user2Row).getByText("7 RPM / 70 TPM")).toBeInTheDocument();
  });

  it("shows a member's new spend and budget once the team is refetched", () => {
    const baseMembership = createMockTeamData().team_memberships[0];
    const teamWith = (spend: number, maxBudget: number) =>
      createMockTeamData({
        team_memberships: [
          {
            ...baseMembership,
            spend,
            litellm_budget_table: { ...baseMembership.litellm_budget_table, max_budget: maxBudget },
          },
        ],
      });
    const renderTab = (teamData: TeamData) => (
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />
    );

    const { rerender } = renderWithProviders(renderTab(teamWith(1.25, 250)));
    rerender(renderTab(teamWith(3.5, 400)));

    const row = screen.getByRole("row", { name: /user1@test\.com/ });
    expect(within(row).getByText("$3.50")).toBeInTheDocument();
    expect(within(row).getByText("$400.00")).toBeInTheDocument();
    expect(within(row).queryByText("$1.25")).not.toBeInTheDocument();
  });

  it("should display formatted budget and Unlimited for member with no budget", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("$1,000.00")).toBeInTheDocument();
    expect(screen.getByText("Unlimited")).toBeInTheDocument();
  });

  it("should display No Limits for rate limits when member has no limits", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getByText("No Limits")).toBeInTheDocument();
  });

  it("should call setIsEditMemberModalVisible and setSelectedEditMember when edit button is clicked", async () => {
    const user = userEvent.setup();
    vi.mocked(isProxyAdminRole).mockReturnValue(true);
    vi.mocked(isUserTeamAdminForSingleTeam).mockReturnValue(false);

    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    const editButtons = screen.getAllByTestId("edit-member");
    await user.click(editButtons[0]);

    expect(mockSetIsEditMemberModalVisible).toHaveBeenCalledWith(true);
    expect(mockSetSelectedEditMember).toHaveBeenCalled();
  });

  it("keeps a member's stored 0 limits as 0 in the table and in the edit payload, never unlimited", async () => {
    const user = userEvent.setup();
    vi.mocked(isProxyAdminRole).mockReturnValue(true);
    const baseTeamData = createMockTeamData();
    const teamData = {
      ...baseTeamData,
      team_memberships: baseTeamData.team_memberships.map((membership, index) =>
        index === 0
          ? {
              ...membership,
              litellm_budget_table: { ...membership.litellm_budget_table, max_budget: 0, tpm_limit: 0, rpm_limit: 0 },
            }
          : membership,
      ),
    };

    renderWithProviders(
      <TeamMembersComponent
        teamData={teamData}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    const memberRow = screen.getByRole("row", { name: /user1@test\.com/ });
    expect(within(memberRow).getByText("0 RPM / 0 TPM")).toBeInTheDocument();
    expect(within(memberRow).queryByText("No Limits")).not.toBeInTheDocument();

    await user.click(within(memberRow).getByTestId("edit-member"));

    const zeroLimitsMember = { user_id: "user1@test.com", max_budget_in_team: 0, tpm_limit: 0, rpm_limit: 0 };
    expect(mockSetSelectedEditMember).toHaveBeenCalledWith(expect.objectContaining(zeroLimitsMember));
  });

  it("seeds the edit payload with the stored temporary budget increase and expiry, keeping a 0 increase as 0", () => {
    const budget = {
      ...createMockTeamData().team_memberships[0].litellm_budget_table,
      temp_budget_increase: 0,
      temp_budget_expiry: "2030-01-02T03:04:00Z",
    };

    const seeded = {
      user_id: "user1@test.com",
      role: "member",
      max_budget_in_team: 1000,
      tpm_limit: 10000,
      rpm_limit: 100,
      budget_duration: null,
      allowed_models: [],
      temp_budget_increase: 0,
      temp_budget_expiry: "2030-01-02T03:04:00Z",
      model_max_budget: null,
    };
    expect(seedMemberBudgetFields({ user_id: "user1@test.com", role: "member" }, budget)).toStrictEqual(seeded);
  });

  it("seeds the team's default per-model budget when the member has no per-model override", () => {
    const teamDefault = { "gpt-4o": { max_budget: 10, budget_duration: "30d" } };
    const ownRowWithoutModelCaps = {
      ...createMockTeamData().team_memberships[0].litellm_budget_table,
      model_max_budget: {},
    };
    const memberOverride = { "gpt-4o": { max_budget: 2.5, budget_duration: "7d" } };
    const ownRowWithModelCaps = { ...ownRowWithoutModelCaps, model_max_budget: memberOverride };

    expect(
      seedMemberBudgetFields({ user_id: "u", role: "user" }, ownRowWithoutModelCaps, teamDefault).model_max_budget,
    ).toBe(teamDefault);
    expect(seedMemberBudgetFields({ user_id: "u", role: "user" }, undefined, teamDefault).model_max_budget).toBe(
      teamDefault,
    );
    expect(
      seedMemberBudgetFields({ user_id: "u", role: "user" }, ownRowWithModelCaps, teamDefault).model_max_budget,
    ).toBe(memberOverride);
  });

  it("seeds null temporary budget fields for a member without a budget row", () => {
    expect(seedMemberBudgetFields({ user_id: "user2@test.com", role: "admin" }, undefined)).toMatchObject({
      max_budget_in_team: null,
      temp_budget_increase: null,
      temp_budget_expiry: null,
    });
  });

  it("should offer bulk add only to people who can edit the team", () => {
    const props = {
      teamData: createMockTeamData(),
      canCreateMemberKeys: false,
      handleMemberDelete: mockHandleMemberDelete,
      onMemberSpendReset: mockOnMemberSpendReset,
      onMemberBudgetReset: mockOnMemberBudgetReset,
      onMemberKeysCreated: mockOnMemberKeysCreated,
      onMembersAdded: mockOnMembersAdded,
      setSelectedEditMember: mockSetSelectedEditMember,
      setIsEditMemberModalVisible: mockSetIsEditMemberModalVisible,
      setIsAddMemberModalVisible: mockSetIsAddMemberModalVisible,
    };
    const { rerender } = renderWithProviders(<TeamMembersComponent {...props} canEditTeam={false} />);

    expect(screen.queryByRole("button", { name: "Bulk add members" })).not.toBeInTheDocument();

    rerender(<TeamMembersComponent {...props} canEditTeam={true} />);

    expect(screen.getByRole("button", { name: "Bulk add members" })).toBeInTheDocument();
  });

  it("should call setIsAddMemberModalVisible when Add Member button is clicked", async () => {
    const user = userEvent.setup();

    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    const addButton = screen.getByRole("button", { name: /^add member$/i });
    await user.click(addButton);

    expect(mockSetIsAddMemberModalVisible).toHaveBeenCalledWith(true);
  });

  it("should hide delete button when disable_team_admin_delete_team_user is true and user is team admin", () => {
    vi.mocked(isProxyAdminRole).mockReturnValue(false);
    vi.mocked(isUserTeamAdminForSingleTeam).mockReturnValue(true);
    vi.mocked(useUISettings).mockReturnValue({
      data: { values: { disable_team_admin_delete_team_user: true } },
      isLoading: false,
      isError: false,
      error: null,
      isSuccess: true,
      isFetching: false,
      refetch: vi.fn(),
    } as any);

    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.queryByTestId("delete-member")).not.toBeInTheDocument();
    expect(screen.getAllByTestId("edit-member")).toHaveLength(2);
  });

  it("should show delete button for proxy admin when canEditTeam is true", () => {
    vi.mocked(isProxyAdminRole).mockReturnValue(true);
    vi.mocked(isUserTeamAdminForSingleTeam).mockReturnValue(false);

    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={true}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.getAllByTestId("delete-member")).toHaveLength(2);
    expect(screen.getAllByTestId("edit-member")).toHaveLength(2);
  });

  it("should hide action buttons when canEditTeam is false", () => {
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={false}
        canCreateMemberKeys={false}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

    expect(screen.queryByTestId("edit-member")).not.toBeInTheDocument();
    expect(screen.queryByTestId("delete-member")).not.toBeInTheDocument();
  });

  describe("reset spend", () => {
    const renderEditableTab = () =>
      renderWithProviders(
        <TeamMembersComponent
          teamData={createMockTeamData()}
          canEditTeam={true}
          canCreateMemberKeys={true}
          handleMemberDelete={mockHandleMemberDelete}
          onMemberSpendReset={mockOnMemberSpendReset}
          onMemberBudgetReset={mockOnMemberBudgetReset}
          onMemberKeysCreated={mockOnMemberKeysCreated}
          onMembersAdded={mockOnMembersAdded}
          setSelectedEditMember={mockSetSelectedEditMember}
          setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
          setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
        />,
      );

    it("resets the member's current period spend to $0 after confirming, then refreshes the team", async () => {
      const user = userEvent.setup();
      POST.mockResolvedValue({ data: {} });
      renderEditableTab();

      const memberRow = screen.getByRole("row", { name: /user1@test\.com/ });
      await user.click(within(memberRow).getByTestId("reset-member-spend"));

      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Spend" });
      expect(dialog).toHaveTextContent("user1@test.com");
      expect(dialog).toHaveTextContent("$100.5000");
      expect(POST).not.toHaveBeenCalled();

      await user.click(within(dialog).getByRole("button", { name: "Reset" }));

      await waitFor(() => expect(mockOnMemberSpendReset).toHaveBeenCalledTimes(1));
      expect(POST).toHaveBeenCalledExactlyOnceWith("/team/{team_id}/member/{user_id}/reset_spend", {
        params: { path: { team_id: "team-123", user_id: "user1@test.com" } },
        body: { reset_to: 0 },
      });
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    it("keeps the dialog open and does not refresh the team when the reset fails", async () => {
      const user = userEvent.setup();
      POST.mockRejectedValue(new Error("Cannot reset your own spend. Ask a proxy admin."));
      renderEditableTab();

      await user.click(within(screen.getByRole("row", { name: /user1@test\.com/ })).getByTestId("reset-member-spend"));
      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Spend" });
      await user.click(within(dialog).getByRole("button", { name: "Reset" }));

      await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
      expect(mockOnMemberSpendReset).not.toHaveBeenCalled();
      expect(screen.getByRole("dialog", { name: "Reset Team Member Spend" })).toBeInTheDocument();
    });

    it("does not call the API when the dialog is cancelled", async () => {
      const user = userEvent.setup();
      renderEditableTab();

      await user.click(within(screen.getByRole("row", { name: /user1@test\.com/ })).getByTestId("reset-member-spend"));
      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Spend" });
      await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      expect(POST).not.toHaveBeenCalled();
    });

    it("disables the reset with a reason on members that have no current period spend", async () => {
      const user = userEvent.setup();
      renderEditableTab();

      const resetButton = within(screen.getByRole("row", { name: /user2@test\.com/ })).getByTestId(
        "reset-member-spend",
      );
      await user.hover(resetButton);
      expect(await screen.findByText("No current period spend to reset")).toBeInTheDocument();

      await user.click(resetButton);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    it("disables the reset with a reason on the caller's own row for a team admin, since the backend rejects it", async () => {
      const user = userEvent.setup();
      vi.mocked(useAuthorized).mockReturnValue({ userId: "user1@test.com", userRole: "Internal User" } as never);
      vi.mocked(isProxyAdminRole).mockReturnValue(false);
      renderEditableTab();

      const resetButton = within(screen.getByRole("row", { name: /user1@test\.com/ })).getByTestId(
        "reset-member-spend",
      );
      await user.hover(resetButton);
      expect(await screen.findByText("Ask a proxy admin to reset your own spend")).toBeInTheDocument();

      await user.click(resetButton);
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    it("allows the reset on the caller's own row for a proxy admin", async () => {
      const user = userEvent.setup();
      vi.mocked(useAuthorized).mockReturnValue({ userId: "user1@test.com", userRole: "Admin" } as never);
      vi.mocked(isProxyAdminRole).mockReturnValue(true);
      renderEditableTab();

      await user.click(within(screen.getByRole("row", { name: /user1@test\.com/ })).getByTestId("reset-member-spend"));

      expect(await screen.findByRole("dialog", { name: "Reset Team Member Spend" })).toHaveTextContent(
        "user1@test.com",
      );
    });
  });

  describe("budget source", () => {
    const teamDataWithDefault = () => {
      const base = createMockTeamData();
      return createMockTeamData({
        team_info: {
          ...base.team_info,
          team_member_budget_table: { max_budget: 25, budget_duration: null, tpm_limit: null, rpm_limit: null },
        },
        team_memberships: [
          base.team_memberships[0],
          {
            user_id: "user2@test.com",
            team_id: "team-123",
            budget_id: "team-default-budget",
            budget_source: "team_default",
            spend: 0,
            total_spend: null,
            litellm_budget_table: {
              budget_id: "team-default-budget",
              soft_budget: null,
              max_budget: 25,
              max_parallel_requests: null,
              tpm_limit: null,
              rpm_limit: null,
              model_max_budget: null,
              budget_duration: null,
              budget_reset_at: null,
            },
          },
        ],
      });
    };

    const renderTab = (teamData: TeamData, canEditTeam = true) =>
      renderWithProviders(
        <TeamMembersComponent
          teamData={teamData}
          canEditTeam={canEditTeam}
          canCreateMemberKeys={canEditTeam}
          handleMemberDelete={mockHandleMemberDelete}
          onMemberSpendReset={mockOnMemberSpendReset}
          onMemberBudgetReset={mockOnMemberBudgetReset}
          onMemberKeysCreated={mockOnMemberKeysCreated}
          onMembersAdded={mockOnMembersAdded}
          setSelectedEditMember={mockSetSelectedEditMember}
          setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
          setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
        />,
      );

    it("labels each member's budget as Custom or Team default and shows the team amount for inherited members", () => {
      renderTab(teamDataWithDefault());

      const customRow = screen.getByRole("row", { name: /user1@test\.com/ });
      const inheritedRow = screen.getByRole("row", { name: /user2@test\.com/ });
      expect(within(customRow).getByTestId("member-budget-source")).toHaveTextContent("Custom");
      expect(customRow).toHaveTextContent("$1,000.00");
      expect(within(inheritedRow).getByTestId("member-budget-source")).toHaveTextContent("Team default");
      expect(inheritedRow).toHaveTextContent("$25.00");
    });

    it("caps a Custom member at the team default when the private row has no budget limit", () => {
      const base = createMockTeamData();
      renderTab(
        createMockTeamData({
          team_info: {
            ...base.team_info,
            team_member_budget_table: { max_budget: 20, budget_duration: null, tpm_limit: null, rpm_limit: null },
          },
          team_memberships: [
            {
              user_id: "user2@test.com",
              team_id: "team-123",
              budget_id: "budget2",
              budget_source: "custom",
              spend: 0,
              total_spend: 0,
              litellm_budget_table: {
                budget_id: "budget3",
                soft_budget: null,
                max_budget: null,
                max_parallel_requests: null,
                tpm_limit: null,
                rpm_limit: 100,
                model_max_budget: null,
                budget_duration: null,
                budget_reset_at: null,
              },
            },
          ],
        }),
      );

      const row = screen.getByRole("row", { name: /user2@test\.com/ });
      expect(within(row).getByTestId("member-budget-source")).toHaveTextContent("Custom");
      expect(row).toHaveTextContent("$20.00");
      expect(row).not.toHaveTextContent("Unlimited");
    });

    it("shows no source label for a member with neither a custom nor a team budget", () => {
      renderTab(createMockTeamData({ team_memberships: [] }));

      expect(screen.queryByTestId("member-budget-source")).not.toBeInTheDocument();
      expect(screen.queryByTestId("reset-member-budget")).not.toBeInTheDocument();
    });

    it("only offers Use team default on customized members, and only to editors", () => {
      const { unmount } = renderTab(teamDataWithDefault());

      expect(
        within(screen.getByRole("row", { name: /user1@test\.com/ })).getByTestId("reset-member-budget"),
      ).toBeVisible();
      expect(
        within(screen.getByRole("row", { name: /user2@test\.com/ })).queryByTestId("reset-member-budget"),
      ).not.toBeInTheDocument();

      unmount();
      renderTab(teamDataWithDefault(), false);
      expect(screen.queryByTestId("reset-member-budget")).not.toBeInTheDocument();
    });

    it("puts the member back on the team default after confirming, then refreshes the team", async () => {
      const user = userEvent.setup();
      POST.mockResolvedValue({ data: {} });
      renderTab(teamDataWithDefault());

      await user.click(screen.getByTestId("reset-member-budget"));

      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Budget" });
      expect(dialog).toHaveTextContent("user1@test.com");
      expect(dialog).toHaveTextContent("team default of $25.00");
      expect(dialog).toHaveTextContent("Custom budget: $1,000.00");
      expect(POST).not.toHaveBeenCalled();

      await user.click(within(dialog).getByRole("button", { name: "Use team default" }));

      await waitFor(() => expect(mockOnMemberBudgetReset).toHaveBeenCalledTimes(1));
      expect(POST).toHaveBeenCalledExactlyOnceWith("/team/{team_id}/member/{user_id}/reset_budget", {
        params: { path: { team_id: "team-123", user_id: "user1@test.com" } },
      });
      expect(mockOnMemberSpendReset).not.toHaveBeenCalled();
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });

    it("keeps the dialog open and does not refresh the team when the reset fails", async () => {
      const user = userEvent.setup();
      POST.mockRejectedValue(new Error("Team admin cannot reset budgets"));
      renderTab(teamDataWithDefault());

      await user.click(screen.getByTestId("reset-member-budget"));
      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Budget" });
      await user.click(within(dialog).getByRole("button", { name: "Use team default" }));

      await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
      expect(mockOnMemberBudgetReset).not.toHaveBeenCalled();
      expect(screen.getByRole("dialog", { name: "Reset Team Member Budget" })).toBeInTheDocument();
    });

    it("does not call the API when the dialog is cancelled", async () => {
      const user = userEvent.setup();
      renderTab(teamDataWithDefault());

      await user.click(screen.getByTestId("reset-member-budget"));
      const dialog = await screen.findByRole("dialog", { name: "Reset Team Member Budget" });
      await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

      await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
      expect(POST).not.toHaveBeenCalled();
    });
  });
});

describe("TeamMemberTab bulk key creation", () => {
  const renderTab = (canCreateMemberKeys: boolean) =>
    renderWithProviders(
      <TeamMembersComponent
        teamData={createMockTeamData()}
        canEditTeam={true}
        canCreateMemberKeys={canCreateMemberKeys}
        handleMemberDelete={mockHandleMemberDelete}
        onMemberSpendReset={mockOnMemberSpendReset}
        onMemberBudgetReset={mockOnMemberBudgetReset}
        onMemberKeysCreated={mockOnMemberKeysCreated}
        onMembersAdded={mockOnMembersAdded}
        setSelectedEditMember={mockSetSelectedEditMember}
        setIsEditMemberModalVisible={mockSetIsEditMemberModalVisible}
        setIsAddMemberModalVisible={mockSetIsAddMemberModalVisible}
      />,
    );

  it("offers bulk key creation to a team or proxy admin and opens the form for this team", async () => {
    renderTab(true);

    await userEvent.setup().click(screen.getByRole("button", { name: "Create keys for members" }));

    expect(await screen.findByRole("heading", { name: "Create a key for every member" })).toBeInTheDocument();
  });

  it("hides bulk key creation from an editor the bulk route would refuse, such as an organization admin", () => {
    renderTab(false);

    expect(screen.getByText("Add Member")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Create keys for members" })).not.toBeInTheDocument();
  });
});
