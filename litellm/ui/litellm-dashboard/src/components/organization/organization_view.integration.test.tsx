import React from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { I18nextProvider } from "react-i18next";
import userEvent from "@testing-library/user-event";
import { QueryClientProvider } from "@tanstack/react-query";
import { NuqsTestingAdapter, type OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { vi, test, expect, beforeEach, describe, type Mock } from "vitest";
import { renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import OrganizationInfoView from "./organization_view";
import { organizationMemberAddCall, userFilterUICall } from "../networking";
import { useOrganization } from "@/app/(dashboard)/hooks/organizations/useOrganizations";
import { useUserLookup } from "@/app/(dashboard)/hooks/users/useUsers";
import i18n from "@/i18n/i18n";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

vi.mock("next/navigation", () => ({
  useRouter: () => ({ push: vi.fn() }),
  usePathname: () => "/organizations",
  useSearchParams: () => new URLSearchParams(window.location.search),
}));

// Mock networking calls used by the component's mutation handlers.
vi.mock("../networking", () => {
  return {
    __esModule: true,
    organizationMemberAddCall: vi.fn(),
    organizationMemberUpdateCall: vi.fn(),
    organizationMemberDeleteCall: vi.fn(),
    userFilterUICall: vi.fn().mockResolvedValue([]),
    serverRootPath: "",
  };
});

// Mock the React Query hook the component now reads org data from. The component
// also imports organizationKeys (used inside mutation handlers for invalidation),
// so provide a stub shape here too.
vi.mock("@/app/(dashboard)/hooks/organizations/useOrganizations", () => ({
  useOrganization: vi.fn(),
  organizationKeys: {
    all: ["organizations"],
    list: () => ["organizations", "list", { params: {} }],
    detail: (id: string) => ["organizations", "detail", id],
  },
}));

vi.mock("@/app/(dashboard)/hooks/users/useUsers", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/app/(dashboard)/hooks/users/useUsers")>();
  return { ...actual, useUserLookup: vi.fn() };
});

const mockUseOrganization = vi.mocked(useOrganization);
const mockUseUserLookup = vi.mocked(useUserLookup);

// Mock noisy/heavy child components to keep this test focused on render
vi.mock("../object_permissions_view", () => ({
  __esModule: true,
  default: () => <div data-testid="object-permissions-view" />,
}));
vi.mock("../team/edit_membership", () => ({
  __esModule: true,
  default: () => null,
}));
vi.mock("../vector_store_management/VectorStoreSelector", () => ({
  __esModule: true,
  default: () => null,
}));
vi.mock("../mcp_server_management/MCPServerSelector", () => ({
  __esModule: true,
  default: () => null,
}));
const mockUseTeamsData = {
  data: [
    {
      team_id: "team_123",
      team_alias: "Engineering Team",
    },
    {
      team_id: "team_456",
      team_alias: "Marketing Team",
    },
  ],
};

const mockUseTeams = vi.fn(() => mockUseTeamsData);

vi.mock("@/app/(dashboard)/hooks/teams/useTeams", () => ({
  useTeams: () => mockUseTeams(),
  useTeam: () => ({ data: undefined }),
}));

const mockOrg = {
  organization_alias: "Acme Corp",
  organization_id: "org_123",
  created_at: new Date().toISOString(),
  updated_at: new Date().toISOString(),
  created_by: "admin@example.com",
  spend: 0,
  models: ["gpt-4o-mini"],
  litellm_budget_table: {
    tpm_limit: null,
    rpm_limit: null,
    max_budget: 1000,
    budget_duration: "30d",
    max_parallel_requests: null,
  },
  object_permission: {},
  members: [],
  teams: [],
  metadata: null,
};

beforeEach(() => {
  mockUseOrganization.mockReset();
  mockUseUserLookup.mockReturnValue({ data: null } as ReturnType<typeof useUserLookup>);
});

test("renders organization view after loading data", async () => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as any);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  const [orgName] = await screen.findAllByText("Acme Corp");
  expect(orgName).toBeInTheDocument();
});

test("updates organization dates when the dashboard language changes", async () => {
  const locale = i18n.cloneInstance({ lng: "en", forkResourceStore: true });
  locale.addResourceBundle("zh-CN", "translation", {});
  const created = new Date(2026, 10, 27, 13, 45);
  const updated = new Date(2026, 11, 12, 13, 45);
  const org = { ...mockOrg, created_at: created.toISOString(), updated_at: updated.toISOString() };
  mockUseOrganization.mockReturnValue({ data: org, isLoading: false } as ReturnType<typeof useOrganization>);

  renderWithProviders(
    <I18nextProvider i18n={locale}>
      <OrganizationInfoView
        organizationId="org_123"
        onClose={() => {}}
        accessToken="test-token"
        is_org_admin={false}
        is_proxy_admin={false}
        userModels={[]}
      />
    </I18nextProvider>,
  );

  const hasDate = (date: string) => (text: string) => text.includes(date);
  expect(screen.getByText(hasDate(created.toLocaleDateString()))).toBeInTheDocument();
  await act(() => locale.changeLanguage("zh-CN"));
  expect(screen.getByText(hasDate("2026年11月27日"))).toBeInTheDocument();
  expect(screen.getByText(hasDate("2026年12月12日"))).toBeInTheDocument();
  await act(() => locale.changeLanguage("en"));
  expect(screen.getByText(hasDate(created.toLocaleDateString()))).toBeInTheDocument();
});

test("shows the creator alias as a link to the user page", async () => {
  mockUseOrganization.mockReturnValue({
    data: { ...mockOrg, created_by: "org-user-1" },
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  mockUseUserLookup.mockReturnValue({
    data: { user_alias: "Alice", user_email: "alice@example.com" },
  } as ReturnType<typeof useUserLookup>);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  expect(await screen.findByRole("link", { name: "Alice" })).toHaveAttribute(
    "href",
    expect.stringContaining("/users?user=org-user-1"),
  );
});

test("should display empty state when organization has no members", async () => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as any);

  const user = userEvent.setup();
  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await waitFor(() => {
    expect(screen.getByText("Acme Corp")).toBeInTheDocument();
  });

  await user.click(screen.getByRole("tab", { name: "Members" }));

  await waitFor(() => {
    expect(screen.getByText("No members found")).toBeInTheDocument();
  });
});

test("shows the saved organization member role as a translated label", async () => {
  mockUseOrganization.mockReturnValue({
    data: { ...mockOrg, members: [{ user_id: "viewer-1", user_role: "internal_user_viewer" }] },
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  renderWithProviders(renderOrgView(), { searchParams: "?org=org_123&org_tab=members" });

  expect(screen.getByRole("cell", { name: "Internal User Viewer" })).toBeInTheDocument();
});

test("labels the default and available roles in Add Organization Member", async () => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as ReturnType<typeof useOrganization>);
  const user = userEvent.setup();
  renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=members" });

  await user.click(screen.getByRole("button", { name: /add member/i }));
  const role = screen.getByRole("combobox", { name: "Member Role" });
  expect(role).toHaveTextContent("Internal User");
  await user.click(role);
  expect(screen.getByRole("option", { name: /^Org Admin/ })).toBeInTheDocument();
  expect(screen.getByRole("option", { name: /^Internal User Viewer/ })).toBeInTheDocument();
});

const alreadyMember = new ApiError("User is already a member of this organization", 400, {
  error: { type: "organization_member_already_in_organization", code: "400" },
});

test.each([
  { name: "the proxy's own error when a member is refused", error: alreadyMember, shown: alreadyMember },
  {
    name: "the generic error when the proxy fails",
    error: new ApiError("Internal Server Error, connection lost", 500, {}),
    shown: "Failed to add organization member",
  },
  {
    name: "the generic error when a gateway refuses with its own page",
    error: new ApiError("<html>403 Forbidden</html>", 403, "<html>403 Forbidden</html>"),
    shown: "Failed to add organization member",
  },
  {
    name: "the generic error when the proxy is unreachable",
    error: new TypeError("Failed to fetch"),
    shown: "Failed to add organization member",
  },
])("shows $name on adding a member", async ({ error, shown }) => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as ReturnType<typeof useOrganization>);
  vi.mocked(userFilterUICall).mockResolvedValueOnce([{ user_id: "u-1", user_email: "picked@example.com" }] as never);
  vi.mocked(organizationMemberAddCall).mockRejectedValueOnce(error);
  const user = userEvent.setup();
  renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=members" });

  await user.click(screen.getByRole("button", { name: /add member/i }));
  const dialog = within(screen.getByRole("dialog"));
  await user.type(within(dialog.getByTestId("member-email-search")).getByRole("combobox"), "pick");
  await user.click(await screen.findByRole("option", { name: "picked@example.com" }, { timeout: 3000 }));
  await user.click(dialog.getByRole("button", { name: /add member/i }));

  await waitFor(() => expect(toast.fromError).toHaveBeenLastCalledWith(shown));
});

test("keeps the members pager on its page when an admin opens a member's edit dialog", async () => {
  const members = Array.from({ length: 30 }, (_, index) => ({
    user_id: `user${index + 1}`,
    user_email: `user${index + 1}@example.com`,
    user_role: "internal_user",
    spend: 0,
    user: { user_alias: `alias${String(index + 1).padStart(2, "0")}` },
  }));
  mockUseOrganization.mockReturnValue({ data: { ...mockOrg, members }, isLoading: false } as unknown as ReturnType<
    typeof useOrganization
  >);

  const user = userEvent.setup();
  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={true}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await user.click(screen.getByRole("tab", { name: "Members" }));
  await user.click(screen.getByTestId("pagination-next"));
  expect(screen.getByText("Showing 26-30 of 30")).toBeInTheDocument();

  await user.click(within(screen.getByRole("row", { name: /alias27/ })).getByTestId("edit-member"));

  expect(screen.getByText("Showing 26-30 of 30")).toBeInTheDocument();
});

test("removes an organization member only after the admin types the member's email to confirm", async () => {
  const { organizationMemberDeleteCall } = await import("../networking");
  const deleteCall = vi.mocked(organizationMemberDeleteCall);
  deleteCall.mockReset();
  deleteCall.mockResolvedValue(undefined);
  mockUseOrganization.mockReturnValue({
    data: { ...mockOrg, members: [{ user_id: "user-1", user_email: "alice@example.com", user_role: "internal_user" }] },
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  const user = userEvent.setup();
  renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=members" });

  await user.click(screen.getByTestId("delete-member"));

  const dialog = screen.getByRole("dialog", { name: "Remove Organization Member" });
  expect(dialog).toHaveTextContent("deletes the keys they own on those teams");
  const confirm = within(dialog).getByRole("button", { name: "Delete" });
  expect(confirm).toBeDisabled();
  expect(deleteCall).not.toHaveBeenCalled();

  fireEvent.change(within(dialog).getByPlaceholderText("alice@example.com"), {
    target: { value: "alice@example.com" },
  });
  await user.click(confirm);

  expect(deleteCall).toHaveBeenCalledWith("test-token", "org_123", "user-1");
  await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
});

test("leaves the organization member in place when the admin cancels the removal", async () => {
  const { organizationMemberDeleteCall } = await import("../networking");
  const deleteCall = vi.mocked(organizationMemberDeleteCall);
  deleteCall.mockReset();
  mockUseOrganization.mockReturnValue({
    data: { ...mockOrg, members: [{ user_id: "user-1", user_role: "internal_user" }] },
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  const user = userEvent.setup();
  renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=members" });

  await user.click(screen.getByTestId("delete-member"));
  const dialog = screen.getByRole("dialog", { name: "Remove Organization Member" });
  expect(within(dialog).getByPlaceholderText("user-1")).toBeInTheDocument();
  await user.click(within(dialog).getByRole("button", { name: "Cancel" }));

  expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  expect(deleteCall).not.toHaveBeenCalled();
});

test("offers removal only for organization members that have a user id", async () => {
  const { organizationMemberDeleteCall } = await import("../networking");
  const deleteCall = vi.mocked(organizationMemberDeleteCall);
  deleteCall.mockReset();
  deleteCall.mockResolvedValue(undefined);
  mockUseOrganization.mockReturnValue({
    data: {
      ...mockOrg,
      members: [
        { user_id: null, user_email: "ghost@example.com", user_role: "internal_user" },
        { user_id: "user-1", user_email: "alice@example.com", user_role: "internal_user" },
      ],
    },
    isLoading: false,
  } as unknown as ReturnType<typeof useOrganization>);
  const user = userEvent.setup();
  renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=members" });

  expect(screen.getByText("ghost@example.com")).toBeInTheDocument();
  const deleteButtons = screen.getAllByTestId("delete-member");
  expect(deleteButtons).toHaveLength(1);

  await user.click(deleteButtons[0]);
  const dialog = screen.getByRole("dialog", { name: "Remove Organization Member" });
  fireEvent.change(within(dialog).getByPlaceholderText("alice@example.com"), {
    target: { value: "alice@example.com" },
  });
  await user.click(within(dialog).getByRole("button", { name: "Delete" }));

  expect(deleteCall).toHaveBeenCalledWith("test-token", "org_123", "user-1");
});

test("should display team aliases when teams are available", async () => {
  const orgWithTeams = {
    ...mockOrg,
    teams: [{ team_id: "team_123" }, { team_id: "team_456" }],
  };
  mockUseOrganization.mockReturnValue({ data: orgWithTeams, isLoading: false } as any);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await waitFor(() => {
    expect(screen.getByText("Engineering Team")).toBeInTheDocument();
    expect(screen.getByText("Marketing Team")).toBeInTheDocument();
  });
});

test("should display team ID as fallback when alias is not found", async () => {
  mockUseTeams.mockReturnValueOnce({
    data: [
      {
        team_id: "team_123",
        team_alias: "Engineering Team",
      },
    ],
  });

  const orgWithUnknownTeam = {
    ...mockOrg,
    teams: [{ team_id: "team_999" }],
  };
  mockUseOrganization.mockReturnValue({ data: orgWithUnknownTeam, isLoading: false } as any);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await waitFor(() => {
    expect(screen.getByText("team_999")).toBeInTheDocument();
  });
});

test("links each team badge to that team's detail page", async () => {
  const orgWithTeams = {
    ...mockOrg,
    teams: [{ team_id: "team_123" }, { team_id: "team_456" }],
  };
  mockUseOrganization.mockReturnValue({ data: orgWithTeams, isLoading: false } as any);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await waitFor(() => {
    expect(screen.getByRole("link", { name: "Engineering Team" })).toHaveAttribute(
      "href",
      expect.stringContaining("/teams?team=team_123"),
    );
    expect(screen.getByRole("link", { name: "Marketing Team" })).toHaveAttribute(
      "href",
      expect.stringContaining("/teams?team=team_456"),
    );
  });
});

test("model badges stay non-clickable", async () => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as any);

  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={false}
      userModels={[]}
    />,
  );

  await waitFor(() => {
    expect(screen.getByText("gpt-4o-mini")).toBeInTheDocument();
  });
  expect(screen.queryByRole("link", { name: "gpt-4o-mini" })).not.toBeInTheDocument();
});

test("should keep unsaved settings edits when switching tabs and back", async () => {
  mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as any);

  const user = userEvent.setup();
  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={true}
      userModels={[]}
    />,
  );

  await user.click(screen.getByRole("tab", { name: "Settings" }));
  await user.click(await screen.findByRole("button", { name: /Edit Settings/i }));

  const alias = await screen.findByLabelText(/Organization Name/i);
  await user.clear(alias);
  fireEvent.change(alias, { target: { value: "Renamed Org" } });
  expect(alias).toHaveValue("Renamed Org");

  await user.click(screen.getByRole("tab", { name: "Overview" }));
  await user.click(screen.getByRole("tab", { name: "Settings" }));

  expect(screen.getByLabelText(/Organization Name/i)).toHaveValue("Renamed Org");
});

test("renders a tpm/rpm limit of 0 as 0 in the overview and settings tabs, never as Unlimited", async () => {
  const zeroLimitOrg = {
    ...mockOrg,
    litellm_budget_table: { ...mockOrg.litellm_budget_table, tpm_limit: 0, rpm_limit: 0 },
  };
  mockUseOrganization.mockReturnValue({ data: zeroLimitOrg, isLoading: false } as unknown as ReturnType<
    typeof useOrganization
  >);

  const user = userEvent.setup();
  renderWithProviders(
    <OrganizationInfoView
      organizationId="org_123"
      onClose={() => {}}
      accessToken="test-token"
      is_org_admin={false}
      is_proxy_admin={true}
      userModels={[]}
    />,
  );

  const overview = await screen.findByRole("tabpanel", { name: "Overview" });
  expect(within(overview).getByText("TPM: 0")).toBeInTheDocument();
  expect(within(overview).getByText("RPM: 0")).toBeInTheDocument();

  await user.click(screen.getByRole("tab", { name: "Settings" }));
  const settings = await screen.findByRole("tabpanel", { name: "Settings" });
  expect(within(settings).getByText("TPM: 0")).toBeInTheDocument();
  expect(within(settings).getByText("RPM: 0")).toBeInTheDocument();
  expect(screen.queryByText("TPM: Unlimited")).not.toBeInTheDocument();
  expect(screen.queryByText("RPM: Unlimited")).not.toBeInTheDocument();
});

describe("S3 logging on the settings tab", () => {
  const s3Entry = { callback_name: "s3_v2", callback_type: "success", callback_vars: { s3_bucket_name: "org-logs" } };

  beforeEach(() => {
    mockUseOrganization.mockReturnValue({
      data: { ...mockOrg, metadata: { logging: [s3Entry] } },
      isLoading: false,
    } as unknown as ReturnType<typeof useOrganization>);
  });

  test("a proxy admin can edit it", () => {
    renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=settings" });

    expect(screen.getByText("org-logs")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Edit S3 Logging" })).toBeInTheDocument();
  });

  test("an open S3 editor does not carry over to another organization", async () => {
    const { rerender } = renderWithProviders(renderOrgView({ is_proxy_admin: true }), {
      searchParams: "?org=org_123&org_tab=settings",
    });
    await userEvent.click(screen.getByRole("button", { name: "Edit S3 Logging" }));
    expect(screen.getByLabelText("Bucket")).toHaveValue("org-logs");

    const otherEntry = { ...s3Entry, callback_vars: { s3_bucket_name: "other-org-logs" } };
    mockUseOrganization.mockReturnValue({
      data: { ...mockOrg, organization_id: "org_456", metadata: { logging: [otherEntry] } },
      isLoading: false,
    } as unknown as ReturnType<typeof useOrganization>);
    rerender(renderOrgView({ is_proxy_admin: true }));

    expect(screen.getByText("other-org-logs")).toBeInTheDocument();
    expect(screen.queryByLabelText("Bucket")).not.toBeInTheDocument();
  });

  test.each([{ is_org_admin: true }, { is_org_admin: false }])("everyone else sees it read only (%o)", (props) => {
    renderWithProviders(renderOrgView(props), { searchParams: "?org=org_123&org_tab=settings" });

    expect(screen.getByText("org-logs")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Edit S3 Logging" })).not.toBeInTheDocument();
  });
});

const renderOrgView = (props: { is_org_admin?: boolean; is_proxy_admin?: boolean } = {}) => (
  <OrganizationInfoView
    organizationId="org_123"
    onClose={() => {}}
    accessToken="test-token"
    is_org_admin={props.is_org_admin ?? false}
    is_proxy_admin={props.is_proxy_admin ?? false}
    userModels={[]}
  />
);

const lastSearchParams = (onUrlUpdate: Mock<OnUrlUpdateFunction>) => onUrlUpdate.mock.calls.at(-1)?.[0].searchParams;

describe("organization detail tab in the URL (?org_tab=)", () => {
  beforeEach(() => {
    mockUseOrganization.mockReturnValue({ data: mockOrg, isLoading: false } as unknown as ReturnType<
      typeof useOrganization
    >);
  });

  test("opens on the tab named by ?org_tab=", () => {
    renderWithProviders(renderOrgView(), { searchParams: "?org=org_123&org_tab=members" });

    expect(screen.getByRole("tab", { name: "Members" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("No members found")).toBeInTheDocument();
  });

  test("the settings deep link used by the list's Edit action opens the Settings tab", () => {
    renderWithProviders(renderOrgView({ is_proxy_admin: true }), { searchParams: "?org=org_123&org_tab=settings" });

    expect(screen.getByRole("tab", { name: "Settings" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByRole("button", { name: /Edit Settings/i })).toBeInTheDocument();
  });

  test("opens on Overview when the URL names no tab", () => {
    renderWithProviders(renderOrgView(), { searchParams: "?org=org_123" });

    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
  });

  test("writes the selected tab to ?org_tab= and drops it again for Overview", async () => {
    const user = userEvent.setup();
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderWithProviders(renderOrgView(), { searchParams: "?org=org_123", onUrlUpdate });

    await user.click(screen.getByRole("tab", { name: "Settings" }));

    await waitFor(() => expect(lastSearchParams(onUrlUpdate)?.get("org_tab")).toBe("settings"));
    expect(lastSearchParams(onUrlUpdate)?.get("org")).toBe("org_123");
    expect(screen.getByRole("tab", { name: "Settings" })).toHaveAttribute("aria-selected", "true");

    await user.click(screen.getByRole("tab", { name: "Overview" }));

    await waitFor(() => expect(lastSearchParams(onUrlUpdate)?.has("org_tab")).toBe(false));
    expect(lastSearchParams(onUrlUpdate)?.get("org")).toBe("org_123");
  });

  test("falls back to Overview for an unknown ?org_tab= and removes it from the URL", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    render(renderOrgView(), {
      wrapper: ({ children }) => (
        <NuqsTestingAdapter
          searchParams="?org=org_123&org_tab=billing"
          onUrlUpdate={onUrlUpdate}
          hasMemory
          resetUrlUpdateQueueOnMount={false}
        >
          <QueryClientProvider client={testQueryClient}>{children}</QueryClientProvider>
        </NuqsTestingAdapter>
      ),
    });

    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(lastSearchParams(onUrlUpdate)?.has("org_tab")).toBe(false);
    expect(lastSearchParams(onUrlUpdate)?.get("org")).toBe("org_123");
  });

  test("follows back and forward navigation between tabs while the detail view stays open", () => {
    const atUrl = (searchParams: string) => (
      <NuqsTestingAdapter searchParams={searchParams} hasMemory>
        <QueryClientProvider client={testQueryClient}>{renderOrgView()}</QueryClientProvider>
      </NuqsTestingAdapter>
    );
    const { rerender } = render(atUrl("?org=org_123&org_tab=members"));
    expect(screen.getByRole("tab", { name: "Members" })).toHaveAttribute("aria-selected", "true");

    rerender(atUrl("?org=org_123"));
    expect(screen.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");

    rerender(atUrl("?org=org_123&org_tab=members"));
    expect(screen.getByRole("tab", { name: "Members" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("No members found")).toBeInTheDocument();
  });
});
