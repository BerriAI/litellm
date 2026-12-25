/* @vitest-environment jsdom */
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { act, fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "../../../../../tests/test-utils";
import ViewUserDashboard from "./view_users";

const userListCall = vi.fn();
const getUiSettings = vi.fn().mockResolvedValue({ values: {} });

// Mock the networking module
vi.mock("@/components/networking", () => ({
  userListCall: (...args: unknown[]) => userListCall(...args),
  getUiSettings: () => getUiSettings(),
  userDeleteCall: vi.fn().mockResolvedValue({}),
  getPossibleUserRoles: vi.fn().mockResolvedValue({
    Admin: { ui_label: "Admin" },
    User: { ui_label: "User" },
  }),
  modelAvailableCall: vi.fn().mockResolvedValue({ data: [] }),
  invitationCreateCall: vi.fn().mockResolvedValue({}),
  userUpdateUserCall: vi.fn().mockResolvedValue({}),
  getProxyBaseUrl: vi.fn().mockReturnValue("http://localhost:4000"),
  getUiPageUrl: (url: string) => url,
  getProxyUISettings: vi.fn().mockResolvedValue({
    PROXY_BASE_URL: null,
    PROXY_LOGOUT_URL: null,
    DEFAULT_TEAM_DISABLED: false,
    SSO_ENABLED: false,
  }),
}));

// The detail view has its own test; stub it so this file covers the parent's swap.
vi.mock("./view_users/user_info_view", () => ({
  default: function UserInfoViewMock({
    userId,
    startInEditMode,
    onClose,
  }: {
    userId: string;
    startInEditMode?: boolean;
    onClose: () => void;
  }) {
    return (
      <div data-testid="user-info-view">
        {`detail:${userId}:${String(Boolean(startInEditMode))}`}
        <button onClick={onClose}>Close user</button>
      </div>
    );
  },
}));

vi.mock("@/app/(dashboard)/hooks/useAuthorized", () => ({
  default: () => ({ accessToken: "test-token", userRole: "Admin", isViewOnly: false, premiumUser: true }),
}));

vi.mock("./default-user-settings/DefaultUserSettingsForm", () => ({
  DefaultUserSettingsForm: function DefaultUserSettingsFormMock() {
    const [value, setValue] = React.useState("");
    return (
      <section aria-label="Default user settings panel">
        <label>
          Default setting
          <input value={value} onChange={(event) => setValue(event.target.value)} />
        </label>
      </section>
    );
  },
}));

const makeUser = (userId: string, email: string) => ({
  user_id: userId,
  user_email: email,
  user_alias: null,
  user_role: "Admin",
  spend: 100.5,
  max_budget: null,
  models: [],
  key_count: 2,
  created_at: "2024-01-01T00:00:00Z",
  updated_at: "2024-01-01T00:00:00Z",
  sso_user_id: null,
  budget_duration: null,
});

const createQueryClient = () =>
  new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
        gcTime: 0,
      },
    },
  });

const defaultProps = {
  accessToken: "test-token",
  token: "test-token",
  userRole: "Admin",
  userID: "admin-user-id",
  teams: [],
};

const ROLE = {
  role_id: "mcp-viewer",
  name: "MCP Viewer",
  description: "Sees servers",
  permissions: ["mcp.server.read"],
  unknown_permissions: [],
  built_in: true,
  version: null,
};

let dashboardClient: QueryClient;

const renderDashboard = (
  overrides: Partial<typeof defaultProps> = {},
  options?: { searchParams?: string; onUrlUpdate?: OnUrlUpdateFunction },
) => {
  dashboardClient = createQueryClient();
  return renderWithProviders(
    <QueryClientProvider client={dashboardClient}>
      <ViewUserDashboard {...defaultProps} {...overrides} />
    </QueryClientProvider>,
    options,
  );
};

describe("ViewUserDashboard", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  beforeEach(() => {
    vi.clearAllMocks();
    getUiSettings.mockReset().mockResolvedValue({ values: {} });
    vi.stubGlobal("fetch", async () => Response.json({ roles: [ROLE], permissions: [] }));
    userListCall.mockResolvedValue({
      users: [makeUser("user-1", "test@example.com")],
      total: 1,
      page: 1,
      page_size: 25,
      total_pages: 1,
    });
  });

  it("offers the Roles tab once roles are on", async () => {
    getUiSettings.mockResolvedValueOnce({ values: {}, enable_roles: true });
    renderDashboard();

    await userEvent.click(await screen.findByRole("tab", { name: "Roles" }));
    expect(await screen.findByRole("row", { name: /MCP Viewer/ })).toBeInTheDocument();
  });

  it("keeps an open role editor when the settings cannot be read again", async () => {
    getUiSettings.mockResolvedValueOnce({ values: {}, enable_roles: true }).mockRejectedValue(new Error("unavailable"));
    renderDashboard();
    await userEvent.click(await screen.findByRole("tab", { name: "Roles" }));
    await userEvent.click(await screen.findByRole("button", { name: "Create Role" }));
    await act(async () => {
      await dashboardClient.refetchQueries({ queryKey: ["uiSettings"] });
      await new Promise((tick) => setTimeout(tick, 0));
    });

    expect(screen.getByRole("dialog", { name: "Create Role" })).toBeInTheDocument();
  });

  it("has no Roles tab while roles are off", async () => {
    renderDashboard();

    await screen.findByText("test@example.com");
    expect(getUiSettings).toHaveBeenCalled();
    expect(screen.queryByRole("tab", { name: "Roles" })).not.toBeInTheDocument();
  });

  it("hides the budget comparison for users without list access", async () => {
    renderDashboard({ userRole: "Internal User" });
    await userEvent.click(await screen.findByTestId("datatable-filters-trigger"));
    await screen.findByTestId("filter-drawer-body");
    expect(screen.queryByRole("combobox", { name: "Budget comparison" })).not.toBeInTheDocument();
  });

  it("discards an operator without an amount for an org admin", async () => {
    const user = userEvent.setup();
    renderDashboard({ userRole: "Org Admin" });
    await screen.findByText("test@example.com");
    await user.click(screen.getByTestId("datatable-filters-trigger"));
    await user.click(await screen.findByRole("combobox", { name: "Budget comparison" }));
    await user.click(await screen.findByRole("option", { name: /Below/ }));
    await user.click(screen.getByTestId("filter-drawer-apply"));
    await waitFor(() => expect(screen.queryByTestId("filter-drawer-body")).not.toBeInTheDocument());
    expect(screen.queryByTestId("filter-chip-max_budget")).not.toBeInTheDocument();
    expect(userListCall.mock.lastCall?.[12]).toBeUndefined();
  });

  it("filters by a zero budget and removes the comparison as one chip", async () => {
    const user = userEvent.setup();
    renderDashboard();
    await screen.findByText("test@example.com");
    await user.click(screen.getByTestId("datatable-filters-trigger"));
    await user.click(await screen.findByRole("combobox", { name: "Budget comparison" }));
    await user.click(await screen.findByRole("option", { name: /Equals/ }));
    await user.type(screen.getByRole("spinbutton", { name: "Budget amount" }), "0");
    await user.click(screen.getByTestId("filter-drawer-apply"));

    await waitFor(() => expect(userListCall.mock.lastCall?.[12]).toEqual({ op: "eq", value: 0 }));
    expect(screen.getByTestId("filter-chip-max_budget")).toHaveTextContent("= 0");
    await user.click(screen.getByTestId("filter-chip-remove-max_budget"));
    await waitFor(() => expect(userListCall.mock.lastCall?.[12]).toBeUndefined());
  });

  it("should render the ViewUserDashboard component", async () => {
    renderDashboard();

    expect(screen.getByRole("heading", { level: 1, name: "Internal Users" })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Users")).toBeInTheDocument();
    });

    expect(screen.getAllByText("Default User Settings").length).toBeGreaterThan(0);
  });

  it("switches between the users table and default settings tabs for proxy admins", async () => {
    const user = userEvent.setup();
    renderDashboard();

    expect(await screen.findByText("test@example.com")).toBeInTheDocument();

    const usersTab = screen.getByRole("tab", { name: "Users" });
    const settingsTab = screen.getByRole("tab", { name: "Default User Settings" });
    expect(usersTab).toHaveAttribute("aria-selected", "true");

    await user.click(settingsTab);

    expect(settingsTab).toHaveAttribute("aria-selected", "true");
    expect(usersTab).toHaveAttribute("aria-selected", "false");
    expect(screen.getByRole("region", { name: "Default user settings panel" })).toBeInTheDocument();
    fireEvent.change(screen.getByRole("textbox", { name: "Default setting" }), { target: { value: "unsaved change" } });

    await user.click(usersTab);

    expect(usersTab).toHaveAttribute("aria-selected", "true");
    expect(settingsTab).toHaveAttribute("aria-selected", "false");

    await user.click(settingsTab);

    expect(screen.getByRole("textbox", { name: "Default setting" })).toHaveValue("unsaved change");
  });

  it("renders invite and bulk invite as toolbar actions alongside the other admin controls", async () => {
    renderDashboard();

    const inviteButton = await screen.findByRole("button", { name: /\+ invite user/i });
    const bulkInviteButton = screen.getByRole("button", { name: /\+ bulk invite users/i });
    const toolbar = screen.getByTestId("toggle-user-selection").parentElement;

    expect(inviteButton.parentElement).toBe(toolbar);
    expect(bulkInviteButton.parentElement).toBe(toolbar);
  });

  it("shows the users table without admin controls for non-proxy admins", async () => {
    renderDashboard({ userRole: "Internal User" });

    expect(await screen.findByText("test@example.com")).toBeInTheDocument();
    expect(screen.queryByRole("tab")).not.toBeInTheDocument();
    expect(screen.queryByTestId("toggle-user-selection")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /\+ invite user/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /\+ bulk invite users/i })).not.toBeInTheDocument();
  });

  it("keeps actions unavailable while the user list is loading", () => {
    userListCall.mockReturnValue(new Promise(() => undefined));

    renderDashboard();

    expect(screen.getByText("Loading users…")).toBeInTheDocument();
    expect(screen.queryByTestId("toggle-user-selection")).not.toBeInTheDocument();
    expect(screen.queryByTestId("bulk-edit-users")).not.toBeInTheDocument();
  });

  it("should show delete modal after choosing delete from the row actions menu", async () => {
    const user = userEvent.setup();
    renderDashboard();

    await waitFor(() => {
      expect(screen.getByText("test@example.com")).toBeInTheDocument();
    });

    expect(screen.queryByText("Delete User?")).not.toBeInTheDocument();

    await user.click(screen.getByTestId("user-actions-user-1"));
    await user.click(await screen.findByTestId("user-action-delete"));

    await waitFor(() => {
      expect(screen.getByText("Delete User?")).toBeInTheDocument();
    });
    expect(
      screen.getByText("Are you sure you want to delete this user? This action cannot be undone."),
    ).toBeInTheDocument();
    expect(screen.getAllByText("user-1").length).toBeGreaterThan(0);
  });

  it("should swap to the detail view when the identity cell is clicked", async () => {
    const user = userEvent.setup();
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderDashboard(
      {},
      { searchParams: "?detail_tab=activity&activity_from=2026-01-01&activity_to=2026-01-08", onUrlUpdate },
    );

    await waitFor(() => {
      expect(screen.getByText("test@example.com")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /user-1/ }));

    expect(await screen.findByTestId("user-info-view")).toHaveTextContent("detail:user-1:false");
    expect(screen.queryByText("test@example.com")).not.toBeInTheDocument();
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(Object.fromEntries(onUrlUpdate.mock.calls.at(-1)![0].searchParams)).toEqual({ user: "user-1" });
  });

  it("should open the detail view in edit mode from the row actions menu", async () => {
    const user = userEvent.setup();
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderDashboard(
      {},
      { searchParams: "?detail_tab=activity&activity_from=2026-01-01&activity_to=2026-01-08", onUrlUpdate },
    );

    await waitFor(() => {
      expect(screen.getByText("test@example.com")).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("user-actions-user-1"));
    await user.click(await screen.findByTestId("user-action-edit"));

    expect(await screen.findByTestId("user-info-view")).toHaveTextContent("detail:user-1:true");
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(Object.fromEntries(onUrlUpdate.mock.calls.at(-1)![0].searchParams)).toEqual({ user: "user-1" });
  });

  it("closing a user clears its tab and dates while preserving list filters", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderDashboard(
      {},
      {
        searchParams: "?user=user-1&detail_tab=activity&activity_from=2026-01-01&activity_to=2026-01-08&tab=users",
        onUrlUpdate,
      },
    );
    fireEvent.click(await screen.findByRole("button", { name: "Close user" }));
    await waitFor(() => expect(onUrlUpdate).toHaveBeenCalled());
    expect(Object.fromEntries(onUrlUpdate.mock.calls.at(-1)![0].searchParams)).toEqual({ tab: "users" });
  });

  describe("bulk edit selection", () => {
    beforeEach(() => {
      userListCall.mockResolvedValue({
        users: [makeUser("user-1", "ada@example.com"), makeUser("user-2", "grace@example.com")],
        total: 2,
        page: 1,
        page_size: 25,
        total_pages: 1,
      });
    });

    it("reveals selection checkboxes only while selection mode is on", async () => {
      const user = userEvent.setup();
      renderDashboard();

      await waitFor(() => {
        expect(screen.getByText("ada@example.com")).toBeInTheDocument();
      });

      expect(screen.queryByTestId("datatable-select-all")).not.toBeInTheDocument();

      await user.click(screen.getByTestId("toggle-user-selection"));
      expect(screen.getByTestId("datatable-select-all")).toBeInTheDocument();

      await user.click(screen.getByTestId("toggle-user-selection"));
      expect(screen.queryByTestId("datatable-select-all")).not.toBeInTheDocument();
    });

    it("counts the selected rows in the bulk edit button and enables it once a row is picked", async () => {
      const user = userEvent.setup();
      renderDashboard();

      await waitFor(() => {
        expect(screen.getByText("ada@example.com")).toBeInTheDocument();
      });

      await user.click(screen.getByTestId("toggle-user-selection"));

      const bulkEdit = screen.getByTestId("bulk-edit-users");
      expect(bulkEdit).toHaveTextContent("Bulk Edit (0 selected)");
      expect(bulkEdit).toBeDisabled();

      await user.click(screen.getByTestId("datatable-select-row-user-2"));
      expect(screen.getByTestId("bulk-edit-users")).toHaveTextContent("Bulk Edit (1 selected)");
      expect(screen.getByTestId("bulk-edit-users")).toBeEnabled();

      await user.click(screen.getByTestId("datatable-select-all"));
      expect(screen.getByTestId("bulk-edit-users")).toHaveTextContent("Bulk Edit (2 selected)");
    });

    it("clears the selection when selection mode is cancelled", async () => {
      const user = userEvent.setup();
      renderDashboard();

      await waitFor(() => {
        expect(screen.getByText("ada@example.com")).toBeInTheDocument();
      });

      await user.click(screen.getByTestId("toggle-user-selection"));
      await user.click(screen.getByTestId("datatable-select-row-user-1"));
      expect(screen.getByTestId("bulk-edit-users")).toHaveTextContent("Bulk Edit (1 selected)");

      await user.click(screen.getByTestId("toggle-user-selection"));
      await user.click(screen.getByTestId("toggle-user-selection"));

      expect(screen.getByTestId("bulk-edit-users")).toHaveTextContent("Bulk Edit (0 selected)");
    });
  });

  describe("server-side query wiring", () => {
    it("requests page 1 with the default created_at desc sort", async () => {
      renderDashboard();

      await waitFor(() => {
        expect(userListCall).toHaveBeenCalled();
      });

      const [, userIds, page, pageSize, , , , , sortBy, sortOrder] = userListCall.mock.calls[0];
      expect(userIds).toBeNull();
      expect(page).toBe(1);
      expect(pageSize).toBe(25);
      expect(sortBy).toBe("created_at");
      expect(sortOrder).toBe("desc");
    });

    it.each([
      ["user_alias", "asc"],
      ["max_budget", "desc"],
      ["updated_at", "asc"],
      ["status", "asc"],
      ["key_count", "desc"],
      ["sso_user_id", "asc"],
    ])("sorts %s through the API and resets pagination", async (field, direction) => {
      const user = userEvent.setup();
      renderDashboard();

      await waitFor(() => {
        expect(screen.getByText("test@example.com")).toBeInTheDocument();
      });

      await user.click(screen.getByTestId(`sort-header-${field}`));

      await waitFor(() => {
        const latest = userListCall.mock.calls[userListCall.mock.calls.length - 1];
        expect(latest[8]).toBe(field);
        expect(latest[9]).toBe(direction);
        expect(latest[2]).toBe(1);
      });
    });

    it("sends the toolbar search as the combined search param instead of user_email", async () => {
      const user = userEvent.setup();
      renderDashboard();

      await waitFor(() => {
        expect(screen.getByText("test@example.com")).toBeInTheDocument();
      });

      const searchedUserId = "a6f5c02b-0163-45ce-815f-f88d10e95686";
      await user.type(screen.getByPlaceholderText("Search by email or ID…"), searchedUserId);

      await waitFor(() => {
        const latest = userListCall.mock.calls[userListCall.mock.calls.length - 1];
        expect(latest[11]).toBe(searchedUserId);
      });
      const latest = userListCall.mock.calls[userListCall.mock.calls.length - 1];
      expect(latest[1]).toBeNull();
      expect(latest[4]).toBeNull();
      expect(latest[2]).toBe(1);
    });

    it("replaces the previous rows with the loading state while the search request is pending", async () => {
      renderDashboard();
      expect(await screen.findByText("test@example.com")).toBeInTheDocument();

      userListCall.mockReturnValue(new Promise(() => undefined));
      fireEvent.change(screen.getByPlaceholderText("Search by email or ID…"), { target: { value: "zzznomatch" } });

      expect(await screen.findByText("Loading users…")).toBeInTheDocument();
      expect(screen.queryByText("test@example.com")).not.toBeInTheDocument();
    });
  });
});
