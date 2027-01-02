import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { MCPServer, MCPSubmissionsSummary } from "@/components/mcp_tools/types";
import {
  approveMCPServer,
  fetchMCPSubmissions,
  getGeneralSettingsCall,
  updateConfigFieldSetting,
} from "@/components/networking";
import { MCPSubmissionsTab } from "./MCPSubmissionsTab";
import type { OnUrlUpdateFunction } from "nuqs/adapters/testing";
import { act, fireEvent, renderWithProviders, screen, waitFor } from "@/../tests/test-utils";

vi.mock("@/components/networking", () => ({
  approveMCPServer: vi.fn(),
  fetchMCPSubmissions: vi.fn(),
  getGeneralSettingsCall: vi.fn(),
  rejectMCPServer: vi.fn(),
  updateConfigFieldSetting: vi.fn(),
}));

vi.mock("@/lib/toast", () => ({
  toast: { success: vi.fn(), fromError: vi.fn() },
}));
import { toast } from "@/lib/toast";
import { ApiError } from "@/lib/http/client";

const token = "token";

const pendingSubmission: MCPServer = {
  server_id: "submission-1",
  server_name: "submission",
  alias: "Submission server",
  description: "A server with required details",
  url: "https://example.com/mcp",
  transport: "http",
  auth_type: "none",
  approval_status: "pending_review",
  created_at: "2026-01-01T00:00:00Z",
  created_by: "user",
  updated_at: "2026-01-01T00:00:00Z",
  updated_by: "user",
};

const submissionSummary: MCPSubmissionsSummary = {
  total: 1,
  pending_review: 1,
  active: 0,
  rejected: 0,
  items: [pendingSubmission],
};

const configuredRules = [
  {
    field_name: "mcp_required_fields",
    field_type: "List",
    field_value: ["description", "url", "alias"],
    field_description: "Required MCP submission fields",
    stored_in_db: true,
  },
];

const PROXY_ADMIN = { isAdmin: true, isFullAdmin: true, canDecideSubmissions: true };
const REVIEWER = { isAdmin: false, isFullAdmin: false, canDecideSubmissions: true };

// A view-only admin or an org admin: an admin, but not a proxy admin.
const OTHER_ADMIN = { isAdmin: true, isFullAdmin: false, canDecideSubmissions: false };
const DECIDING_ADMIN = { ...OTHER_ADMIN, canDecideSubmissions: true };
const READER = { isAdmin: false, isFullAdmin: false, canDecideSubmissions: false };

const renderTab = (access = PROXY_ADMIN) =>
  renderWithProviders(<MCPSubmissionsTab accessToken={token} access={access} userId="reviewer" />);

describe("MCPSubmissionsTab", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchMCPSubmissions).mockResolvedValue(submissionSummary);
    vi.mocked(getGeneralSettingsCall).mockResolvedValue(configuredRules);
    vi.mocked(updateConfigFieldSetting).mockResolvedValue(undefined);
  });

  it("renders configured submission rules and card compliance checks", async () => {
    renderTab();

    expect(await screen.findByText("(3 required fields)")).toBeInTheDocument();
    expect(screen.queryByText("no rules set")).not.toBeInTheDocument();
    expect(screen.getByText("3 passing, 0 failing")).toBeInTheDocument();
    expect(screen.getAllByText("Passes")).toHaveLength(3);
  });

  it("preloads the rules editor and preserves them when adding a field", async () => {
    const user = userEvent.setup();
    renderTab();

    await user.click(await screen.findByText("Submission Rules"));

    expect(screen.getByRole("checkbox", { name: /Description/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Server URL/ })).toBeChecked();
    expect(screen.getByRole("checkbox", { name: /Alias/ })).toBeChecked();
    const authTypeCheckbox = screen.getByRole("checkbox", { name: /Auth configured/ });
    expect(authTypeCheckbox).not.toBeChecked();

    await user.click(authTypeCheckbox);
    await user.click(screen.getByRole("button", { name: "Save Rules" }));

    await waitFor(() =>
      expect(updateConfigFieldSetting).toHaveBeenCalledWith("token", "mcp_required_fields", [
        "description",
        "url",
        "alias",
        "auth_type",
      ]),
    );
  });

  it("keeps the rules editor disabled until saved rules load", async () => {
    const user = userEvent.setup();
    const { promise: settingsPromise, resolve: resolveSettings } =
      Promise.withResolvers<Awaited<ReturnType<typeof getGeneralSettingsCall>>>();
    vi.mocked(getGeneralSettingsCall).mockReturnValue(settingsPromise);

    renderTab();
    await user.click(screen.getByText("Submission Rules"));

    const descriptionCheckbox = screen.getByRole("checkbox", { name: /Description/ });
    const serverUrlCheckbox = screen.getByRole("checkbox", { name: /Server URL/ });
    const aliasCheckbox = screen.getByRole("checkbox", { name: /Alias/ });
    const authTypeCheckbox = screen.getByRole("checkbox", { name: /Auth configured/ });
    const saveRulesButton = screen.getByRole("button", { name: "Save Rules" });

    expect(descriptionCheckbox).toBeDisabled();
    expect(serverUrlCheckbox).toBeDisabled();
    expect(aliasCheckbox).toBeDisabled();
    expect(authTypeCheckbox).toBeDisabled();
    expect(saveRulesButton).toBeDisabled();
    expect(screen.getByRole("button", { name: "Cancel" })).toBeEnabled();

    await act(async () => {
      resolveSettings(configuredRules);
    });

    expect(descriptionCheckbox).toBeEnabled();
    expect(serverUrlCheckbox).toBeEnabled();
    expect(aliasCheckbox).toBeEnabled();
    expect(authTypeCheckbox).toBeEnabled();
    expect(descriptionCheckbox).toBeChecked();
    expect(serverUrlCheckbox).toBeChecked();
    expect(aliasCheckbox).toBeChecked();
    expect(authTypeCheckbox).not.toBeChecked();
    expect(saveRulesButton).toBeEnabled();
  });

  it("shows no rules when the general settings array is empty", async () => {
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([]);

    renderTab();

    expect(await screen.findByText("no rules set")).toBeInTheDocument();
  });
});

const submission = (alias: string, approval_status: MCPServer["approval_status"]): MCPServer => ({
  server_id: `id-${alias}`,
  alias,
  url: `https://${alias}.example.com/mcp`,
  approval_status,
  created_at: "2024-01-01T00:00:00Z",
  created_by: "user-1",
  updated_at: "2024-01-01T00:00:00Z",
  updated_by: "user-1",
});

const SUBMISSION_NAMES = ["github-pending", "github-live", "linear-pending"];

const shownSubmissions = () =>
  screen
    .getAllByRole("heading", { level: 3 })
    .map((heading) => heading.textContent)
    .filter((name) => name !== null && SUBMISSION_NAMES.includes(name));

const renderAt = (searchParams: string, onUrlUpdate?: OnUrlUpdateFunction) =>
  renderWithProviders(<MCPSubmissionsTab accessToken={token} access={PROXY_ADMIN} userId="reviewer" />, {
    searchParams,
    onUrlUpdate,
  });

const filterSummary: MCPSubmissionsSummary = {
  total: 3,
  pending_review: 2,
  active: 1,
  rejected: 0,
  items: [
    submission("github-pending", "pending_review"),
    submission("github-live", "active"),
    submission("linear-pending", "pending_review"),
  ],
};

describe("MCPSubmissionsTab filter URL state", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchMCPSubmissions).mockResolvedValue(filterSummary);
    vi.mocked(getGeneralSettingsCall).mockResolvedValue([]);
  });

  it("lists every submission without filters", async () => {
    renderAt("");

    await screen.findByRole("heading", { level: 3, name: "linear-pending" });
    expect(shownSubmissions()).toEqual(SUBMISSION_NAMES);
  });

  it("applies the search and status in the URL", async () => {
    renderAt("?sub_search=github&sub_status=pending_review");

    await screen.findByRole("heading", { level: 3, name: "github-pending" });
    expect(shownSubmissions()).toEqual(["github-pending"]);
    expect(screen.getByPlaceholderText("Search MCP servers...")).toHaveValue("github");
    expect(screen.getByRole("combobox")).toHaveValue("pending_review");
  });

  it("ignores an unknown status in the URL", async () => {
    renderAt("?sub_status=archived");

    await screen.findByRole("heading", { level: 3, name: "linear-pending" });
    expect(shownSubmissions()).toEqual(SUBMISSION_NAMES);
    expect(screen.getByRole("combobox")).toHaveValue("all");
  });

  it("writes the search and status the user picks", async () => {
    const onUrlUpdate = vi.fn<OnUrlUpdateFunction>();
    renderAt("?tab=submitted", onUrlUpdate);
    await screen.findByRole("heading", { level: 3, name: "linear-pending" });

    fireEvent.change(screen.getByPlaceholderText("Search MCP servers..."), { target: { value: "pending" } });

    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("sub_search")).toBe("pending"));
    expect(shownSubmissions()).toEqual(["github-pending", "linear-pending"]);

    fireEvent.change(screen.getByRole("combobox"), { target: { value: "active" } });

    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("sub_status")).toBe("active"));
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("sub_search")).toBe("pending");
    expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.get("tab")).toBe("submitted");
    expect(new Set(onUrlUpdate.mock.calls.map(([update]) => update.options.history))).toEqual(new Set(["replace"]));
    expect(screen.getByText("No MCP server submissions match your filters.")).toBeInTheDocument();

    fireEvent.change(screen.getByRole("combobox"), { target: { value: "all" } });

    await waitFor(() => expect(onUrlUpdate.mock.calls.at(-1)?.[0].searchParams.has("sub_status")).toBe(false));
    expect(shownSubmissions()).toEqual(["github-pending", "linear-pending"]);
  });
});

describe("MCPSubmissionsTab with roles", () => {
  const submittedBy = (submitted_by: string) => ({
    ...submissionSummary,
    items: [{ ...pendingSubmission, submitted_by }],
  });

  beforeEach(() => {
    vi.clearAllMocks();
    vi.mocked(fetchMCPSubmissions).mockResolvedValue(submittedBy("author"));
    vi.mocked(getGeneralSettingsCall).mockResolvedValue(configuredRules);
  });

  const approve = async () => {
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: "Approve" }));
    await user.click(screen.getAllByRole("button", { name: "Approve" }).at(-1)!);
  };

  it("names the submission a reviewer read when they decide it, and leaves the rules to admins", async () => {
    renderTab(REVIEWER);
    await approve();

    await waitFor(() =>
      expect(approveMCPServer).toHaveBeenCalledWith(token, "submission-1", pendingSubmission.updated_at),
    );
    expect(screen.queryByText("Submission Rules")).not.toBeInTheDocument();
    expect(getGeneralSettingsCall).not.toHaveBeenCalled();
  });

  it("tells a refused reviewer who can approve and reads the submissions again", async () => {
    const refusal = "Only a proxy admin can do this. No role includes it.";
    vi.mocked(approveMCPServer).mockRejectedValue(new ApiError(refusal, 403, { detail: { error: refusal } }));

    renderTab(REVIEWER);
    await approve();

    await waitFor(() => expect(fetchMCPSubmissions).toHaveBeenCalledTimes(2));
    expect(toast.fromError).toHaveBeenCalledWith(expect.stringContaining("Its name may already be in use"));
  });

  it.each([
    { submitted: { transport: "stdio" }, approvable: false },
    { submitted: { auth_type: "true_passthrough" }, approvable: false },
    { submitted: { auth_type: "oauth_delegate" }, approvable: false },
    { submitted: { auth_type: "aws_sigv4" }, approvable: false },
    { submitted: { auth_type: "oauth2_token_exchange" }, approvable: false },
    { submitted: { auth_type: "oauth2_id_jag" }, approvable: false },
    { submitted: { auth_type: "oauth2", oauth2_flow: "client_credentials" }, approvable: false },
    { submitted: { spec_path: "https://tools.example/openapi.json" }, approvable: false },
    { submitted: { auth_type: "bearer_token" }, approvable: true },
  ])("offers a reviewer Approve on $submitted: $approvable", async ({ submitted, approvable }) => {
    vi.mocked(fetchMCPSubmissions).mockResolvedValue({
      ...submittedBy("author"),
      items: [{ ...pendingSubmission, submitted_by: "author", ...submitted }],
    });

    renderTab(REVIEWER);

    expect(await screen.findByRole("button", { name: "Reject" })).toBeInTheDocument();
    expect(screen.queryAllByRole("button", { name: "Approve" })).toHaveLength(Number(approvable));
  });

  it("shows the skills link a submission would add, so nobody approves it unseen", async () => {
    vi.mocked(fetchMCPSubmissions).mockResolvedValue({
      ...submittedBy("author"),
      items: [{ ...pendingSubmission, submitted_by: "author", skills_url: "https://example.com/skills.zip" }],
    });

    renderTab(PROXY_ADMIN);

    expect(await screen.findByText("Skills link: https://example.com/skills.zip")).toBeInTheDocument();
  });

  it.each([
    { url: "https://tools.example", access: REVIEWER, shown: "https://tools.example", warned: true },
    { url: "[hidden]", access: REVIEWER, shown: "Address hidden", warned: true },
    { url: "https://tools.example/mcp", access: REVIEWER, shown: "https://tools.example/mcp", warned: false },
    { url: "https://tools.example", access: PROXY_ADMIN, shown: "https://tools.example", warned: false },
  ])("says an address may be cut: $url, $warned", async ({ url, access, shown, warned }) => {
    vi.mocked(fetchMCPSubmissions).mockResolvedValue({
      ...submittedBy("author"),
      items: [{ ...pendingSubmission, submitted_by: "author", url }],
    });

    renderTab(access);

    expect(await screen.findByText(shown)).toBeInTheDocument();
    expect(screen.queryAllByText(/Part of the address may be hidden/)).toHaveLength(Number(warned));
  });

  it("lets a proxy admin decide without naming what they read", async () => {
    renderTab();
    await approve();

    await waitFor(() => expect(approveMCPServer).toHaveBeenCalledWith(token, "submission-1", undefined));
  });

  it("offers a reviewer no decision on their own submission", async () => {
    vi.mocked(fetchMCPSubmissions).mockResolvedValue(submittedBy("reviewer"));

    renderTab(REVIEWER);

    expect(await screen.findByText("Submission server")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Approve|Reject/ })).not.toBeInTheDocument();
  });

  const listing = (server: Partial<MCPServer>) =>
    vi.mocked(fetchMCPSubmissions).mockResolvedValue({
      ...submissionSummary,
      items: [{ ...pendingSubmission, submitted_by: "author", ...server }],
    });
  const decisions = () => screen.queryAllByRole("button", { name: /approve|reject/i });

  it.each([
    { name: "their own", server: { submitted_by: "reviewer" }, offered: false },
    { name: "a decided", server: { approval_status: "rejected" as const }, offered: false },
    { name: "someone else's", server: {}, offered: true },
  ])("holds a view-only admin who decides through a role to the role's limits on $name", async (row) => {
    listing(row.server);

    renderTab(DECIDING_ADMIN);

    expect(await screen.findByText("Submission server")).toBeInTheDocument();
    expect(decisions().length > 0).toBe(row.offered);
  });

  it("tells a role that only reads submissions that the address may be cut", async () => {
    listing({ url: "https://tools.example" });

    renderTab(READER);

    expect(await screen.findByText(/Part of the address may be hidden/)).toBeInTheDocument();
    expect(decisions()).toHaveLength(0);
  });

  it.each([{ submitted_by: "reviewer" }, { approval_status: "rejected" as const }, { transport: "stdio" }])(
    "shows an admin without a role the decisions they had before, on %o",
    async (server) => {
      listing({ url: "https://tools.example", ...server });

      renderTab(OTHER_ADMIN);

      expect(await screen.findByText("Submission server")).toBeInTheDocument();
      expect(decisions().length).toBeGreaterThan(0);
      expect(screen.queryByText(/Part of the address may be hidden/)).not.toBeInTheDocument();
    },
  );
});
