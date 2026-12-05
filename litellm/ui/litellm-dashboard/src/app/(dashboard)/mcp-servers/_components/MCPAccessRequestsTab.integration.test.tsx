import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, waitFor, within } from "@/../tests/test-utils";
import {
  fetchMCPAccessRequests,
  reviewMCPAccessRequest,
  type MCPAccessRequest,
  type MCPAccessRequestList,
} from "@/components/networking";
import { MCPAccessRequestsTab } from "./MCPAccessRequestsTab";

vi.mock("@/components/networking", () => ({
  fetchMCPAccessRequests: vi.fn(),
  reviewMCPAccessRequest: vi.fn(),
}));

const pending: MCPAccessRequest = {
  can_review: true,
  created_at: "2026-01-01T00:00:00Z",
  reason: "Need document lookup",
  request_id: "request",
  requested_by: "requester",
  requested_by_email: "requester@example.test",
  review_notes: null,
  reviewed_at: null,
  reviewed_by: null,
  server_id: "documents",
  server_name: "Document Lookup",
  status: "pending",
  target_type: "user",
  target_user_id: "requester",
  team_alias: null,
  team_id: null,
  updated_at: "2026-01-01T00:00:00Z",
};

describe("MCPAccessRequestsTab", () => {
  beforeEach(() => vi.resetAllMocks());

  it("only offers review actions on reviewable pending requests", async () => {
    const requestList: MCPAccessRequestList = {
      requests: [
        pending,
        {
          ...pending,
          request_id: "team-request",
          server_name: "Issue Search",
          target_type: "team",
          target_user_id: null,
          team_id: "platform",
          team_alias: "Platform",
          can_review: false,
        },
        { ...pending, request_id: "decided", server_name: "Runbooks", status: "approved", reviewed_by: "owner" },
      ],
      total: 3,
      pending_count: 2,
      approved_count: 1,
      denied_count: 0,
    };
    vi.mocked(fetchMCPAccessRequests).mockResolvedValue(requestList);
    renderWithProviders(<MCPAccessRequestsTab accessToken="reviewer" />);
    expect(await screen.findByText("Team: Platform")).toBeInTheDocument();
    expect(screen.getAllByText("Personal (User)")).toHaveLength(2);
    expect(screen.getByText("Reviewer: owner")).toBeInTheDocument();
    expect(screen.getAllByRole("button", { name: "Approve" })).toHaveLength(1);
    expect(screen.getAllByRole("button", { name: "Deny" })).toHaveLength(1);
  });

  it.each([
    ["Approve", "approve", "approved"],
    ["Deny", "deny", "denied"],
  ] as const)("%s submits notes and refreshes the decision", async (label, action, status) => {
    const pendingList: MCPAccessRequestList = {
      requests: [pending],
      total: 1,
      pending_count: 1,
      approved_count: 0,
      denied_count: 0,
    };
    vi.mocked(fetchMCPAccessRequests).mockResolvedValue(pendingList);
    renderWithProviders(<MCPAccessRequestsTab accessToken={action} />);
    fireEvent.click(await screen.findByRole("button", { name: label }));
    const dialog = await screen.findByRole("dialog");
    fireEvent.change(within(dialog).getByLabelText("Review notes (optional)"), {
      target: { value: "Reviewed policy" },
    });
    const decidedList: MCPAccessRequestList = {
      requests: [{ ...pending, status, can_review: false, review_notes: "Reviewed policy" }],
      total: 1,
      pending_count: 0,
      approved_count: Number(status === "approved"),
      denied_count: Number(status === "denied"),
    };
    vi.mocked(fetchMCPAccessRequests).mockResolvedValue(decidedList);
    fireEvent.click(within(dialog).getByRole("button", { name: label }));
    await waitFor(() => expect(screen.queryByRole("dialog")).not.toBeInTheDocument());
    expect(await screen.findByText("Reviewed policy", { selector: "p" })).toBeInTheDocument();
    expect(reviewMCPAccessRequest).toHaveBeenCalledWith(action, "request", action, "Reviewed policy");
    expect(screen.queryByRole("button", { name: label })).not.toBeInTheDocument();
  });
});
