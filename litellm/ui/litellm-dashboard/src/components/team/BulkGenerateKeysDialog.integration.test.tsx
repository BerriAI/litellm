import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { keyKeys } from "@/app/(dashboard)/hooks/keys/useKeys";
import { renderWithProviders, testQueryClient } from "../../../tests/test-utils";
import BulkGenerateKeysDialog from "./BulkGenerateKeysDialog";

const { POST } = vi.hoisted(() => ({ POST: vi.fn() }));
vi.mock("@/lib/http/api", () => ({ fetchClient: { POST } }));

const onClose = vi.fn();
const onKeysCreated = vi.fn();

const members = [
  { role: "user", user_id: "alice", user_email: "alice@example.com" },
  { role: "user", user_id: "bob", user_email: null },
];

const renderDialog = () =>
  renderWithProviders(
    <BulkGenerateKeysDialog teamId="team-1" members={members} open onClose={onClose} onKeysCreated={onKeysCreated} />,
  );

describe("BulkGenerateKeysDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("sends the filled form to the bulk route and shows each key with its email status", async () => {
    POST.mockResolvedValue({
      data: {
        total_requested: 4,
        created_keys: [
          { user_id: "alice", key: "sk-alice-secret", email_status: "sent" },
          {
            user_id: "bob",
            key: "sk-bob-secret",
            email_status: "not_sent",
            email_not_sent_reason: "Email is not configured on this proxy",
          },
        ],
        skipped_members: [{ user_id: "carol", reason: "Member already has an active key in this team" }],
        failed_members: [
          { user_id: "dave", failed_reason: "Budget exceeded" },
          { user_id: null, user_email: "erin@example.com", failed_reason: "Member has no user_id" },
        ],
        members_remaining: 3,
      },
    });
    const user = userEvent.setup();
    renderDialog();

    fireEvent.change(screen.getByLabelText("Key alias pattern"), { target: { value: "{user_id}-key" } });
    fireEvent.change(screen.getByLabelText("RPM limit"), { target: { value: "60" } });
    await user.click(screen.getByRole("checkbox", { name: "Email each member their key" }));
    await user.click(screen.getByRole("button", { name: "Create keys" }));

    expect(await screen.findByText("sk-alice-secret")).toBeInTheDocument();
    expect(POST).toHaveBeenCalledWith("/team/key/bulk_generate", {
      body: {
        team_id: "team-1",
        all_members_without_key: true,
        send_invite_email: true,
        key_alias_template: "{user_id}-key",
        key_fields: { rpm_limit: 60 },
      },
    });
    expect(screen.getByText("2 created, 1 skipped because they already have a key, 2 failed")).toBeInTheDocument();
    expect(screen.getByText("sk-bob-secret")).toBeInTheDocument();
    expect(screen.getByText("Email is not configured on this proxy")).toBeInTheDocument();
    expect(screen.getByText("1 key was not emailed")).toBeInTheDocument();
    expect(screen.getByText("dave: Budget exceeded")).toBeInTheDocument();
    expect(screen.getByText("erin@example.com: Member has no user_id")).toBeInTheDocument();
    expect(screen.getByText("3 more members still have no key. Run this again to create them.")).toBeInTheDocument();
    expect(onKeysCreated).toHaveBeenCalledTimes(1);
  });

  it("blocks submission while the alias pattern lacks {user_id}", async () => {
    const user = userEvent.setup();
    renderDialog();

    const aliasInput = screen.getByLabelText("Key alias pattern");
    fireEvent.change(aliasInput, { target: { value: "same-for-all" } });
    const submit = screen.getByRole("button", { name: "Create keys" });
    expect(submit).toBeEnabled();

    await user.click(submit);

    expect(
      await screen.findByText("The pattern must contain {user_id} so every key gets a different alias"),
    ).toBeInTheDocument();
    expect(aliasInput).toHaveFocus();
    expect(POST).not.toHaveBeenCalled();
  });

  it("warns about members with no email address only once emailing is chosen", async () => {
    const user = userEvent.setup();
    renderDialog();

    expect(screen.queryByText("1 member has no email address on this team")).not.toBeInTheDocument();

    await user.click(screen.getByRole("checkbox", { name: "Email each member their key" }));

    expect(screen.getByText("1 member has no email address on this team")).toBeInTheDocument();
    expect(screen.getByText("bob")).toBeInTheDocument();
  });

  it("keeps the form open and shows the server error alert when the request fails", async () => {
    POST.mockRejectedValue(new Error("Only team admins can create keys"));
    const user = userEvent.setup();
    renderDialog();

    fireEvent.change(screen.getByLabelText("Expires after"), { target: { value: "30d" } });
    await user.click(screen.getByRole("button", { name: "Create keys" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Only team admins can create keys");
    expect(screen.getByLabelText("Expires after")).toHaveValue("30d");
    expect(screen.getByRole("button", { name: "Create keys" })).toBeEnabled();
    expect(onKeysCreated).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions and blocks Cancel and Escape while creating keys", async () => {
    let resolveRequest!: (value: unknown) => void;
    POST.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRequest = resolve;
        }),
    );
    const user = userEvent.setup();
    renderDialog();

    const submit = screen.getByRole("button", { name: "Create keys" });
    fireEvent.click(submit);
    fireEvent.click(submit);

    await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await user.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();

    resolveRequest({
      data: {
        total_requested: 1,
        created_keys: [{ user_id: "alice", key: "sk-alice-secret", email_status: "not_requested" }],
        skipped_members: [],
        failed_members: [],
        members_remaining: 0,
      },
    });
    expect(await screen.findByText("sk-alice-secret")).toBeInTheDocument();
  });

  it("does not refresh the team when every member was skipped", async () => {
    POST.mockResolvedValue({
      data: {
        total_requested: 1,
        created_keys: [],
        skipped_members: [{ user_id: "carol", reason: "Member already has an active key in this team" }],
        failed_members: [],
        members_remaining: 0,
      },
    });
    const user = userEvent.setup();
    renderDialog();

    await user.click(screen.getByRole("button", { name: "Create keys" }));

    expect(
      await screen.findByText("0 created, 1 skipped because they already have a key, 0 failed"),
    ).toBeInTheDocument();
    expect(onKeysCreated).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Download CSV" })).not.toBeInTheDocument();
  });

  it("marks cached key lists stale after keys are created so Virtual Keys shows them", async () => {
    POST.mockResolvedValue({
      data: {
        total_requested: 1,
        created_keys: [{ user_id: "alice", key: "sk-alice-secret", email_status: "not_requested" }],
        skipped_members: [],
        failed_members: [],
        members_remaining: 0,
      },
    });
    const cachedKeyList = [...keyKeys.all, "list"];
    testQueryClient.setQueryData(cachedKeyList, { keys: [] });
    const user = userEvent.setup();
    renderDialog();

    await user.click(screen.getByRole("button", { name: "Create keys" }));

    expect(await screen.findByText("sk-alice-secret")).toBeInTheDocument();
    expect(testQueryClient.getQueryState(cachedKeyList)?.isInvalidated).toBe(true);
  });
});
