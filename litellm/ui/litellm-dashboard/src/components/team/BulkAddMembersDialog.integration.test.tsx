import { fireEvent, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderWithProviders } from "../../../tests/test-utils";
import BulkAddMembersDialog from "./BulkAddMembersDialog";

const { POST } = vi.hoisted(() => ({ POST: vi.fn() }));
vi.mock("@/lib/http/api", () => ({ fetchClient: { POST } }));

const onClose = vi.fn();
const onMembersAdded = vi.fn();

const members = [{ role: "admin", user_id: "prof", user_email: "prof@uni.edu" }];

const renderDialog = () =>
  renderWithProviders(
    <BulkAddMembersDialog teamId="team-1" members={members} open onClose={onClose} onMembersAdded={onMembersAdded} />,
  );

const pasteEmails = (text: string) =>
  fireEvent.change(screen.getByLabelText("Email addresses"), { target: { value: text } });

describe("BulkAddMembersDialog", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("sends only the new, valid emails in one request and lists a result for each", async () => {
    POST.mockResolvedValue({
      data: { team_id: "team-1", updated_users: [{ user_id: "u1", user_email: "ada@uni.edu" }] },
    });
    const user = userEvent.setup();
    renderDialog();

    pasteEmails("ada@uni.edu\nbob@uni.edu\nnot-an-email\nada@uni.edu\nprof@uni.edu");
    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "5" } });

    expect(screen.getByText("3 entries will be skipped")).toBeInTheDocument();
    expect(screen.getByText(/not a valid email address/)).toBeInTheDocument();
    expect(screen.getByText(/listed more than once/)).toBeInTheDocument();
    expect(screen.getByText(/already a member of this team/)).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Add 2 members" }));

    expect(await screen.findByText("1 added, 1 already a member")).toBeInTheDocument();
    expect(POST).toHaveBeenCalledTimes(1);
    expect(POST).toHaveBeenCalledWith("/team/member_add", {
      body: {
        team_id: "team-1",
        member: [
          { user_email: "ada@uni.edu", role: "user" },
          { user_email: "bob@uni.edu", role: "user" },
        ],
        max_budget_in_team: 5,
      },
    });
    expect(screen.getByRole("row", { name: "ada@uni.edu Added" })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "bob@uni.edu Already a member" })).toBeInTheDocument();
    expect(onMembersAdded).toHaveBeenCalledTimes(1);
  });

  it("loads the emails from an uploaded CSV file", async () => {
    const user = userEvent.setup();
    renderDialog();

    const file = new File(["name,email\nAda,ada@uni.edu\nBob,bob@uni.edu\n"], "roster.csv", { type: "text/csv" });
    await user.upload(screen.getByLabelText("Or upload a CSV file"), file);

    expect(await screen.findByRole("button", { name: "Add 2 members" })).toBeEnabled();
  });

  it("keeps the list and shows the proxy's reason when the request fails", async () => {
    POST.mockRejectedValue(new Error("Team member budget exceeds the team budget"));
    const user = userEvent.setup();
    renderDialog();

    pasteEmails("ada@uni.edu");
    await user.click(screen.getByRole("button", { name: "Add 1 member" }));

    expect(await screen.findByText("Team member budget exceeds the team budget")).toBeInTheDocument();
    expect(screen.getByText("1 member was not added")).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "ada@uni.edu Not added" })).toBeInTheDocument();
    expect(onMembersAdded).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Back to the list" }));

    expect(screen.getByLabelText("Email addresses")).toHaveValue("ada@uni.edu");
  });

  it("sends a long list 50 at a time and loses only the part whose request fails", async () => {
    const roster = Array.from({ length: 120 }, (_, index) => `student${index}@uni.edu`);
    POST.mockImplementation((_path: string, { body }: { body: { member: { user_email: string }[] } }) =>
      body.member[0].user_email === "student50@uni.edu"
        ? Promise.reject(new Error("Request timed out"))
        : Promise.resolve({
            data: {
              team_id: "team-1",
              updated_users: body.member.map((member) => ({
                user_id: member.user_email,
                user_email: member.user_email,
              })),
            },
          }),
    );
    const user = userEvent.setup();
    renderDialog();

    pasteEmails(roster.join("\n"));
    await user.click(screen.getByRole("button", { name: "Add 120 members" }));

    expect(await screen.findByText("70 added, 0 already a member")).toBeInTheDocument();
    expect(POST.mock.calls.map(([, { body }]) => body.member.length)).toEqual([50, 50, 20]);
    expect(
      POST.mock.calls.flatMap(([, { body }]) => body.member.map((member: { user_email: string }) => member.user_email)),
    ).toEqual(roster);
    expect(screen.getByText("50 members were not added")).toBeInTheDocument();
    expect(screen.getByText("Request timed out")).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "student49@uni.edu Added" })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "student50@uni.edu Not added" })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "student99@uni.edu Not added" })).toBeInTheDocument();
    expect(screen.getByRole("row", { name: "student100@uni.edu Added" })).toBeInTheDocument();
    expect(onMembersAdded).toHaveBeenCalledTimes(1);
  });

  it("blocks submission for an empty list, a bad budget or more than 500 emails", async () => {
    const user = userEvent.setup();
    renderDialog();

    const submit = screen.getByRole("button", { name: "Add 0 members" });
    expect(submit).toBeEnabled();
    await user.click(submit);
    expect(await screen.findByText("Enter at least one new valid email address.")).toBeInTheDocument();
    expect(screen.getByLabelText("Email addresses")).toHaveFocus();
    expect(POST).not.toHaveBeenCalled();

    pasteEmails("ada@uni.edu");
    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "-3" } });
    await user.click(screen.getByRole("button", { name: "Add 1 member" }));
    expect(await screen.findByText("Enter a number that is 0 or more.")).toBeInTheDocument();
    expect(screen.getByLabelText("Member budget (USD)")).toHaveFocus();
    expect(POST).not.toHaveBeenCalled();

    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "" } });
    pasteEmails(Array.from({ length: 501 }, (_, index) => `student${index}@uni.edu`).join("\n"));
    await user.click(screen.getByRole("button", { name: "Add 501 members" }));
    expect(
      await screen.findByText("At most 500 members can be added at once. Split the list and add it in parts."),
    ).toBeInTheDocument();
    expect(POST).not.toHaveBeenCalled();
  });

  it("locks duplicate submissions and blocks Cancel and Escape while adding members", async () => {
    let resolveRequest!: (value: unknown) => void;
    POST.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveRequest = resolve;
        }),
    );
    const user = userEvent.setup();
    renderDialog();

    pasteEmails("ada@uni.edu");
    const submit = screen.getByRole("button", { name: "Add 1 member" });
    fireEvent.click(submit);
    fireEvent.click(submit);

    await waitFor(() => expect(POST).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("button", { name: "Cancel" })).toBeDisabled();
    await user.keyboard("{Escape}");
    expect(onClose).not.toHaveBeenCalled();

    resolveRequest({ data: { team_id: "team-1", updated_users: [{ user_id: "u1", user_email: "ada@uni.edu" }] } });
    expect(await screen.findByText("1 added, 0 already a member")).toBeInTheDocument();
  });

  it("resets form inputs and submission results when dismissed through the dialog close button", async () => {
    POST.mockResolvedValue({
      data: { team_id: "team-1", updated_users: [{ user_id: "u1", user_email: "ada@uni.edu" }] },
    });
    const user = userEvent.setup();
    renderDialog();

    pasteEmails("ada@uni.edu");
    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "12" } });
    await user.click(screen.getByRole("button", { name: "Add 1 member" }));
    expect(await screen.findByText("1 added, 0 already a member")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Close", hidden: false }));

    expect(onClose).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText("Email addresses")).toHaveValue("");
    expect(screen.getByLabelText("Member budget (USD)")).toHaveValue("");
  });
});
