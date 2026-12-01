import { fireEvent, screen } from "@testing-library/react";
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
    expect(onMembersAdded).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Back to the list" }));

    expect(screen.getByLabelText("Email addresses")).toHaveValue("ada@uni.edu");
  });

  it("blocks submission for an empty list, a bad budget or more than 500 emails", () => {
    renderDialog();

    expect(screen.getByRole("button", { name: "Add 0 members" })).toBeDisabled();

    pasteEmails("ada@uni.edu");
    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "-3" } });
    expect(screen.getByRole("button", { name: "Add 1 member" })).toBeDisabled();
    expect(screen.getByText("Enter a number that is 0 or more.")).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Member budget (USD)"), { target: { value: "" } });
    pasteEmails(Array.from({ length: 501 }, (_, index) => `student${index}@uni.edu`).join("\n"));
    expect(screen.getByRole("button", { name: "Add 501 members" })).toBeDisabled();
    expect(
      screen.getByText("At most 500 members can be added at once. Split the list and add it in parts."),
    ).toBeInTheDocument();
  });
});
