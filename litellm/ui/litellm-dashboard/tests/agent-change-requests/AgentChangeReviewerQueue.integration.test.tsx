import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { subHours } from "date-fns";
import { describe, expect, it, vi } from "vitest";

import { AgentChangeReviewerQueue } from "./AgentChangeReviewerQueue";
import type { AgentChangePage, AgentChangeReviewerApi, ReviewedAgentChange } from "./reviewerApi";

function reviewerApi() {
  const review: ReviewedAgentChange = {
    id: "request-one",
    agentName: "hr-helper",
    operation: "Update",
    revision: 4,
    status: "Pending",
    canDecide: true,
    spec: [{ field: "Description", value: "Help HR update handbooks" }],
    diff: [{ field: "Credential", before: null, after: "[redacted]" }],
    checks: [{ name: "Card validation", result: "Passed", checkedAt: subHours(Date.now(), 6).toISOString() }],
    policyReason: "Credential changes require a proxy admin.",
    decisionNote: null,
  };
  const api = {
    listPending: vi.fn<AgentChangeReviewerApi["listPending"]>().mockResolvedValue({
      requests: [{ id: review.id, agentName: review.agentName, operation: "Update", revision: 3, status: "Pending" }],
      nextCursor: null,
    }),
    readForReview: vi.fn<AgentChangeReviewerApi["readForReview"]>().mockResolvedValue(review),
    decide: vi.fn<AgentChangeReviewerApi["decide"]>().mockResolvedValue("recorded"),
  };
  return { api, review };
}

async function openRequest(api: AgentChangeReviewerApi) {
  const user = userEvent.setup();
  render(<AgentChangeReviewerQueue api={api} />);
  await user.click(await screen.findByRole("button", { name: "hr-helper" }));
  await screen.findByRole("heading", { name: "hr-helper" });
  return user;
}

describe("Agent change review queue", () => {
  it("shows the exact opened revision and sends it with the decision note", async () => {
    const { api, review } = reviewerApi();
    api.readForReview.mockResolvedValueOnce(review).mockResolvedValueOnce({
      ...review,
      status: "Applied",
      decisionNote: "Reviewed the credential change.",
    });
    const user = await openRequest(api);

    expect(screen.getByText("Update · Revision 4 · Pending")).toBeVisible();
    expect(
      within(screen.getByRole("region", { name: "Proposed agent settings" })).getByText("Help HR update handbooks"),
    ).toBeVisible();
    const row = within(screen.getByRole("table", { name: "Revision diff" })).getByRole("row", { name: /Credential/ });
    expect(within(row).getByRole("cell", { name: "Not set" })).toBeVisible();
    expect(within(row).getByRole("cell", { name: "[redacted]" })).toBeVisible();
    expect(within(screen.getByRole("region", { name: "Checks" })).getByText("about 6 hours ago")).toBeVisible();
    expect(screen.getByText("Credential changes require a proxy admin.")).toBeVisible();

    await user.type(screen.getByRole("textbox", { name: "Decision note" }), "Reviewed the credential change.");
    await user.click(screen.getByRole("button", { name: "Approve" }));

    const decision = {
      id: review.id,
      decision: "approve",
      expectedRevision: 4,
      note: "Reviewed the credential change.",
    };
    expect(api.decide).toHaveBeenCalledExactlyOnceWith(decision);
    expect(await screen.findByText("Update · Revision 4 · Applied")).toBeVisible();
    expect(screen.getByText("Decision note: Reviewed the credential change.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
  });

  it("requires a rejection note and a fresh review after a revision conflict", async () => {
    const { api, review } = reviewerApi();
    api.readForReview.mockResolvedValueOnce(review).mockResolvedValueOnce({ ...review, revision: 5 });
    api.decide.mockResolvedValue("conflict");
    const user = await openRequest(api);
    const reject = screen.getByRole("button", { name: "Reject" });

    expect(reject).toBeDisabled();
    await user.type(screen.getByRole("textbox", { name: "Decision note" }), "Use the approved destination.");
    await user.click(reject);

    const decision = {
      id: review.id,
      decision: "reject",
      expectedRevision: 4,
      note: "Use the approved destination.",
    };
    expect(api.decide).toHaveBeenCalledExactlyOnceWith(decision);
    expect(await screen.findByRole("alert")).toHaveTextContent("This request changed");
    expect(screen.getByRole("button", { name: "Approve" })).toBeDisabled();
    expect(api.readForReview).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Reload" }));
    expect(await screen.findByText("Update · Revision 5 · Pending")).toBeVisible();
    expect(screen.getByRole("textbox", { name: "Decision note" })).toHaveValue("");
  });

  it("cannot send a second decision if the original response was lost", async () => {
    const { api, review } = reviewerApi();
    const response = Promise.withResolvers<"recorded">();
    api.decide.mockReturnValue(response.promise);
    api.readForReview.mockResolvedValueOnce(review).mockResolvedValueOnce({ ...review, status: "Applied" });
    const user = await openRequest(api);

    const approve = screen.getByRole("button", { name: "Approve" });
    await user.dblClick(approve);
    expect(screen.getByText("Recording decision…")).toBeVisible();
    response.reject(new Error("Proxy diagnostic that must stay private"));

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the decision");
    expect(screen.queryByText("Proxy diagnostic that must stay private")).not.toBeInTheDocument();
    await user.click(approve);
    expect(api.decide).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole("button", { name: "Reload" }));
    expect(await screen.findByText("Update · Revision 4 · Applied")).toBeVisible();
  });

  it("does not offer a decision when the server denies it", async () => {
    const { api, review } = reviewerApi();
    api.readForReview.mockResolvedValue({ ...review, canDecide: false });
    await openRequest(api);

    expect(screen.getByText("Credential changes require a proxy admin.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Reject" })).not.toBeInTheDocument();
  });

  it("does not display stale queue contents while a scoped page is loading", async () => {
    const { api } = reviewerApi();
    const secondPage = Promise.withResolvers<AgentChangePage>();
    api.listPending.mockImplementation(async (cursor) =>
      cursor === null
        ? {
            requests: [
              { id: "request-one", agentName: "hr-helper", operation: "Update", revision: 3, status: "Pending" },
            ],
            nextCursor: "second-page",
          }
        : secondPage.promise,
    );
    const user = userEvent.setup();
    render(<AgentChangeReviewerQueue api={api} />);
    await user.click(await screen.findByRole("button", { name: "Next page" }));

    expect(screen.getByRole("status")).toHaveTextContent("Loading the review queue");
    expect(screen.queryByRole("button", { name: "hr-helper" })).not.toBeInTheDocument();
    secondPage.resolve({ requests: [], nextCursor: null });
    expect(await screen.findByText("No agent change requests to review.")).toBeVisible();

    await user.click(screen.getByRole("button", { name: "Previous page" }));
    expect(await screen.findByRole("button", { name: "hr-helper" })).toBeVisible();
  });
});
