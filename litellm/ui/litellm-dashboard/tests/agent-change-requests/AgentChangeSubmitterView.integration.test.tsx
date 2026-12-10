import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { AgentChangeSubmitterView } from "./AgentChangeSubmitterView";
import type { AgentChangeSubmitterApi, MyAgentChange } from "./submitterApi";

const agentRequest: MyAgentChange = {
  id: "request-one",
  agentName: "hr-helper",
  status: "Pending",
  revision: 4,
  operation: "Update",
  rejectionNote: null,
  proposal: { kind: "update", agentId: "agent-one", description: "Existing proposal" },
};

function submitterApi(request: MyAgentChange = agentRequest) {
  return {
    listMine: vi.fn<AgentChangeSubmitterApi["listMine"]>().mockResolvedValue({ requests: [request], nextCursor: null }),
    readMine: vi.fn<AgentChangeSubmitterApi["readMine"]>().mockResolvedValue(request),
    submit: vi.fn<AgentChangeSubmitterApi["submit"]>().mockResolvedValue({ status: "submitted", id: request.id }),
    change: vi.fn<AgentChangeSubmitterApi["change"]>().mockResolvedValue("recorded"),
  };
}

async function openRequest(api: AgentChangeSubmitterApi) {
  const user = userEvent.setup();
  render(<AgentChangeSubmitterView api={api} />);
  await user.click(await screen.findByRole("button", { name: "hr-helper" }));
  await screen.findByRole("heading", { name: "hr-helper" });
  return user;
}

describe("My agent change requests", () => {
  it("resumes an uncertain submission from My requests with the same payload and key", async () => {
    const request: MyAgentChange = {
      ...agentRequest,
      operation: "Create",
      revision: 1,
      proposal: {
        kind: "create",
        agentName: "hr-helper",
        teamId: "hr-platform",
        cardUrl: "https://agent.example.org/card",
        description: "",
      },
    };
    const api = submitterApi(request);
    api.listMine.mockResolvedValueOnce({ requests: [], nextCursor: null });
    api.submit.mockRejectedValueOnce(new Error("Proxy diagnostic that must stay private"));
    const user = userEvent.setup();
    render(<AgentChangeSubmitterView api={api} />);

    await user.click(screen.getByRole("button", { name: "New agent request" }));
    fireEvent.change(screen.getByLabelText("Agent name"), { target: { value: "hr-helper" } });
    fireEvent.change(screen.getByLabelText("Owning team ID"), { target: { value: "hr-platform" } });
    fireEvent.change(screen.getByLabelText("Agent card URL"), { target: { value: "https://agent.example.org/card" } });
    await user.click(screen.getByRole("button", { name: "Submit for review" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not confirm the submission");
    expect(screen.queryByText("Proxy diagnostic that must stay private")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Back to My requests" }));
    expect(await screen.findByRole("button", { name: "hr-helper" })).toBeVisible();
    expect(screen.queryByRole("button", { name: "New agent request" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Resume submission" }));
    expect(screen.queryByRole("button", { name: "Submit for review" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Retry submission" }));

    expect(await screen.findByText("Create · Revision 1 · Pending")).toBeVisible();
    expect(api.submit).toHaveBeenCalledTimes(2);
    const firstSubmission = api.submit.mock.calls[0][0];
    expect(firstSubmission.proposal).toEqual(request.proposal);
    expect(firstSubmission.idempotencyKey).not.toBe("");
    expect(api.submit).toHaveBeenLastCalledWith(firstSubmission);
  });

  it("uses the same agent and the open revision when submitting an edit", async () => {
    const api = submitterApi();
    api.readMine.mockResolvedValueOnce(agentRequest).mockResolvedValueOnce({ ...agentRequest, revision: 5 });
    const user = await openRequest(api);
    await user.click(screen.getByRole("button", { name: "Revise" }));
    expect(screen.getByLabelText("Description")).toHaveValue("Existing proposal");
    expect(screen.queryByLabelText("Agent ID")).not.toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Description"), { target: { value: "Revised proposal" } });
    await user.click(screen.getByRole("button", { name: "Submit revision" }));

    const command = {
      kind: "revise",
      id: agentRequest.id,
      expectedRevision: 4,
      proposal: { kind: "update", agentId: "agent-one", description: "Revised proposal" },
    };
    expect(api.change).toHaveBeenCalledExactlyOnceWith(command);
    expect(await screen.findByText("Update · Revision 5 · Pending")).toBeVisible();
  });

  it("shows a stale request without rebasing it until the author asks", async () => {
    const request: MyAgentChange = { ...agentRequest, status: "Stale" };
    const api = submitterApi(request);
    api.readMine.mockResolvedValueOnce(request).mockResolvedValueOnce({ ...agentRequest, revision: 5 });
    const user = await openRequest(api);
    expect(screen.getByText("Update · Revision 4 · Stale")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Revise" })).not.toBeInTheDocument();
    expect(api.change).not.toHaveBeenCalled();

    await user.click(screen.getByRole("button", { name: "Rebase request" }));

    expect(api.change).toHaveBeenCalledExactlyOnceWith({ id: request.id, expectedRevision: 4, kind: "rebase" });
    expect(await screen.findByText("Update · Revision 5 · Pending")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Rebase request" })).not.toBeInTheDocument();
  });

  it("does not retry withdrawal over a newer decision and shows the stored rejection note on reload", async () => {
    const api = submitterApi();
    api.change.mockResolvedValueOnce("conflict");
    api.readMine.mockResolvedValueOnce(agentRequest).mockResolvedValueOnce({
      ...agentRequest,
      status: "Rejected",
      rejectionNote: "Use the private HR endpoint.",
    });
    const user = await openRequest(api);
    await user.click(screen.getByRole("button", { name: "Withdraw request" }));

    expect(api.change).toHaveBeenCalledExactlyOnceWith({ id: agentRequest.id, expectedRevision: 4, kind: "withdraw" });
    expect(await screen.findByRole("alert")).toHaveTextContent("This request changed");
    expect(screen.queryByRole("button", { name: "Withdraw request" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reload" }));

    expect(await screen.findByText("Rejection note: Use the private HR endpoint.")).toBeVisible();
    expect(screen.queryByRole("button", { name: "Withdraw request" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Revise" })).not.toBeInTheDocument();
  });

  it("sends only the agent ID for a retirement proposal", async () => {
    const api = submitterApi();
    const user = userEvent.setup();
    render(<AgentChangeSubmitterView api={api} />);
    await user.click(screen.getByRole("button", { name: "New agent request" }));
    fireEvent.change(screen.getByLabelText("Agent card URL"), { target: { value: "https://agent.example.org/card" } });
    await user.selectOptions(screen.getByRole("combobox", { name: "Change" }), "retire");
    expect(screen.queryByLabelText("Agent card URL")).not.toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Agent ID"), { target: { value: "agent-one" } });
    await user.click(screen.getByRole("button", { name: "Submit for review" }));
    await screen.findByRole("heading", { name: "hr-helper" });

    expect(api.submit).toHaveBeenCalledTimes(1);
    expect(api.submit.mock.calls[0][0].proposal).toEqual({ kind: "retire", agentId: "agent-one" });
  });
});
