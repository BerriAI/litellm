import { fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders as render, testQueryClient } from "@/../tests/test-utils";

import { decideChangeRequestCall, type ChangeRequest } from "@/components/networking";
import { ApiError } from "@/lib/http/client";
import { toast } from "@/lib/toast";

import AgentChangeDecision from "./AgentChangeDecision";

vi.mock("@/components/networking", () => ({
  decideChangeRequestCall: vi.fn(),
}));

const proposal = { id: "cr-1", resource_id: "agent-1" } as ChangeRequest;

const renderDecision = (onDecided = vi.fn()) => {
  render(
    <AgentChangeDecision
      proposal={proposal}
      agentName="billing-bot"
      liveAvailable
      accessToken="test-token"
      onDecided={onDecided}
    />,
  );
  return onDecided;
};

describe("AgentChangeDecision", () => {
  beforeEach(() => {
    testQueryClient.clear();
    vi.mocked(decideChangeRequestCall).mockReset().mockResolvedValue(proposal);
    vi.mocked(toast.success).mockReset();
    vi.mocked(toast.error).mockReset();
  });

  it("deploys the proposal and reloads the queue", async () => {
    const user = userEvent.setup();
    const onDecided = renderDecision();

    await user.click(screen.getByRole("button", { name: "Deploy" }));

    expect(decideChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1", { deploy: true, note: undefined });
    expect(toast.success).toHaveBeenCalledWith("Deployed billing-bot");
    expect(onDecided).toHaveBeenCalledTimes(1);
  });

  it("asks for no note on a deploy, which ignores one", async () => {
    const user = userEvent.setup();
    renderDecision();

    expect(screen.queryByLabelText("Note for billing-bot")).not.toBeInTheDocument();
    await user.click(screen.getByRole("button", { name: "Reject" }));
    expect(screen.getByLabelText("Note for billing-bot")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Note for billing-bot"), { target: { value: "not this one" } });
    await user.click(screen.getByRole("button", { name: "Deploy" }));

    expect(decideChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1", { deploy: true });
    expect(vi.mocked(decideChangeRequestCall).mock.calls[0][2].note).toBeUndefined();
  });

  it("rejects the proposal with the note the admin typed", async () => {
    const user = userEvent.setup();
    const onDecided = renderDecision();

    await user.click(screen.getByRole("button", { name: "Reject" }));
    expect(decideChangeRequestCall).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText("Note for billing-bot"), {
      target: { value: " Use the shared model instead " },
    });
    await user.click(screen.getByRole("button", { name: "Confirm rejection" }));

    expect(decideChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1", {
      deploy: false,
      note: "Use the shared model instead",
    });
    expect(toast.success).toHaveBeenCalledWith("Rejected the change to billing-bot");
    expect(onDecided).toHaveBeenCalledTimes(1);
  });

  it("preserves line breaks when an admin pastes a rejection note", async () => {
    const user = userEvent.setup();
    renderDecision();
    await user.click(screen.getByRole("button", { name: "Reject" }));
    await user.click(screen.getByLabelText("Note for billing-bot"));
    await user.paste("  Keep the old model.\n\nReview the limit.  ");
    await user.click(screen.getByRole("button", { name: "Confirm rejection" }));

    expect(decideChangeRequestCall).toHaveBeenCalledWith("test-token", "cr-1", {
      deploy: false,
      note: "Keep the old model.\n\nReview the limit.",
    });
  });

  it("shows the server's message on a 409 from a stale page and still reloads the queue", async () => {
    const user = userEvent.setup();
    vi.mocked(decideChangeRequestCall).mockRejectedValue(
      new ApiError("Agent agent-1 changed after this proposal was made", 409, {}),
    );
    const onDecided = renderDecision();

    await user.click(screen.getByRole("button", { name: "Deploy" }));

    expect(toast.error).toHaveBeenCalledWith("Could not decide the change to billing-bot", {
      description: "Agent agent-1 changed after this proposal was made",
    });
    expect(toast.success).not.toHaveBeenCalled();
    expect(onDecided).toHaveBeenCalledTimes(1);
  });
});
