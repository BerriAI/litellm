import userEvent from "@testing-library/user-event";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, renderWithProviders, screen, testQueryClient, waitFor } from "@/../tests/test-utils";
import { type ChangeDetail, useChangeAction } from "./changeRequests";
import { ProposalEditor } from "./ProposalEditor";

const network = vi.fn<typeof fetch>();

function Editor(props: Omit<ComponentProps<typeof ProposalEditor>, "action">) {
  const action = useChangeAction();
  return <ProposalEditor {...props} action={action} />;
}
const agent = {
  agent_id: "agent-1",
  agent_name: "Invoice reader",
  version: 2,
  agent_card_params: { description: "Reads invoices", url: "https://proxy.example/a2a/agent-1", skills: [] },
  litellm_params: { model: "old-model" },
};
const movedCard = { ...agent.agent_card_params, description: "Reads bills" };
const moved = { ...agent, version: 3, agent_card_params: movedCard, litellm_params: { model: "newer-model" } };

const accepted = () => Response.json({ id: "p1", status: "proposed" }, { status: 201 });
const refusal = (status: number, code: string, field?: string) => () =>
  Response.json({ detail: { code, message: "Destination not allowed.", field } }, { status });
const sent = () => network.mock.calls.map(([, init]) => JSON.parse(String(init?.body)));
const answers = (...writes: (() => Response)[]) => {
  const queue = writes[Symbol.iterator]();
  network.mockImplementation(async () => (queue.next().value ?? (() => Response.error()))());
};

const box = (name: string) => screen.getByRole("textbox", { name });
const write = (name: string, value: string) => fireEvent.change(box(name), { target: { value } });
const send = () => screen.getByRole("button", { name: "Send for review" });

beforeEach(() => {
  network.mockReset();
  vi.stubGlobal("fetch", network);
});

afterEach(() => {
  testQueryClient.clear();
  vi.unstubAllGlobals();
});

describe("ProposalEditor", () => {
  it("sends only what the member changed, once", async () => {
    answers(accepted);
    const onSent = vi.fn();
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={onSent} />);

    expect(box("Description")).toHaveValue("Reads invoices");
    expect(send()).toBeDisabled();
    write("Model", "new-model");
    fireEvent.click(send());
    fireEvent.click(send());

    await waitFor(() => expect(onSent).toHaveBeenCalledExactlyOnceWith("p1"));
    await waitFor(() => expect(send()).toHaveTextContent("Send for review"));
    expect(send()).toBeDisabled();
    fireEvent.click(send());
    expect(sent()).toEqual([
      {
        resource_type: "agent",
        team_id: "team-1",
        resource_id: "agent-1",
        made_from: 2,
        change: { litellm_params: { model: "new-model" } },
      },
    ]);
  });

  it("keeps what the member typed when the agent moved on, and says what it holds now", async () => {
    answers(refusal(409, "stale_version"), accepted);
    const onSent = vi.fn();
    const editor = { team: "team-1", onSent };
    const view = renderWithProviders(<Editor {...editor} agent={agent} />);
    const user = userEvent.setup();
    write("Description", "Reads and files invoices");

    await user.click(send());
    expect(await screen.findByRole("alert")).toHaveTextContent("The agent changed in the meantime.");
    expect(send()).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "Reload" }));
    await waitFor(() => expect(screen.queryByText(/The agent changed in the meantime/)).not.toBeInTheDocument());
    view.rerender(<Editor {...editor} agent={moved} />);

    expect(screen.getByRole("alert")).toHaveTextContent("What you typed is kept.");
    expect(box("Description")).toHaveValue("Reads and files invoices");
    expect(box("Model")).toHaveValue("newer-model");
    expect(screen.getByText("Now on the agent: Reads bills")).toBeInTheDocument();
    await user.click(send());

    await waitFor(() => expect(onSent).toHaveBeenCalledOnce());
    expect(sent()[1]).toMatchObject({ made_from: 3 });
    expect(sent()[1].change).toEqual({ agent_card_params: { description: "Reads and files invoices" } });
  });

  it("shows the agent's value, not the earlier proposal's, when a rejected one is sent again", () => {
    const suggested_change = {
      agent_card_params: { description: "Reads receipts", url: "https://upstream.example" },
      litellm_params: { model: "big-model" },
      static_headers: { "x-team": "finance" },
    };
    const earlier: ChangeDetail = {
      id: "p1",
      resource_type: "agent",
      resource_id: "agent-1",
      team_id: "team-1",
      kind: "proposal_edit",
      made_from: 2,
      version: null,
      restored_from: null,
      status: "rejected",
      created_by: "sam",
      created_at: "2026-09-01T12:00:00Z",
      decided_by: "ada",
      decided_at: "2026-09-02T12:00:00Z",
      note: null,
      config: null,
      diff: null,
      suggested_change,
      current_version: 3,
      actions: [],
    };
    renderWithProviders(<Editor team="team-1" agent={moved} earlier={earlier} onSent={vi.fn()} />);
    const onAgent = () => screen.getAllByText(/Now on the agent/).map((line) => line.textContent);

    expect(onAgent()).toEqual(["Now on the agent: Reads bills", "Now on the agent: newer-model"]);
    write("Description", "Reads and files receipts");

    expect(onAgent()).toEqual(["Now on the agent: Reads bills", "Now on the agent: newer-model"]);
  });

  it("warns before sending again after a lost answer", async () => {
    answers(() => Response.error());
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={vi.fn()} />);
    const user = userEvent.setup();
    write("Model", "new-model");
    await user.click(send());

    expect(await screen.findByRole("alert")).toHaveTextContent("No answer came back");
    expect(send()).toBeDisabled();
    await user.click(screen.getByRole("button", { name: "I checked, send again" }));

    await waitFor(() => expect(send()).toBeEnabled());
    expect(box("Model")).toHaveValue("new-model");
  });

  it("names the refused field and keeps the draft", async () => {
    answers(refusal(400, "invalid_field", "agent_card_params.url"));
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={vi.fn()} />);
    write("Agent URL", "http://127.0.0.1");
    await userEvent.setup().click(send());

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("The proxy did not accept agent_card_params.url.");
    expect(alert).toHaveTextContent("Destination not allowed.");
    expect(box("Agent URL")).toHaveValue("http://127.0.0.1");
    expect(send()).toBeEnabled();
  });

  it("says which field is not valid before anything is sent", () => {
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={vi.fn()} />);

    write("Cost per request (USD)", "free");

    expect(screen.getByRole("status")).toHaveTextContent("Check the field: Cost per request (USD).");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    fireEvent.blur(box("Cost per request (USD)"));
    expect(screen.getByRole("alert")).toHaveTextContent("Check the field: Cost per request (USD).");
    expect(box("Cost per request (USD)")).toHaveAttribute("aria-invalid", "true");
    expect(box("Cost per request (USD)")).toHaveAccessibleDescription("Check the field: Cost per request (USD).");
    expect(send()).toBeDisabled();
    expect(network).not.toHaveBeenCalled();
  });

  it("names a new agent and offers no streaming switch on an edit", () => {
    renderWithProviders(<Editor team="team-1" onSent={vi.fn()} />);

    expect(box("Name")).toHaveValue("");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Check the field: Name.");
    fireEvent.blur(box("Name"));
    expect(screen.getByRole("alert")).toHaveTextContent("Check the field: Name.");
    expect(screen.getByRole("checkbox", { name: "Supports streaming" })).not.toBeChecked();
  });

  it("keeps the form still until a click that leaves a field has finished", async () => {
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={vi.fn()} />);

    write("Cost per request (USD)", "free");
    fireEvent.pointerDown(screen.getByRole("button", { name: "More settings" }));
    fireEvent.blur(box("Cost per request (USD)"));

    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    fireEvent.pointerUp(screen.getByRole("button", { name: "More settings" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "More settings" }));
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(await screen.findByRole("alert")).toHaveTextContent("Check the field: Cost per request (USD).");
  });

  it("names the field in the way when it is inside closed settings", async () => {
    renderWithProviders(<Editor team="team-1" agent={agent} onSent={vi.fn()} />);
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "More settings" }));
    write("Skills", "{");
    await user.click(screen.getByRole("button", { name: "More settings" }));

    expect(screen.queryByRole("textbox", { name: "Skills" })).not.toBeInTheDocument();
    expect(screen.getByRole("status")).toHaveTextContent("Check the field: Skills.");
    expect(send()).toBeDisabled();
  });
});
