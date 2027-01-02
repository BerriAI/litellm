import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import React from "react";
import { describe, expect, it, vi, type Mock } from "vitest";

vi.mock("@/components/ModelSelect/ModelSelect", () => ({
  ModelSelect: ({ onChange }: { onChange: (values: string[]) => void }) => (
    <button type="button" onClick={() => onChange(["gpt-5.2"])}>
      set-models
    </button>
  ),
}));
vi.mock("@/components/vector_store_management/VectorStoreSelector", () => ({
  default: ({
    id,
    onChange,
    "aria-describedby": describedBy,
  }: {
    id?: string;
    onChange: (values: string[]) => void;
    "aria-describedby"?: string;
  }) => (
    <button type="button" id={id} aria-describedby={describedBy} onClick={() => onChange(["store-a"])}>
      set-vector-stores
    </button>
  ),
}));
vi.mock("@/app/(dashboard)/hooks/agents/useAgents", () => ({
  useAgents: () => ({ data: { agents: [{ agent_id: "agent-1", agent_name: "Support Agent" }] } }),
}));
vi.mock("@/app/(dashboard)/hooks/mcpServers/useMCPServers", () => ({
  useMCPServers: () => ({ data: [{ server_id: "srv-1", server_name: "GitHub MCP" }] }),
}));

import type { AccessGroupResponse } from "@/app/(dashboard)/hooks/accessGroups/useAccessGroups";
import { ApiError } from "@/lib/http/client";
import type { AccessGroupCreateBody } from "./mapper";
import { AccessGroupCreateDialog } from "./AccessGroupCreateDialog";

const Harness = ({
  createAccessGroup,
}: {
  createAccessGroup: (body: AccessGroupCreateBody) => Promise<AccessGroupResponse | undefined>;
}) => {
  const [open, setOpen] = React.useState(true);
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        reopen
      </button>
      <AccessGroupCreateDialog open={open} onOpenChange={setOpen} createAccessGroup={createAccessGroup} />
    </>
  );
};

const renderDialog = (overrides?: { createAccessGroup?: Mock }) => {
  const createAccessGroup = overrides?.createAccessGroup ?? vi.fn().mockResolvedValue({});
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <QueryClientProvider client={queryClient}>
      <Harness createAccessGroup={createAccessGroup} />
    </QueryClientProvider>,
  );
  return { createAccessGroup };
};

describe("AccessGroupCreateDialog", () => {
  it("blocks submit and shows an error when the name is missing", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    await user.click(screen.getByRole("button", { name: "Create Group" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Please enter the access group name");
    expect(createAccessGroup).not.toHaveBeenCalled();
  });

  it("returns to the General Info tab when submitting an invalid form from another tab", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    await user.click(screen.getByRole("tab", { name: "Models" }));
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "Create Group" }));

    expect(await screen.findByLabelText("Group Name")).toBeInTheDocument();
    expect(await screen.findByRole("alert")).toHaveTextContent("Please enter the access group name");
    expect(createAccessGroup).not.toHaveBeenCalled();
  });

  it("sends only the group name for a minimal create and closes the dialog", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    await user.type(screen.getByLabelText("Group Name"), "prod-models");
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    expect(createAccessGroup.mock.calls[0][0]).toStrictEqual({ access_group_name: "prod-models" });
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());
  });

  it("maps the description and model selections into the create body", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    await user.type(screen.getByLabelText("Group Name"), "prod-models");
    await user.type(screen.getByLabelText("Description"), "engineering access");
    await user.click(screen.getByRole("tab", { name: "Models" }));
    await user.click(screen.getByRole("button", { name: "set-models" }));
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    expect(createAccessGroup.mock.calls[0][0]).toStrictEqual({
      access_group_name: "prod-models",
      description: "engineering access",
      access_model_names: ["gpt-5.2"],
    });
  });

  it("sends MCP servers and agents picked from the chip selectors as ids", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    await user.type(screen.getByLabelText("Group Name"), "mcp-group");
    await user.click(screen.getByRole("tab", { name: "MCP Servers" }));
    await user.click(screen.getByLabelText("Allowed MCP Servers"));
    await user.click(await screen.findByRole("option", { name: "GitHub MCP" }));
    expect(screen.getByLabelText("GitHub MCP")).toHaveAttribute("data-slot", "combobox-chip");
    await user.keyboard("{Escape}");

    await user.click(screen.getByRole("tab", { name: "Agents" }));
    await user.click(screen.getByLabelText("Allowed Agents"));
    await user.click(await screen.findByRole("option", { name: "Support Agent" }));
    await user.keyboard("{Escape}");
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    expect(createAccessGroup.mock.calls[0][0]).toStrictEqual({
      access_group_name: "mcp-group",
      access_mcp_server_ids: ["srv-1"],
      access_agent_ids: ["agent-1"],
    });
  });

  it("sends the vector stores picked on the Vector Stores tab", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog();

    fireEvent.change(screen.getByLabelText("Group Name"), { target: { value: "kb-readers" } });
    await user.click(screen.getByRole("tab", { name: "Vector Stores" }));
    const picker = screen.getByLabelText("Allowed Vector Stores");
    expect(picker).toHaveAccessibleDescription(/adding one here limits a team or key that has no limit today/);
    await user.click(picker);
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    expect(createAccessGroup.mock.calls[0][0]).toStrictEqual({
      access_group_name: "kb-readers",
      access_vector_store_ids: ["store-a"],
    });
  });

  it("keeps the dialog open with the entered values when the create fails", async () => {
    const user = userEvent.setup();
    const { createAccessGroup } = renderDialog({
      createAccessGroup: vi.fn().mockRejectedValue(new Error("boom")),
    });

    await user.type(screen.getByLabelText("Group Name"), "prod-models");
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    expect(screen.getByLabelText("Group Name")).toHaveValue("prod-models");
  });

  it("resets the form when the dialog is cancelled and reopened", async () => {
    const user = userEvent.setup();
    renderDialog();

    await user.type(screen.getByLabelText("Group Name"), "abandoned");
    await user.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "reopen" }));
    expect(screen.getByLabelText("Group Name")).toHaveValue("");
  });

  it("resets the form when the dialog is dismissed with Escape and reopened", async () => {
    const user = userEvent.setup();
    renderDialog();

    await user.type(screen.getByLabelText("Group Name"), "abandoned");
    await user.keyboard("{Escape}");
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());

    await user.click(screen.getByRole("button", { name: "reopen" }));
    expect(screen.getByLabelText("Group Name")).toHaveValue("");
  });

  it("cannot be dismissed while a create is pending, then closes once on success", async () => {
    const user = userEvent.setup();
    let resolveCreate: (value: unknown) => void = () => {};
    const createAccessGroup = vi.fn().mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveCreate = resolve;
        }),
    );
    renderDialog({ createAccessGroup });

    await user.type(screen.getByLabelText("Group Name"), "prod-models");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));

    await user.keyboard("{Escape}");
    expect(screen.getByLabelText("Group Name")).toHaveValue("prod-models");

    resolveCreate({});
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());
  });

  it("does not fire a second create while one is pending", async () => {
    const user = userEvent.setup();
    let resolveCreate: (value: unknown) => void = () => {};
    const createAccessGroup = vi.fn().mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveCreate = resolve;
        }),
    );
    renderDialog({ createAccessGroup });

    await user.type(screen.getByLabelText("Group Name"), "prod-models");
    await user.keyboard("{Enter}");
    await waitFor(() => expect(createAccessGroup).toHaveBeenCalledTimes(1));
    await user.keyboard("{Enter}");

    expect(createAccessGroup).toHaveBeenCalledTimes(1);
    resolveCreate({});
    await waitFor(() => expect(screen.queryByLabelText("Group Name")).not.toBeInTheDocument());
  });

  it("maps server field errors to Group Name and preserves entered values", async () => {
    const user = userEvent.setup();
    renderDialog({
      createAccessGroup: vi.fn().mockRejectedValue(
        new ApiError("Validation failed", 422, {
          detail: [{ loc: ["body", "access_group_name"], msg: "Access group name already exists" }],
        }),
      ),
    });

    const nameInput = screen.getByLabelText("Group Name");
    fireEvent.change(nameInput, { target: { value: "prod-models" } });
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    expect(await screen.findByText("Access group name already exists")).toBeInTheDocument();
    expect(nameInput).toHaveAttribute("aria-invalid", "true");
    expect(nameInput).toHaveValue("prod-models");
  });

  it("shows unmapped server errors in an inline alert and disables Cancel while submitting", async () => {
    const user = userEvent.setup();
    let rejectCreate: (reason: Error) => void = () => {};
    renderDialog({
      createAccessGroup: vi.fn().mockImplementation(
        () =>
          new Promise((_, reject) => {
            rejectCreate = reject;
          }),
      ),
    });

    fireEvent.change(screen.getByLabelText("Group Name"), { target: { value: "prod-models" } });
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    const cancelButton = screen.getByRole("button", { name: "Cancel" });
    await waitFor(() => expect(cancelButton).toBeDisabled());
    expect(screen.queryByRole("button", { name: /close/i })).not.toBeInTheDocument();

    rejectCreate(new ApiError("Backend unavailable", 500, { detail: "Backend unavailable" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend unavailable");
    expect(cancelButton).toBeEnabled();
  });

  it("shows server errors for mcp_tool_permissions in the inline alert instead of hiding them", async () => {
    const user = userEvent.setup();
    renderDialog({
      createAccessGroup: vi.fn().mockRejectedValueOnce(
        new ApiError("Validation failed", 422, {
          detail: [{ loc: ["body", "mcp_tool_permissions"], msg: "Invalid tool permission entry" }],
        }),
      ),
    });

    const nameInput = screen.getByLabelText("Group Name");
    fireEvent.change(nameInput, { target: { value: "prod-models" } });
    await user.click(screen.getByRole("button", { name: "Create Group" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Invalid tool permission entry");
    expect(nameInput).toHaveValue("prod-models");
  });
});
