import { render, screen } from "@testing-library/react";
import React from "react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import type { MCPServer } from "@/components/mcp_tools/types";
import McpAuthProfilePicker from "./McpAuthProfilePicker";

const profiled = (serverId: string, name: string, extra: Partial<MCPServer> = {}): MCPServer =>
  ({
    server_id: serverId,
    server_name: name,
    additional_auth: [{ id: "bots", auth_type: "api_key" }],
    ...extra,
  }) as MCPServer;

const servers: readonly MCPServer[] = [
  profiled("tickets", "Tickets"),
  profiled("wiki", "Wiki"),
  { server_id: "plain", server_name: "Plain", additional_auth: null } as MCPServer,
];

const optionsOf = async (label: string) => {
  await userEvent.click(screen.getByLabelText(label));
  return (await screen.findAllByRole("option")).map((option) => option.textContent);
};

describe("McpAuthProfilePicker", () => {
  it("offers one labelled select per server that has profiles", () => {
    render(<McpAuthProfilePicker value={{ tickets: "bots" }} onChange={vi.fn()} reachedServers={servers} />);

    expect(screen.getByLabelText("Tickets")).toHaveTextContent("bots");
    expect(screen.getByLabelText("Wiki")).toHaveTextContent("Default profile");
    expect(screen.queryByLabelText("Plain")).not.toBeInTheDocument();
    expect(screen.getByRole("group", { name: "Auth profile per server" })).toBeInTheDocument();
  });

  it.each([
    ["nothing reached yet", undefined],
    ["no server with a profile", [servers[2]]],
  ])("renders nothing for %s", (_name, reached) => {
    render(<McpAuthProfilePicker value={{}} onChange={vi.fn()} reachedServers={reached} />);

    expect(screen.queryByText("Auth profile per server")).not.toBeInTheDocument();
  });

  it.each([
    ["a stored profile", { tickets: "bots" }, false, "bots"],
    ["a stored profile in another case", { tickets: "BOTS" }, false, "bots"],
    ["a stored default without a team", { tickets: "default" }, false, "Default profile"],
    ["a stored default under a team, apart from none", { tickets: "default" }, true, "Default profile"],
    ["no entry under a team", {}, true, "None (team or default)"],
  ])("shows %s", (_name, value, followsTeam, expected) => {
    render(
      <McpAuthProfilePicker value={value} onChange={vi.fn()} reachedServers={servers} followsTeam={followsTeam} />,
    );

    expect(screen.getByLabelText("Tickets")).toHaveTextContent(expected);
  });

  it("shows a profile the server no longer lists as unavailable, not as the default", () => {
    render(<McpAuthProfilePicker value={{ tickets: "retired" }} onChange={vi.fn()} reachedServers={servers} />);

    expect(screen.getByLabelText("Tickets")).toHaveTextContent("retired (no longer available)");
    expect(screen.getByLabelText("Tickets")).not.toHaveTextContent("Default profile");
  });

  it("keeps the unavailable profile among the options so the admin sees what to replace", async () => {
    render(<McpAuthProfilePicker value={{ tickets: "retired" }} onChange={vi.fn()} reachedServers={servers} />);

    expect(await optionsOf("Tickets")).toEqual(["Default profile", "bots", "retired (no longer available)"]);
  });

  it.each([
    ["without a team", false, ["Default profile", "bots"]],
    ["under a team", true, ["None (team or default)", "Default profile", "bots"]],
  ])("lists the default and the server's profiles %s", async (_name, followsTeam, expected) => {
    render(<McpAuthProfilePicker value={{}} onChange={vi.fn()} reachedServers={servers} followsTeam={followsTeam} />);

    expect(await optionsOf("Tickets")).toEqual(expected);
  });

  it.each([
    ["rejected", "rejected"],
    ["pending review", "pending_review"],
  ] as const)("gives a server that is %s no row, not even for a saved grant", (_name, status) => {
    const reached = [profiled("tickets", "Tickets", { approval_status: status }), servers[1]];
    render(<McpAuthProfilePicker value={{ tickets: "bots" }} onChange={vi.fn()} reachedServers={reached} />);

    expect(screen.queryByLabelText("Tickets")).not.toBeInTheDocument();
    expect(screen.getByLabelText("Wiki")).toBeInTheDocument();
  });

  it("renders nothing when every reachable server with profiles awaits review", () => {
    const reached = [profiled("tickets", "Tickets", { approval_status: "pending_review" })];
    render(<McpAuthProfilePicker value={{}} onChange={vi.fn()} reachedServers={reached} />);

    expect(screen.queryByRole("group")).not.toBeInTheDocument();
  });

  describe("a saved profile the server no longer lists", () => {
    const retired = { tickets: "retired" };

    it("says so on that row and marks the select invalid, pointing at the message", () => {
      render(<McpAuthProfilePicker value={retired} onChange={vi.fn()} reachedServers={servers} />);

      const message = "This server's saved profile no longer exists. Choose another one before saving.";
      expect(screen.getByLabelText("Tickets")).toBeInvalid();
      expect(screen.getByLabelText("Tickets")).toHaveAccessibleDescription(message);
      expect(screen.getAllByText(message)).toHaveLength(1);
      expect(screen.getByLabelText("Wiki")).toBeValid();
    });

    it("clears the message once the admin chooses a profile", async () => {
      const Host = () => {
        const [grants, setGrants] = React.useState<Record<string, string>>(retired);
        return <McpAuthProfilePicker value={grants} onChange={setGrants} reachedServers={servers} />;
      };
      render(<Host />);

      await userEvent.click(screen.getByLabelText("Tickets"));
      await userEvent.click(await screen.findByRole("option", { name: "bots" }));

      expect(screen.queryByText(/no longer exists/)).not.toBeInTheDocument();
      expect(screen.getByLabelText("Tickets")).toBeValid();
    });

    it("offers a row for a server that lost all its profiles, so the grant can be cleared", () => {
      const bare = { server_id: "plain", server_name: "Plain", additional_auth: null } as MCPServer;
      render(<McpAuthProfilePicker value={{ plain: "bots" }} onChange={vi.fn()} reachedServers={[bare]} />);

      expect(screen.getByLabelText("Plain")).toBeInvalid();
    });
  });

  it.each([
    {
      name: "sets a profile for that server only",
      value: { wiki: "bots" },
      followsTeam: false,
      pick: ["Tickets", "bots"],
      expected: { wiki: "bots", tickets: "bots" },
    },
    {
      name: "removes the entry for the default without a team",
      value: { tickets: "bots" },
      followsTeam: false,
      pick: ["Tickets", "Default profile"],
      expected: {},
    },
    {
      name: "removes the entry for none under a team",
      value: { wiki: "bots" },
      followsTeam: true,
      pick: ["Wiki", "None (team or default)"],
      expected: {},
    },
    {
      name: "stores the default under a team",
      value: { wiki: "bots" },
      followsTeam: true,
      pick: ["Tickets", "Default profile"],
      expected: { wiki: "bots", tickets: "default" },
    },
  ])("$name", async ({ value, followsTeam, pick, expected }) => {
    const onChange = vi.fn();
    render(
      <McpAuthProfilePicker value={value} onChange={onChange} reachedServers={servers} followsTeam={followsTeam} />,
    );

    await userEvent.click(screen.getByLabelText(pick[0]));
    await userEvent.click(await screen.findByRole("option", { name: pick[1] }));

    expect(onChange).toHaveBeenCalledWith(expected);
  });
});
