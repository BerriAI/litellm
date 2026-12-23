import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import ObjectPermissionsView from "./object_permissions_view";

vi.mock("./permissions/VectorStorePermissions", () => ({
  default: ({ inheritedVectorStores }: { inheritedVectorStores?: { id: string }[] }) => (
    <div data-testid="vector-stores">{(inheritedVectorStores ?? []).map((grant) => grant.id).join(",")}</div>
  ),
}));
vi.mock("./permissions/MCPServerPermissions", () => ({ default: () => <div data-testid="mcp-servers" /> }));
vi.mock("./permissions/AgentPermissions", () => ({ default: () => <div data-testid="agents" /> }));

const objectPermission = { object_permission_id: "perm-1", skills: [] as string[] };

describe("ObjectPermissionsView vector stores card", () => {
  it("hands the card the stores that come from access groups", () => {
    render(
      <ObjectPermissionsView
        objectPermission={objectPermission}
        inheritedVectorStores={[
          { id: "store-a", accessGroupNames: ["kb-readers"] },
          { id: "store-b", accessGroupNames: ["kb-readers"] },
        ]}
        variant="inline"
      />,
    );

    expect(screen.getByTestId("vector-stores")).toHaveTextContent("store-a,store-b");
  });
});

describe("ObjectPermissionsView skills card", () => {
  it("shows plugin names granted only through access groups with their source", () => {
    render(
      <ObjectPermissionsView
        objectPermission={objectPermission}
        inheritedSkills={[{ id: "private-plugin", accessGroupNames: ["skills-group"] }]}
        variant="inline"
      />,
    );

    expect(screen.getByText(/private-plugin/)).toBeInTheDocument();
    expect(screen.getByTitle(/skills-group/)).toHaveTextContent("private-plugin (access group)");
    expect(screen.queryByText(/No private skills granted/)).not.toBeInTheDocument();
  });

  it("lists direct grants once even when an access group grants the same plugin", () => {
    render(
      <ObjectPermissionsView
        objectPermission={{ ...objectPermission, skills: ["private-plugin"] }}
        inheritedSkills={[
          { id: "private-plugin", accessGroupNames: ["skills-group"] },
          { id: "team-plugin", accessGroupNames: ["skills-group"] },
        ]}
        variant="inline"
      />,
    );

    expect(screen.getAllByText(/private-plugin/)).toHaveLength(1);
    expect(screen.getByTitle(/skills-group/)).toHaveTextContent("team-plugin (access group)");
  });

  it("keeps the empty state when nothing grants a private plugin", () => {
    render(<ObjectPermissionsView objectPermission={objectPermission} inheritedSkills={[]} variant="inline" />);

    expect(
      screen.getByText("No private skills granted. Only enabled (public) Claude Code plugins are visible."),
    ).toBeInTheDocument();
  });

  it("says access-group grants are not listed when the view resolves none (key page)", () => {
    render(<ObjectPermissionsView objectPermission={objectPermission} variant="inline" />);

    expect(screen.getByText(/Grants from access groups are not listed on this page/)).toBeInTheDocument();
  });

  it("treats the API null for unresolved group ids as no missing groups", () => {
    render(
      <ObjectPermissionsView
        objectPermission={{ ...objectPermission, skills: ["private-plugin"] }}
        inheritedSkills={[]}
        unresolvedAccessGroupIds={null}
        variant="inline"
      />,
    );

    expect(screen.getByText("private-plugin")).toBeInTheDocument();
    expect(screen.queryByText(/suspended/)).not.toBeInTheDocument();
  });

  it("reports suspended private access instead of grants while a listed group has no row", () => {
    render(
      <ObjectPermissionsView
        objectPermission={{ ...objectPermission, skills: ["private-plugin"] }}
        inheritedSkills={[{ id: "team-plugin", accessGroupNames: ["skills-group"] }]}
        unresolvedAccessGroupIds={["deleted-group"]}
        variant="inline"
      />,
    );

    expect(screen.getByText(/access group deleted-group not found/)).toBeInTheDocument();
    expect(screen.queryByText(/private-plugin/)).not.toBeInTheDocument();
    expect(screen.queryByText(/team-plugin/)).not.toBeInTheDocument();
  });
});

describe("ObjectPermissionsView MCP tool search card", () => {
  it.each([
    [true, "On. Agents get search tools and look up the MCP tools they need."],
    [false, "Off. Agents get the full MCP tool list."],
    [undefined, "Not set here. Keys follow their team, and teams default to off."],
  ])("describes mcp_tool_search_enabled=%s", (enabled, text) => {
    render(
      <ObjectPermissionsView
        objectPermission={{ ...objectPermission, mcp_tool_search_enabled: enabled }}
        variant="inline"
      />,
    );

    expect(screen.getByText(text)).toBeInTheDocument();
  });
});
