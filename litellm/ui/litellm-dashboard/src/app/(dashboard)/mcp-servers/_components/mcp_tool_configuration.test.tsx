import { useState } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { EditableGroupsProvider } from "./LockableSection";
import type { EditGroup } from "./mcpAccess";
import MCPToolConfiguration from "./mcp_tool_configuration";

const tools = [
  { name: "read_user", description: "Read user" },
  { name: "delete_user", description: "Delete user" },
];

const toolConfiguration = (onAllowedToolsChange: (allowed: string[]) => void) => (
  <MCPToolConfiguration
    accessToken="token"
    formValues={{ url: "https://example.com/mcp", transport: "http", auth_type: "none" }}
    allowedTools={[]}
    existingAllowedTools={null}
    onAllowedToolsChange={onAllowedToolsChange}
    toolNameToDisplayName={{}}
    toolNameToDescription={{}}
    onToolNameToDisplayNameChange={vi.fn()}
    onToolNameToDescriptionChange={vi.fn()}
    externalTools={tools}
    externalCanFetch
    isEditMode
  />
);

const renderToolConfiguration = (onAllowedToolsChange = vi.fn()) => {
  render(toolConfiguration(onAllowedToolsChange));

  return onAllowedToolsChange;
};

describe("MCPToolConfiguration", () => {
  it("shows legacy unrestricted edit tools enabled in flat view", async () => {
    const onAllowedToolsChange = renderToolConfiguration();

    fireEvent.click(screen.getByText("Flat List"));

    expect(screen.getByText("2 of 2 tools enabled for user access")).toBeInTheDocument();
    expect(screen.getAllByText("Enabled")).toHaveLength(2);

    fireEvent.click(screen.getByText("read_user"));

    await waitFor(() => {
      expect(onAllowedToolsChange).toHaveBeenLastCalledWith(["delete_user"]);
    });
  });

  it("preserves a restored selection on a legacy server instead of clearing it on init", async () => {
    const onAllowedToolsChange = vi.fn();

    render(
      <MCPToolConfiguration
        accessToken="token"
        formValues={{ url: "https://example.com/mcp", transport: "http", auth_type: "none" }}
        allowedTools={["read_user"]}
        existingAllowedTools={null}
        hasToolAllowlistInteraction
        onAllowedToolsChange={onAllowedToolsChange}
        toolNameToDisplayName={{}}
        toolNameToDescription={{}}
        onToolNameToDisplayNameChange={vi.fn()}
        onToolNameToDescriptionChange={vi.fn()}
        externalTools={tools}
        externalCanFetch
        isEditMode
      />,
    );

    await waitFor(() => {
      expect(onAllowedToolsChange).toHaveBeenCalled();
    });
    expect(onAllowedToolsChange).toHaveBeenLastCalledWith(["read_user"]);
    expect(onAllowedToolsChange).not.toHaveBeenCalledWith([]);
  });

  it("keeps legacy unrestricted tools disabled after all are toggled off", async () => {
    const Wrapper = () => {
      const [allowedTools, setAllowedTools] = useState<string[]>([]);
      const [hasToolAllowlistInteraction, setHasToolAllowlistInteraction] = useState(false);

      return (
        <MCPToolConfiguration
          accessToken="token"
          formValues={{ url: "https://example.com/mcp", transport: "http", auth_type: "none" }}
          allowedTools={allowedTools}
          existingAllowedTools={null}
          hasToolAllowlistInteraction={hasToolAllowlistInteraction}
          onToolAllowlistInteraction={() => setHasToolAllowlistInteraction(true)}
          onAllowedToolsChange={setAllowedTools}
          toolNameToDisplayName={{}}
          toolNameToDescription={{}}
          onToolNameToDisplayNameChange={vi.fn()}
          onToolNameToDescriptionChange={vi.fn()}
          externalTools={tools}
          externalCanFetch
          isEditMode
        />
      );
    };

    render(<Wrapper />);

    fireEvent.click(screen.getByText("Flat List"));
    fireEvent.click(screen.getByText("read_user"));
    fireEvent.click(screen.getByText("delete_user"));

    await waitFor(() => {
      expect(screen.getByText("0 of 2 tools enabled for user access")).toBeInTheDocument();
      expect(screen.getAllByText("Disabled")).toHaveLength(2);
    });
  });

  it("shows a validation error for a display name containing a space", async () => {
    const Wrapper = () => {
      const [toolNameToDisplayName, setToolNameToDisplayName] = useState<Record<string, string>>({});

      return (
        <MCPToolConfiguration
          accessToken="token"
          formValues={{ url: "https://example.com/mcp", transport: "http", auth_type: "none" }}
          allowedTools={[]}
          existingAllowedTools={null}
          onAllowedToolsChange={vi.fn()}
          toolNameToDisplayName={toolNameToDisplayName}
          toolNameToDescription={{}}
          onToolNameToDisplayNameChange={setToolNameToDisplayName}
          onToolNameToDescriptionChange={vi.fn()}
          externalTools={tools}
          externalCanFetch
          isEditMode
        />
      );
    };

    render(<Wrapper />);

    fireEvent.click(screen.getByText("Flat List"));
    fireEvent.click(screen.getAllByTitle("Edit display name and description")[0]);

    const input = screen.getByPlaceholderText("read_user");
    fireEvent.change(input, { target: { value: "Browse Repo Docs" } });

    await waitFor(() => {
      expect(
        screen.getByText("Only letters, digits, underscores, and hyphens are allowed (no spaces)."),
      ).toBeInTheDocument();
    });
  });

  it("accepts a Bedrock-safe display name without showing a validation error", async () => {
    const Wrapper = () => {
      const [toolNameToDisplayName, setToolNameToDisplayName] = useState<Record<string, string>>({});

      return (
        <MCPToolConfiguration
          accessToken="token"
          formValues={{ url: "https://example.com/mcp", transport: "http", auth_type: "none" }}
          allowedTools={[]}
          existingAllowedTools={null}
          onAllowedToolsChange={vi.fn()}
          toolNameToDisplayName={toolNameToDisplayName}
          toolNameToDescription={{}}
          onToolNameToDisplayNameChange={setToolNameToDisplayName}
          onToolNameToDescriptionChange={vi.fn()}
          externalTools={tools}
          externalCanFetch
          isEditMode
        />
      );
    };

    render(<Wrapper />);

    fireEvent.click(screen.getByText("Flat List"));
    fireEvent.click(screen.getAllByTitle("Edit display name and description")[0]);

    const input = screen.getByPlaceholderText("read_user");
    fireEvent.change(input, { target: { value: "browse_repo_docs" } });

    await waitFor(() => {
      expect(
        screen.queryByText("Only letters, digits, underscores, and hyphens are allowed (no spaces)."),
      ).not.toBeInTheDocument();
    });
  });

  describe("for a role", () => {
    const renderFor = (...groups: readonly EditGroup[]) => {
      const editable: ReadonlySet<EditGroup> = new Set(groups);
      render(<EditableGroupsProvider value={editable}>{toolConfiguration(vi.fn())}</EditableGroupsProvider>);
    };

    it("folds a group for someone who may only look, and changes nothing", () => {
      renderFor("limits");
      const box = () => screen.queryByRole("checkbox", { name: "delete_user" });
      expect(box()).toHaveAttribute("aria-disabled", "true");
      fireEvent.click(screen.getByRole("button", { name: /^Delete/ }));
      expect(box()).not.toBeInTheDocument();
      expect(screen.queryByRole("checkbox", { name: /Allow all/ })).not.toBeInTheDocument();
    });

    it.each([
      ["limits", { row: false, name: undefined, description: undefined }],
      ["metadata", { row: false, name: false, description: true }],
      ["connection", { row: true, name: true, description: false }],
    ] as const)("opens only what %s allows in the flat list", (group, may) => {
      renderFor(group);
      fireEvent.click(screen.getByText("Flat List"));
      expect(screen.getAllByRole("checkbox")[0].getAttribute("aria-disabled") !== "true").toBe(may.row);
      const [edit] = screen.queryAllByTitle("Edit display name and description");
      expect(edit !== undefined).toBe(may.name !== undefined);
      if (edit === undefined) return;
      fireEvent.click(edit);
      expect(!screen.getByPlaceholderText("read_user").hasAttribute("disabled")).toBe(may.name);
      expect(!screen.getByPlaceholderText("Read user").hasAttribute("disabled")).toBe(may.description);
    });
  });
});
