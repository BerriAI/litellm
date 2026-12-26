import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { SkillHubSkill } from "@/components/claude_code_plugins/types";

import PluginTable from "./PluginTable";

const mockPlugins: SkillHubSkill[] = [
  {
    id: "plugin-id-newer",
    name: "newer-skill",
    version: "1.2.0",
    description: "A skill for testing",
    source: { source: "github", repo: "org/newer-skill" },
    domain: "development",
    visibility: "public",
    updated_at: "2025-01-15T10:30:00Z",
  },
  {
    id: "plugin-id-older",
    name: "older-skill",
    source: { source: "github", repo: "org/older-skill" },
    visibility: "private",
    updated_at: "2024-01-10T09:15:00Z",
  },
];

const mockOnDeleteClick = vi.fn();
const mockOnPluginClick = vi.fn();

const defaultProps = {
  pluginsList: mockPlugins,
  sorting: [{ id: "name", desc: false }],
  onSortingChange: vi.fn(),
  isLoading: false,
  onDeleteClick: mockOnDeleteClick,
  isAdmin: true,
  onPluginClick: mockOnPluginClick,
};

describe("PluginTable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it.each([
    [null, "—"],
    [0, "0"],
    [12345, "12,345"],
  ] as const)("renders headers and download count %s", (download_count, display) => {
    render(<PluginTable {...defaultProps} pluginsList={[{ ...mockPlugins[0], download_count }]} />);
    for (const header of [
      "Skill Name",
      "Tags",
      "Created by",
      "Approved by",
      "Created",
      "Last updated",
      "Security scan",
      "Downloads",
    ]) {
      expect(screen.getByText(header)).toBeInTheDocument();
    }
    expect(within(screen.getByRole("row", { name: /newer-skill/ })).getAllByText(display)[0]).toBeInTheDocument();
  });

  it("should display the empty state when data is empty", () => {
    render(<PluginTable {...defaultProps} pluginsList={[]} />);
    expect(screen.getByText("No skills registered yet")).toBeInTheDocument();
  });

  it("should call onPluginClick with the plugin ID when the skill name is clicked", async () => {
    const user = userEvent.setup();
    render(<PluginTable {...defaultProps} />);
    await user.click(screen.getByRole("button", { name: "newer-skill" }));
    expect(mockOnPluginClick).toHaveBeenCalledWith("plugin-id-newer");
  });

  it("should not navigate when clicking elsewhere in the row", async () => {
    const user = userEvent.setup();
    render(<PluginTable {...defaultProps} />);
    await user.click(screen.getByText("A skill for testing"));
    expect(mockOnPluginClick).not.toHaveBeenCalled();
  });

  it("should display the domain and a fallback when unset", () => {
    render(<PluginTable {...defaultProps} />);
    expect(screen.getByText("development")).toBeInTheDocument();
    expect(screen.getAllByText("—")[0]).toBeInTheDocument();
  });

  it("should keep tags on one line and collapse extras into a count", () => {
    const keywords = ["moyai", "self-improvement", "retro", "automation"];
    render(<PluginTable {...defaultProps} pluginsList={[{ ...mockPlugins[0], keywords }]} />);
    const row = screen.getByRole("row", { name: /newer-skill/ });
    expect(within(row).getByText("moyai")).toBeInTheDocument();
    expect(within(row).getByText("self-improvement")).toBeInTheDocument();
    expect(within(row).queryByText("retro")).not.toBeInTheDocument();
    expect(within(row).getByText("+2")).toBeInTheDocument();
    expect(within(row).getByTitle(keywords.join(", "))).toBeInTheDocument();
  });

  it("should show whether the skill is public", () => {
    render(<PluginTable {...defaultProps} />);
    expect(screen.getByText("Yes")).toBeInTheDocument();
    const privateRow = screen.getByRole("row", { name: /older-skill/ });
    expect(within(privateRow).getAllByText("No")).toHaveLength(2);
  });

  it("should delete a skill through the actions menu when admin", async () => {
    const user = userEvent.setup();
    render(<PluginTable {...defaultProps} />);
    await user.click(screen.getByTestId("plugin-actions-newer-skill"));
    await user.click(await screen.findByTestId("plugin-action-delete"));
    expect(mockOnDeleteClick).toHaveBeenCalledWith("newer-skill", "newer-skill");
  });

  it("should copy the skill ID through the actions menu", async () => {
    const user = userEvent.setup();
    render(<PluginTable {...defaultProps} />);
    await user.click(screen.getByTestId("plugin-actions-newer-skill"));
    await user.click(await screen.findByTestId("plugin-action-copy"));
    expect(await window.navigator.clipboard.readText()).toBe("plugin-id-newer");
  });

  it("should hide the delete action for non-admins but keep copy available", async () => {
    const user = userEvent.setup();
    render(<PluginTable {...defaultProps} isAdmin={false} />);
    expect(screen.getByRole("columnheader", { name: "Downloads" })).toBeInTheDocument();
    await user.click(screen.getByTestId("plugin-actions-newer-skill"));
    expect(await screen.findByTestId("plugin-action-copy")).toBeInTheDocument();
    expect(screen.queryByTestId("plugin-action-delete")).not.toBeInTheDocument();
  });
});
