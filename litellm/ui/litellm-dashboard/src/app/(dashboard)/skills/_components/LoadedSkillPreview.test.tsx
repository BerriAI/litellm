import React from "react";
import { screen } from "@testing-library/react";
import { describe, expect, it, vi, beforeEach } from "vitest";
import { renderWithProviders } from "../../../../../tests/test-utils";
import { LoadedSkillPreview } from "./LoadedSkillPreview";
import { detectGitProvider } from "@/components/claude_code_plugins/GitProviderIcon";
import { apiClient } from "@/components/networking";
import type { SkillHubSkill } from "@/components/claude_code_plugins/types";

const baseSkill: SkillHubSkill = {
  id: "skill-1",
  name: "brand-guidelines",
  description: "Applies brand colors and typography.",
  version: "1.0.0",
  visibility: "public",
  security_scan_passed: false,
  source: { source: "archive", url: "/skill-hub/skills/brand-guidelines/archive" },
  content_url: "/skill-hub/skills/brand-guidelines/content",
  download_url: "/skill-hub/skills/brand-guidelines/archive",
  import_source: {
    url: "https://github.com/anthropics/skills",
    ref: "main",
    path: "skills/brand-guidelines",
    skill: null,
    git_host: null,
  },
};

describe("detectGitProvider", () => {
  it("detects GitHub, GitLab, and self-hosted git_host overrides", () => {
    expect(detectGitProvider("https://github.com/anthropics/skills")).toBe("github");
    expect(detectGitProvider("https://gitlab.com/team/skills/-/tree/main/review")).toBe("gitlab");
    expect(detectGitProvider("https://git.internal.example/team/skills", "gitlab")).toBe("gitlab");
    expect(detectGitProvider("https://git.internal.example/team/skills", "github")).toBe("github");
    expect(detectGitProvider("https://skills.sh/acme/demo")).toBeNull();
  });
});

describe("LoadedSkillPreview", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders the GitHub logo, metadata, and loaded SKILL.md preview", async () => {
    const getBlob = vi
      .spyOn(apiClient, "getBlob")
      .mockResolvedValueOnce({ text: async () => "# Brand Guidelines\nUse official colors." } as Blob);

    renderWithProviders(
      <LoadedSkillPreview skill={baseSkill} accessToken="sk-test" onOpen={vi.fn()} onDismiss={vi.fn()} />,
    );

    expect(screen.getAllByRole("img", { name: "GitHub" }).length).toBeGreaterThan(0);
    expect(screen.getByText("Loaded brand-guidelines into LiteLLM")).toBeInTheDocument();
    expect(screen.getByText("Applies brand colors and typography.")).toBeInTheDocument();
    expect(await screen.findByText(/# Brand Guidelines/)).toBeInTheDocument();
    expect(getBlob).toHaveBeenCalledWith("/skill-hub/skills/brand-guidelines/content", {
      accessToken: "sk-test",
      redirect: "error",
    });
  });

  it("renders the GitLab logo for GitLab imports", async () => {
    vi.spyOn(apiClient, "getBlob").mockResolvedValueOnce({ text: async () => "# Review Skill" } as Blob);
    const gitlabSkill: SkillHubSkill = {
      ...baseSkill,
      id: "skill-2",
      name: "gitlab-review",
      import_source: {
        url: "https://gitlab.com/team/skills",
        ref: "main",
        path: "review",
        skill: null,
        git_host: "gitlab",
      },
    };

    renderWithProviders(
      <LoadedSkillPreview skill={gitlabSkill} accessToken="sk-test" onOpen={vi.fn()} onDismiss={vi.fn()} />,
    );

    expect(screen.getAllByRole("img", { name: "GitLab" }).length).toBeGreaterThan(0);
    expect(screen.getByText("Loaded gitlab-review into LiteLLM")).toBeInTheDocument();
    expect(await screen.findByText(/# Review Skill/)).toBeInTheDocument();
  });
});
