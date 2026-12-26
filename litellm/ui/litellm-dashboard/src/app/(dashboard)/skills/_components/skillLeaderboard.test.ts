import { describe, expect, it } from "vitest";

import type { SkillHubSkill } from "@/components/claude_code_plugins/types";

import { leaderboardRows, skillSourceLabel, stripFrontmatter } from "./skillLeaderboard";

const skill = (name: string, repository: string | null, downloads = 0): SkillHubSkill => ({
  id: name,
  name,
  source: { source: "archive", url: `https://gateway.example.test/skill-hub/skills/${name}/archive` },
  import_source: repository ? { url: repository, ref: "HEAD" } : null,
  download_count: downloads,
  security_scan_passed: false,
  visibility: "public",
});

const summary = (rows: ReturnType<typeof leaderboardRows<SkillHubSkill>>) =>
  rows.map((row) =>
    row.kind === "skill" ? `${row.rank}:${row.skill.name}` : `+${row.skills.length} ${row.source} ${row.total}`,
  );

describe("skillSourceLabel", () => {
  it("shows the owner and repository of an imported Git source", () => {
    expect(skillSourceLabel(skill("a", "https://github.com/acme/skills.git"))).toBe("acme/skills");
    expect(skillSourceLabel(skill("a", "git@github.com:acme/skills.git"))).toBe("acme/skills");
    expect(skillSourceLabel(skill("a", "https://gitlab.example.test/group/sub/skills/"))).toBe("group/sub/skills");
  });

  it("falls back to a GitHub source repo, then the domain, then nothing", () => {
    const github = { ...skill("a", null), source: { source: "github", repo: "acme/tools" } };
    expect(skillSourceLabel(github)).toBe("acme/tools");
    expect(skillSourceLabel({ ...skill("a", null), domain: "Finance" })).toBe("Finance");
    expect(skillSourceLabel(skill("a", null))).toBeNull();
  });
});

describe("leaderboardRows", () => {
  it("keeps runs of up to three skills from one source expanded", () => {
    const skills = ["a", "b", "c"].map((name) => skill(name, "https://github.com/acme/skills"));
    expect(summary(leaderboardRows(skills, 1, new Set()))).toEqual(["1:a", "2:b", "3:c"]);
  });

  it("collapses a longer run behind its first skill and keeps later ranks intact", () => {
    const run = ["a", "b", "c", "d"].map((name, index) => skill(name, "https://github.com/acme/skills", 10 + index));
    const rows = leaderboardRows([...run, skill("e", "https://github.com/other/skills")], 11, new Set());
    expect(summary(rows)).toEqual(["11:a", "+3 acme/skills 46", "15:e"]);
  });

  it("shows every skill in a run once its group is expanded", () => {
    const run = ["a", "b", "c", "d"].map((name) => skill(name, "https://github.com/acme/skills"));
    const [, more] = leaderboardRows(run, 1, new Set());
    if (more.kind !== "more") throw new Error("expected the run to collapse");
    expect(summary(leaderboardRows(run, 1, new Set([more.key])))).toEqual(["1:a", "2:b", "3:c", "4:d"]);
  });

  it("never groups skills that have no source", () => {
    const skills = ["a", "b", "c", "d"].map((name) => skill(name, null));
    expect(summary(leaderboardRows(skills, 1, new Set()))).toEqual(["1:a", "2:b", "3:c", "4:d"]);
  });

  it("only groups consecutive skills from the same source", () => {
    const acme = "https://github.com/acme/skills";
    const skills = [skill("a", acme), skill("b", acme), skill("x", null), skill("c", acme), skill("d", acme)];
    expect(summary(leaderboardRows(skills, 1, new Set()))).toEqual(["1:a", "2:b", "3:x", "4:c", "5:d"]);
  });
});

describe("stripFrontmatter", () => {
  it("drops the YAML header so only the instructions render", () => {
    expect(stripFrontmatter("---\nname: review\ndescription: x\n---\n# Review\n")).toBe("# Review\n");
  });

  it("leaves documents without a header and later rules untouched", () => {
    expect(stripFrontmatter("# Review\n\n---\n\nmore")).toBe("# Review\n\n---\n\nmore");
  });
});
