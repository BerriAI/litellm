import type { SkillHubSkill } from "@/components/claude_code_plugins/types";

export const LEADERBOARD_TABS = ["all", "recent"] as const;
export type LeaderboardTab = (typeof LEADERBOARD_TABS)[number];

export const LEADERBOARD_SORT = {
  all: "download_count",
  recent: "created_at",
} as const satisfies Record<LeaderboardTab, string>;

type RankedSkill = Pick<SkillHubSkill, "id" | "source" | "import_source" | "domain" | "download_count">;

export type LeaderboardRow<T extends RankedSkill> =
  | { kind: "skill"; rank: number; skill: T }
  | { kind: "more"; key: string; source: string; skills: T[]; total: number };

const COLLAPSED_RUN_LENGTH = 4;

const repositoryPath = (url: string): string =>
  url
    .trim()
    .replace(/^[a-z][a-z0-9+.-]*:\/\/(?:[^@/]+@)?/i, "")
    .replace(/^[^@/]+@([^:/]+):/, "$1/")
    .replace(/\.git\/?$/, "")
    .replace(/\/+$/, "");

const withoutHost = (path: string): string => {
  const [host, ...rest] = path.split("/");
  return rest.length > 0 ? rest.join("/") : host;
};

export function skillSourceLabel(skill: RankedSkill): string | null {
  const imported = skill.import_source?.url;
  if (imported) return withoutHost(repositoryPath(imported)) || null;
  if (skill.source.source === "github" && skill.source.repo) return skill.source.repo;
  return skill.domain || null;
}

const runsBySource = <T extends RankedSkill>(skills: readonly T[]): { source: string | null; skills: T[] }[] =>
  skills.reduce<{ source: string | null; skills: T[] }[]>((runs, skill) => {
    const source = skillSourceLabel(skill);
    const last = runs.at(-1);
    if (last && source !== null && last.source === source) {
      return [...runs.slice(0, -1), { source, skills: [...last.skills, skill] }];
    }
    return [...runs, { source, skills: [skill] }];
  }, []);

export function leaderboardRows<T extends RankedSkill>(
  skills: readonly T[],
  firstRank: number,
  expanded: ReadonlySet<string>,
): LeaderboardRow<T>[] {
  const ranked = new Map(skills.map((skill, index) => [skill, firstRank + index]));
  const skillRow = (skill: T): LeaderboardRow<T> => ({ kind: "skill", rank: ranked.get(skill) ?? firstRank, skill });
  return runsBySource(skills).flatMap((run) => {
    const [head, ...rest] = run.skills;
    const key = `${run.source}:${head.id}`;
    if (run.source === null || run.skills.length < COLLAPSED_RUN_LENGTH || expanded.has(key)) {
      return run.skills.map(skillRow);
    }
    const total = run.skills.reduce((sum, skill) => sum + (skill.download_count ?? 0), 0);
    return [skillRow(head), { kind: "more", key, source: run.source, skills: rest, total }];
  });
}

export const stripFrontmatter = (markdown: string): string =>
  markdown.replace(/^\uFEFF?---\r?\n[\s\S]*?\r?\n---[ \t]*(?:\r?\n|$)/, "");
