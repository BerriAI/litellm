import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

const SCRIPT = fileURLToPath(new URL("../scripts/check-on-main.sh", import.meta.url));

const scratch = mkdtempSync(join(tmpdir(), "litellm-vscode-publish-"));
const emptyConfig = join(scratch, "gitconfig");

const env: NodeJS.ProcessEnv = {
  ...process.env,
  HOME: scratch,
  GIT_CONFIG_NOSYSTEM: "1",
  GIT_CONFIG_GLOBAL: emptyConfig,
  GIT_AUTHOR_NAME: "Fixture",
  GIT_AUTHOR_EMAIL: "fixture@example.com",
  GIT_COMMITTER_NAME: "Fixture",
  GIT_COMMITTER_EMAIL: "fixture@example.com",
};

const git = (cwd: string, ...args: readonly string[]): string => execFileSync("git", args, { cwd, env, encoding: "utf8" }).trim();

const origin = join(scratch, "origin");

interface Commits {
  readonly reviewed: string;
  readonly mainHead: string;
  readonly unreviewed: string;
}

const commits: { value: Commits | undefined } = { value: undefined };

const GIT_FIXTURE_TIMEOUT_MS = 60_000;

beforeAll(() => {
  writeFileSync(emptyConfig, "");
  git(scratch, "init", "--quiet", "--initial-branch=main", origin);
  git(origin, "commit", "--quiet", "--allow-empty", "-m", "first");
  git(origin, "commit", "--quiet", "--allow-empty", "-m", "reviewed release");
  const reviewed = git(origin, "rev-parse", "HEAD");
  git(origin, "commit", "--quiet", "--allow-empty", "-m", "later work");
  const mainHead = git(origin, "rev-parse", "HEAD");
  git(origin, "checkout", "--quiet", "-b", "unreviewed", reviewed);
  git(origin, "commit", "--quiet", "--allow-empty", "-m", "not merged to main");
  const unreviewed = git(origin, "rev-parse", "HEAD");
  git(origin, "checkout", "--quiet", "main");
  commits.value = { reviewed, mainHead, unreviewed };
}, GIT_FIXTURE_TIMEOUT_MS);

afterAll(() => {
  rmSync(scratch, { recursive: true, force: true });
});

const checkFromShallowCheckout = (commit: string): { readonly exitCode: number | null; readonly output: string } => {
  const checkout = mkdtempSync(join(scratch, "checkout-"));
  git(checkout, "init", "--quiet");
  git(checkout, "remote", "add", "origin", `file://${origin}`);
  git(checkout, "fetch", "--quiet", "--depth=1", "origin", commit);
  git(checkout, "checkout", "--quiet", "FETCH_HEAD");
  const run = spawnSync("bash", [SCRIPT, commit], { cwd: checkout, env, encoding: "utf8" });
  return { exitCode: run.status, output: `${run.stdout}${run.stderr}` };
};

const fixture = (): Commits => {
  if (commits.value === undefined) {
    throw new Error("fixture not built");
  }
  return commits.value;
};

describe("check-on-main.sh", { timeout: GIT_FIXTURE_TIMEOUT_MS }, () => {
  it("lets a commit on main publish, from a depth 1 checkout like CI's", () => {
    expect(checkFromShallowCheckout(fixture().reviewed)).toEqual({ exitCode: 0, output: expect.stringContaining("is on main") });
    expect(checkFromShallowCheckout(fixture().mainHead).exitCode).toBe(0);
  });

  it("stops a commit that never merged to main", () => {
    const { unreviewed } = fixture();
    expect(checkFromShallowCheckout(unreviewed)).toEqual({ exitCode: 1, output: expect.stringContaining(`::error::${unreviewed} is not on main`) });
  });
});
