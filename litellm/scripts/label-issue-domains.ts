#!/usr/bin/env bun

import { githubApi, type GitHubApi } from "./auto-close-duplicates";
import { MANIFEST, labelName, namespaceOf, type Namespace } from "./issue-labels";

declare const process: {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly argv: readonly string[];
  exitCode?: number;
};

export interface OpenIssue {
  readonly number: number;
  readonly title: string;
  readonly body: string | null;
  readonly html_url: string;
  readonly state: string;
  readonly labels: readonly { readonly name: string }[];
  readonly pull_request?: unknown;
}

export interface IssueToPlace {
  readonly number: number;
  readonly title: string;
  readonly url: string;
  readonly labels: readonly string[];
  readonly body: string;
}

export interface Verdict {
  readonly number: number;
  readonly domain: string;
  readonly priority: string;
}

export interface Allowed {
  readonly domains: readonly string[];
  readonly priorities: readonly string[];
}

export type ParsedVerdicts =
  | { readonly kind: "verdicts"; readonly verdicts: readonly Verdict[] }
  | { readonly kind: "invalid"; readonly reason: string };

export type ApplyOutcome =
  | { readonly kind: "labeled" | "would-label"; readonly number: number; readonly labels: readonly string[] }
  | { readonly kind: "skipped"; readonly number: number; readonly why: string };

export interface LabelDomainsConfig {
  readonly repo: string;
  readonly dryRun: boolean;
  readonly maxIssues: number;
}

export const PAGE_SIZE = 100;
export const BODY_CAP_CHARS = 8000;

const PLACED: readonly Namespace[] = ["domain", "priority"];

export function missingNamespaces(issue: OpenIssue): readonly Namespace[] {
  if (issue.state !== "open" || issue.pull_request !== undefined) {
    return [];
  }
  const present = issue.labels.map((label) => namespaceOf(label.name));
  return PLACED.filter((namespace) => !present.includes(namespace));
}

const needsLabels = (issue: OpenIssue): boolean => missingNamespaces(issue).length > 0;

function toPlace(issue: OpenIssue): IssueToPlace {
  const body = issue.body ?? "";
  const capped =
    body.length > BODY_CAP_CHARS ? `${body.slice(0, BODY_CAP_CHARS)}\n\n[body truncated at ${BODY_CAP_CHARS} characters]` : body;
  return {
    number: issue.number,
    title: issue.title,
    url: issue.html_url,
    labels: issue.labels.map((label) => label.name),
    body: capped,
  };
}

export async function unlabeledIssues(
  api: GitHubApi,
  config: Pick<LabelDomainsConfig, "repo" | "maxIssues">,
  page = 1,
  found: readonly IssueToPlace[] = [],
): Promise<readonly IssueToPlace[]> {
  const batch = await api.request<readonly OpenIssue[]>(
    "GET",
    `/repos/${config.repo}/issues?state=open&sort=created&direction=desc&per_page=${PAGE_SIZE}&page=${page}`,
  );
  const all = [...found, ...batch.filter(needsLabels).map(toPlace)];
  if (all.length >= config.maxIssues || batch.length < PAGE_SIZE) {
    return all.slice(0, config.maxIssues);
  }
  return unlabeledIssues(api, config, page + 1, all);
}

const invalid = (reason: string): ParsedVerdicts => ({ kind: "invalid", reason });

export function parseVerdicts(raw: string, allowed: Allowed): ParsedVerdicts {
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return invalid("the verdicts are not valid JSON");
  }
  if (!Array.isArray(parsed)) {
    return invalid("the verdicts must be a JSON array");
  }
  const verdicts: Verdict[] = [];
  for (const entry of parsed as readonly unknown[]) {
    if (typeof entry !== "object" || entry === null) {
      return invalid(`every verdict must be an object, got ${JSON.stringify(entry)}`);
    }
    const { number, domain, priority } = entry as Readonly<Record<string, unknown>>;
    if (typeof number !== "number" || !Number.isInteger(number) || number <= 0) {
      return invalid(`number must be a positive integer, got ${JSON.stringify(number)}`);
    }
    if (typeof domain !== "string" || !allowed.domains.includes(domain)) {
      return invalid(`#${number}: domain must be one of ${allowed.domains.join(", ")}, got ${JSON.stringify(domain)}`);
    }
    if (typeof priority !== "string" || !allowed.priorities.includes(priority)) {
      return invalid(
        `#${number}: priority must be one of ${allowed.priorities.join(", ")}, got ${JSON.stringify(priority)}`,
      );
    }
    if (verdicts.some((verdict) => verdict.number === number)) {
      return invalid(`#${number} appears more than once`);
    }
    verdicts.push({ number, domain, priority });
  }
  return { kind: "verdicts", verdicts };
}

async function applyOne(api: GitHubApi, config: LabelDomainsConfig, verdict: Verdict): Promise<ApplyOutcome> {
  const issuePath = `/repos/${config.repo}/issues/${verdict.number}`;
  const missing = missingNamespaces(await api.request<OpenIssue>("GET", issuePath));
  if (missing.length === 0) {
    return { kind: "skipped", number: verdict.number, why: "closed, a pull request, or already labeled" };
  }
  const labels = missing.map((namespace) => labelName(namespace, verdict[namespace as "domain" | "priority"]));
  if (config.dryRun) {
    return { kind: "would-label", number: verdict.number, labels };
  }
  await api.request("POST", `${issuePath}/labels`, { labels });
  return { kind: "labeled", number: verdict.number, labels };
}

export async function applyVerdicts(
  api: GitHubApi,
  config: LabelDomainsConfig,
  verdicts: readonly Verdict[],
): Promise<readonly ApplyOutcome[]> {
  if (verdicts.length > config.maxIssues) {
    throw new Error(`refusing to label ${verdicts.length} issues in one run, the cap is MAX_ISSUES=${config.maxIssues}`);
  }
  const outcomes: ApplyOutcome[] = [];
  for (const verdict of verdicts) {
    outcomes.push(await applyOne(api, config, verdict));
  }
  return outcomes;
}

export function readConfig(env: Readonly<Record<string, string | undefined>>): LabelDomainsConfig & { readonly token: string } {
  const token = env.GITHUB_TOKEN;
  const repo = env.GITHUB_REPOSITORY;
  if (!token || !repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error("GITHUB_TOKEN and GITHUB_REPOSITORY (owner/repo) are required");
  }
  const maxIssues = Number(env.MAX_ISSUES ?? "25");
  if (!Number.isInteger(maxIssues) || maxIssues <= 0) {
    throw new Error(`MAX_ISSUES must be a positive integer, got "${env.MAX_ISSUES}"`);
  }
  return { token, repo, maxIssues, dryRun: env.DRY_RUN !== "false" };
}

export function describe(outcome: ApplyOutcome): string {
  if (outcome.kind === "skipped") {
    return `#${outcome.number}: skipped, the issue is ${outcome.why}`;
  }
  return `#${outcome.number}: ${outcome.kind === "labeled" ? "labeled" : "would label"} ${outcome.labels.join(", ")}`;
}

if (import.meta.main) {
  const command = process.argv[2];
  const { token, ...config } = readConfig(process.env);
  const api = githubApi(token);
  if (command === "list") {
    console.log(JSON.stringify(await unlabeledIssues(api, config), null, 2));
  } else if (command === "apply") {
    const parsed = parseVerdicts(await Bun.stdin.text(), {
      domains: Object.keys(MANIFEST.domain),
      priorities: Object.keys(MANIFEST.priority),
    });
    if (parsed.kind === "invalid") {
      throw new Error(`refusing to label anything: ${parsed.reason}`);
    }
    const outcomes = await applyVerdicts(api, config, parsed.verdicts);
    for (const outcome of outcomes) {
      console.log(describe(outcome));
    }
    const count = (kind: ApplyOutcome["kind"]): number => outcomes.filter((outcome) => outcome.kind === kind).length;
    console.log(
      config.dryRun
        ? `DRY RUN, set DRY_RUN=false to apply: would label ${count("would-label")}, skipped ${count("skipped")} in ${config.repo}`
        : `labeled ${count("labeled")}, skipped ${count("skipped")} in ${config.repo}`,
    );
  } else {
    throw new Error('usage: label-issue-domains.ts list | apply (apply reads [{"number": 1, "domain": "routing", "priority": "p2"}] on stdin)');
  }
}
