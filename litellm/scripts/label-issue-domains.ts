#!/usr/bin/env bun

import { githubApi, type GitHubApi } from "./auto-close-duplicates";
import { MANIFEST, labelName, namespaceOf } from "./issue-labels";

declare const process: { readonly env: Readonly<Record<string, string | undefined>>; exitCode?: number };

export interface OpenIssue {
  readonly number: number;
  readonly title: string;
  readonly body: string | null;
  readonly html_url: string;
  readonly labels: readonly { readonly name: string }[];
  readonly pull_request?: unknown;
}

export interface LlmClient {
  readonly complete: (system: string, user: string) => Promise<string>;
}

export interface LabelDomainsConfig {
  readonly repo: string;
  readonly dryRun: boolean;
  readonly maxIssues: number;
}

export interface Classification {
  readonly domain: string;
  readonly confidence: "high" | "medium" | "low";
  readonly reason: string;
}

export type ParsedClassification =
  | { readonly kind: "classification"; readonly classification: Classification }
  | { readonly kind: "invalid"; readonly reason: string };

export type IssueOutcome = Pick<OpenIssue, "number" | "title" | "html_url"> &
  (
    | ({ readonly kind: "labeled" | "would-label" } & Classification)
    | { readonly kind: "failed"; readonly error: string }
  );

export const PAGE_SIZE = 100;
export const BODY_CAP_CHARS = 8000;
const CONFIDENCES = ["high", "medium", "low"] as const;
const CONCURRENCY = 5;
const MAX_OUTPUT_TOKENS = 4000;

export function needsDomain(issue: OpenIssue): boolean {
  return issue.pull_request === undefined && !issue.labels.some((label) => namespaceOf(label.name) === "domain");
}

export async function unlabeledIssues(
  api: GitHubApi,
  repo: string,
  limit: number,
  page = 1,
  found: readonly OpenIssue[] = [],
): Promise<readonly OpenIssue[]> {
  const batch = await api.request<readonly OpenIssue[]>(
    "GET",
    `/repos/${repo}/issues?state=open&sort=created&direction=desc&per_page=${PAGE_SIZE}&page=${page}`,
  );
  const all = [...found, ...batch.filter(needsDomain)];
  if (all.length >= limit || batch.length < PAGE_SIZE) {
    return all.slice(0, limit);
  }
  return unlabeledIssues(api, repo, limit, page + 1, all);
}

export function userMessage(issue: Pick<OpenIssue, "title" | "body">): string {
  const body = issue.body ?? "";
  const capped =
    body.length > BODY_CAP_CHARS ? `${body.slice(0, BODY_CAP_CHARS)}\n\n[body truncated at ${BODY_CAP_CHARS} characters]` : body;
  return `Title: ${issue.title}\n\n${capped}`;
}

const invalid = (reason: string): ParsedClassification => ({ kind: "invalid", reason });

export function parseClassification(raw: string, domains: readonly string[]): ParsedClassification {
  const start = raw.indexOf("{");
  const end = raw.lastIndexOf("}");
  if (start === -1 || end <= start) {
    return invalid("the model did not return a JSON object");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.slice(start, end + 1));
  } catch {
    return invalid("the model's JSON did not parse");
  }
  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    return invalid("the model did not return a JSON object");
  }
  const { domain, confidence, reason } = parsed as Readonly<Record<string, unknown>>;
  if (typeof domain !== "string" || !domains.includes(domain)) {
    return invalid(`domain must be one of ${domains.join(", ")}, got ${JSON.stringify(domain)}`);
  }
  const level = CONFIDENCES.find((value) => value === confidence);
  if (level === undefined) {
    return invalid(`confidence must be one of ${CONFIDENCES.join(", ")}, got ${JSON.stringify(confidence)}`);
  }
  if (typeof reason !== "string" || reason.trim() === "") {
    return invalid("reason must be a non-empty string");
  }
  return { kind: "classification", classification: { domain, confidence: level, reason: reason.trim() } };
}

async function labelOne(
  api: GitHubApi,
  llm: LlmClient,
  config: LabelDomainsConfig,
  prompt: string,
  domains: readonly string[],
  issue: OpenIssue,
): Promise<IssueOutcome> {
  const { number, title, html_url } = issue;
  try {
    const parsed = parseClassification(await llm.complete(prompt, userMessage(issue)), domains);
    if (parsed.kind === "invalid") {
      return { kind: "failed", number, title, html_url, error: parsed.reason };
    }
    if (config.dryRun) {
      return { kind: "would-label", number, title, html_url, ...parsed.classification };
    }
    await api.request("POST", `/repos/${config.repo}/issues/${number}/labels`, {
      labels: [labelName("domain", parsed.classification.domain)],
    });
    return { kind: "labeled", number, title, html_url, ...parsed.classification };
  } catch (error) {
    return { kind: "failed", number, title, html_url, error: error instanceof Error ? error.message : String(error) };
  }
}

export async function labelIssueDomains(
  api: GitHubApi,
  llm: LlmClient,
  config: LabelDomainsConfig,
  prompt: string,
  domains: readonly string[],
): Promise<readonly IssueOutcome[]> {
  const issues = await unlabeledIssues(api, config.repo, config.maxIssues);
  const outcomes: IssueOutcome[] = [];
  for (let offset = 0; offset < issues.length; offset += CONCURRENCY) {
    const batch = issues.slice(offset, offset + CONCURRENCY);
    outcomes.push(...(await Promise.all(batch.map((issue) => labelOne(api, llm, config, prompt, domains, issue)))));
  }
  return outcomes;
}

export function chatClient(apiBase: string, apiKey: string, model: string): LlmClient {
  return {
    complete: async (system: string, user: string): Promise<string> => {
      const response = await fetch(`${apiBase.replace(/\/+$/, "")}/chat/completions`, {
        method: "POST",
        headers: { Authorization: `Bearer ${apiKey}`, "Content-Type": "application/json" },
        body: JSON.stringify({
          model,
          max_tokens: MAX_OUTPUT_TOKENS,
          messages: [
            { role: "system", content: system },
            { role: "user", content: user },
          ],
        }),
      });
      if (!response.ok) {
        throw new Error(`chat completion failed: ${response.status} ${response.statusText}`);
      }
      const payload = (await response.json()) as {
        readonly choices?: readonly {
          readonly finish_reason?: string;
          readonly message?: { readonly content?: string | null };
        }[];
      };
      const choice = payload.choices?.[0];
      const content = choice?.message?.content;
      if (choice?.finish_reason === "length") {
        throw new Error(`the model ran out of its ${MAX_OUTPUT_TOKENS} output tokens before finishing the JSON`);
      }
      if (typeof content !== "string" || content === "") {
        throw new Error("the model returned no content");
      }
      return content;
    },
  };
}

export function readConfig(
  env: Readonly<Record<string, string | undefined>>,
): LabelDomainsConfig & { readonly token: string; readonly apiBase: string; readonly apiKey: string; readonly model: string } {
  const token = env.GITHUB_TOKEN;
  const repo = env.GITHUB_REPOSITORY;
  if (!token || !repo || !/^[\w.-]+\/[\w.-]+$/.test(repo)) {
    throw new Error("GITHUB_TOKEN and GITHUB_REPOSITORY (owner/repo) are required");
  }
  const apiBase = env.ISSUE_DOMAIN_API_BASE;
  const apiKey = env.ISSUE_DOMAIN_API_KEY;
  const model = env.ISSUE_DOMAIN_MODEL;
  if (!apiBase || !/^https?:\/\//.test(apiBase)) {
    throw new Error("ISSUE_DOMAIN_API_BASE must be an OpenAI-compatible base URL, e.g. https://llm.example.com/v1");
  }
  if (!apiKey || !model) {
    throw new Error("ISSUE_DOMAIN_API_KEY and ISSUE_DOMAIN_MODEL are required");
  }
  const maxIssues = Number(env.MAX_ISSUES ?? "25");
  if (!Number.isInteger(maxIssues) || maxIssues <= 0) {
    throw new Error(`MAX_ISSUES must be a positive integer, got "${env.MAX_ISSUES}"`);
  }
  return { token, repo, apiBase, apiKey, model, maxIssues, dryRun: env.DRY_RUN !== "false" };
}

export function describe(outcome: IssueOutcome): string {
  const head = `#${outcome.number} ${outcome.title}`;
  if (outcome.kind === "failed") {
    return `${head}\n  failed: ${outcome.error}`;
  }
  const verb = outcome.kind === "labeled" ? "labeled" : "would label";
  return `${head}\n  ${verb} ${labelName("domain", outcome.domain)} (${outcome.confidence}): ${outcome.reason}`;
}

if (import.meta.main) {
  const { token, apiBase, apiKey, model, ...config } = readConfig(process.env);
  const prompt = await Bun.file(`${import.meta.dir}/../../.github/prompts/issue-domain.md`).text();
  const outcomes = await labelIssueDomains(
    githubApi(token),
    chatClient(apiBase, apiKey, model),
    config,
    prompt,
    Object.keys(MANIFEST.domain),
  );
  for (const outcome of outcomes) {
    console.log(describe(outcome));
  }
  const failed = outcomes.filter((outcome) => outcome.kind === "failed").length;
  const mode = config.dryRun ? "DRY RUN, set DRY_RUN=false to apply" : "applied";
  console.log(`${mode}: ${outcomes.length - failed} of ${outcomes.length} unlabeled issues in ${config.repo} placed, ${failed} failed`);
  if (failed > 0) {
    process.exitCode = 1;
  }
}
