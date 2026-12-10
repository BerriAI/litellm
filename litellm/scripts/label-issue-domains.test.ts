import { afterEach, describe, expect, test } from "bun:test";

import type { GitHubApi } from "./auto-close-duplicates";
import { MANIFEST } from "./issue-labels";
import {
  BODY_CAP_CHARS,
  PAGE_SIZE,
  chatClient,
  labelIssueDomains,
  parseClassification,
  readConfig,
  userMessage,
  type LlmClient,
  type OpenIssue,
} from "./label-issue-domains";

const DOMAINS = ["llm-translation", "routing", "unknown"];

function issue(number: number, labels: readonly string[] = [], extra: Partial<OpenIssue> = {}): OpenIssue {
  return {
    number,
    title: `issue ${number}`,
    body: `body ${number}`,
    html_url: `https://github.com/BerriAI/litellm/issues/${number}`,
    labels: labels.map((name) => ({ name })),
    ...extra,
  };
}

function fakeApi(pages: readonly (readonly OpenIssue[])[]): { readonly api: GitHubApi; readonly calls: string[] } {
  const calls: string[] = [];
  const api: GitHubApi = {
    request: async <T>(method: string, path: string, body?: object): Promise<T> => {
      calls.push(`${method} ${path}${body === undefined ? "" : ` ${JSON.stringify(body)}`}`);
      if (method !== "GET") {
        return {} as T;
      }
      const page = Number(new URL(`https://api.github.com${path}`).searchParams.get("page"));
      return (pages[page - 1] ?? []) as T;
    },
  };
  return { api, calls };
}

const answering = (answers: Readonly<Record<string, string>>): LlmClient => ({
  complete: async (_system: string, user: string): Promise<string> => {
    const title = user.split("\n")[0]?.replace("Title: ", "") ?? "";
    const answer = answers[title];
    if (answer === undefined) {
      throw new Error("chat completion failed: 500 Internal Server Error");
    }
    return answer;
  },
});

const verdict = (domain: string): string => JSON.stringify({ domain, confidence: "high", reason: "because" });
const writes = (calls: readonly string[]): readonly string[] => calls.filter((call) => !call.startsWith("GET"));

describe("parseClassification", () => {
  test("reads the JSON object even when the model wraps it in prose or a code fence", () => {
    const raw = `Here you go:\n\`\`\`json\n${verdict("routing")}\n\`\`\``;
    expect(parseClassification(raw, DOMAINS)).toEqual({
      kind: "classification",
      classification: { domain: "routing", confidence: "high", reason: "because" },
    });
  });

  test.each([
    ["a domain outside the manifest", JSON.stringify({ domain: "security", confidence: "high", reason: "r" })],
    ["a made-up confidence", JSON.stringify({ domain: "routing", confidence: "certain", reason: "r" })],
    ["an empty reason", JSON.stringify({ domain: "routing", confidence: "low", reason: " " })],
    ["no JSON at all", "I think this is routing"],
    ["broken JSON", '{"domain": "routing"'],
  ])("rejects %s", (_name, raw) => {
    expect(parseClassification(raw, DOMAINS).kind).toBe("invalid");
  });
});

describe("userMessage", () => {
  test("caps a long body and says so", () => {
    const message = userMessage({ title: "t", body: "x".repeat(BODY_CAP_CHARS + 50) });
    expect(message).toContain(`[body truncated at ${BODY_CAP_CHARS} characters]`);
    expect(message).not.toContain("x".repeat(BODY_CAP_CHARS + 1));
  });

  test("an issue with no body still carries its title", () => {
    expect(userMessage({ title: "only a title", body: null })).toContain("Title: only a title");
  });
});

describe("labelIssueDomains", () => {
  const config = { repo: "BerriAI/litellm", dryRun: false, maxIssues: 25 };

  test("labels only open issues that have no domain label, and skips pull requests", async () => {
    const { api, calls } = fakeApi([
      [issue(1), issue(2, ["bug", "domain:ui"]), issue(3, [], { pull_request: {} }), issue(4, ["bug"])],
    ]);
    const llm = answering({ "issue 1": verdict("routing"), "issue 4": verdict("llm-translation") });

    const outcomes = await labelIssueDomains(api, llm, config, "prompt", DOMAINS);

    expect(outcomes.map((outcome) => `${outcome.kind} ${outcome.number}`)).toEqual(["labeled 1", "labeled 4"]);
    expect(writes(calls)).toEqual([
      'POST /repos/BerriAI/litellm/issues/1/labels {"labels":["domain:routing"]}',
      'POST /repos/BerriAI/litellm/issues/4/labels {"labels":["domain:llm-translation"]}',
    ]);
  });

  test("a dry run classifies and writes nothing", async () => {
    const { api, calls } = fakeApi([[issue(1)]]);

    const outcomes = await labelIssueDomains(api, answering({ "issue 1": verdict("routing") }), { ...config, dryRun: true }, "prompt", DOMAINS);

    expect(outcomes).toEqual([
      { kind: "would-label", number: 1, title: "issue 1", html_url: issue(1).html_url, domain: "routing", confidence: "high", reason: "because" },
    ]);
    expect(writes(calls)).toEqual([]);
  });

  test("an invalid answer or a failed model call leaves that issue unlabeled and the rest still get labeled", async () => {
    const { api, calls } = fakeApi([[issue(1), issue(2), issue(3)]]);
    const llm = answering({ "issue 1": verdict("not-a-domain"), "issue 3": verdict("unknown") });

    const outcomes = await labelIssueDomains(api, llm, config, "prompt", DOMAINS);

    expect(outcomes.map((outcome) => outcome.kind)).toEqual(["failed", "failed", "labeled"]);
    expect(writes(calls)).toEqual(['POST /repos/BerriAI/litellm/issues/3/labels {"labels":["domain:unknown"]}']);
  });

  test("keeps paging until it has enough unlabeled issues, then stops at the cap", async () => {
    const labeled = Array.from({ length: PAGE_SIZE }, (_, index) => issue(index + 1, ["domain:ui"]));
    const fresh = Array.from({ length: PAGE_SIZE }, (_, index) => issue(1000 + index));
    const { api, calls } = fakeApi([labeled, fresh, [issue(5000)]]);
    const llm: LlmClient = { complete: async () => verdict("routing") };

    const outcomes = await labelIssueDomains(api, llm, { ...config, maxIssues: 3 }, "prompt", DOMAINS);

    expect(outcomes.map((outcome) => outcome.number)).toEqual([1000, 1001, 1002]);
    expect(calls.filter((call) => call.startsWith("GET"))).toHaveLength(2);
  });
});

describe("chatClient", () => {
  const realFetch = globalThis.fetch;
  afterEach(() => {
    globalThis.fetch = realFetch;
  });

  const respondWith = (payload: object): void => {
    globalThis.fetch = (async () => new Response(JSON.stringify(payload))) as unknown as typeof fetch;
  };

  test("returns the first choice's text", async () => {
    respondWith({ choices: [{ finish_reason: "stop", message: { content: "answer" } }] });
    expect(await chatClient("https://llm.example.com/v1", "key", "m").complete("s", "u")).toBe("answer");
  });

  test("names the output cap when a reasoning model spends it all before answering", async () => {
    respondWith({ choices: [{ finish_reason: "length", message: { content: "" } }] });
    expect(chatClient("https://llm.example.com/v1", "key", "m").complete("s", "u")).rejects.toThrow("ran out of");
  });
});

describe("readConfig", () => {
  const env = {
    GITHUB_TOKEN: "token",
    GITHUB_REPOSITORY: "BerriAI/litellm",
    ISSUE_DOMAIN_API_BASE: "https://llm.example.com/v1",
    ISSUE_DOMAIN_API_KEY: "key",
    ISSUE_DOMAIN_MODEL: "some-model",
  };

  test("is a dry run unless DRY_RUN is exactly false", () => {
    expect(readConfig(env).dryRun).toBe(true);
    expect(readConfig({ ...env, DRY_RUN: "true" }).dryRun).toBe(true);
    expect(readConfig({ ...env, DRY_RUN: "false" }).dryRun).toBe(false);
  });

  test.each([
    ["a missing model", { ...env, ISSUE_DOMAIN_MODEL: undefined }],
    ["a base URL with no scheme", { ...env, ISSUE_DOMAIN_API_BASE: "llm.example.com" }],
    ["a repo that is not owner/name", { ...env, GITHUB_REPOSITORY: "litellm" }],
    ["a cap of zero", { ...env, MAX_ISSUES: "0" }],
  ])("refuses %s", (_name, bad) => {
    expect(() => readConfig(bad)).toThrow();
  });
});

describe("the prompt", () => {
  test("describes exactly the domains in the label manifest", async () => {
    const prompt = await Bun.file(`${import.meta.dir}/../../.github/prompts/issue-domain.md`).text();
    const described = [...prompt.matchAll(/^- `([a-z-]+)`:/gm)].map((match) => match[1]);
    expect(described.toSorted()).toEqual(Object.keys(MANIFEST.domain).toSorted());
  });
});
