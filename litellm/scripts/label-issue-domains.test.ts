import { describe, expect, test } from "bun:test";

import type { GitHubApi } from "./auto-close-duplicates";
import { MANIFEST } from "./issue-labels";
import {
  BODY_CAP_CHARS,
  PAGE_SIZE,
  applyVerdicts,
  parseVerdicts,
  readConfig,
  unlabeledIssues,
  type OpenIssue,
} from "./label-issue-domains";

const DOMAINS = ["llm-translation", "routing", "unknown"];
const REPO = "BerriAI/litellm";

function issue(number: number, labels: readonly string[] = [], extra: Partial<OpenIssue> = {}): OpenIssue {
  return {
    number,
    title: `issue ${number}`,
    body: `body ${number}`,
    html_url: `https://github.com/${REPO}/issues/${number}`,
    state: "open",
    labels: labels.map((name) => ({ name })),
    ...extra,
  };
}

function fakeApi(pages: readonly (readonly OpenIssue[])[]): { readonly api: GitHubApi; readonly calls: string[] } {
  const calls: string[] = [];
  const byNumber = new Map(pages.flat().map((item) => [item.number, item]));
  const api: GitHubApi = {
    request: async <T>(method: string, path: string, body?: object): Promise<T> => {
      calls.push(`${method} ${path}${body === undefined ? "" : ` ${JSON.stringify(body)}`}`);
      if (method !== "GET") {
        return {} as T;
      }
      const url = new URL(`https://api.github.com${path}`);
      const single = url.pathname.match(/\/issues\/(\d+)$/);
      if (single !== null) {
        const found = byNumber.get(Number(single[1]));
        if (found === undefined) {
          throw new Error(`GET ${path} failed: 404 Not Found`);
        }
        return found as T;
      }
      return (pages[Number(url.searchParams.get("page")) - 1] ?? []) as T;
    },
  };
  return { api, calls };
}

const writes = (calls: readonly string[]): readonly string[] => calls.filter((call) => !call.startsWith("GET"));

describe("unlabeledIssues", () => {
  test("lists only open issues that have no domain label, and never pull requests", async () => {
    const { api } = fakeApi([[issue(1), issue(2, ["bug", "domain:ui"]), issue(3, [], { pull_request: {} }), issue(4, ["bug"])]]);

    const found = await unlabeledIssues(api, { repo: REPO, maxIssues: 25 });

    expect(found.map((item) => item.number)).toEqual([1, 4]);
    expect(found[0]).toEqual({ number: 1, title: "issue 1", url: issue(1).html_url, body: "body 1" });
  });

  test("keeps paging until it has enough unlabeled issues, then stops at the cap", async () => {
    const labeled = Array.from({ length: PAGE_SIZE }, (_, index) => issue(index + 1, ["domain:ui"]));
    const fresh = Array.from({ length: PAGE_SIZE }, (_, index) => issue(1000 + index));
    const { api, calls } = fakeApi([labeled, fresh, [issue(5000)]]);

    const found = await unlabeledIssues(api, { repo: REPO, maxIssues: 3 });

    expect(found.map((item) => item.number)).toEqual([1000, 1001, 1002]);
    expect(calls).toHaveLength(2);
  });

  test("caps a long body and says so, and an empty body is an empty string", async () => {
    const { api } = fakeApi([[issue(1, [], { body: "x".repeat(BODY_CAP_CHARS + 50) }), issue(2, [], { body: null })]]);

    const [long, empty] = await unlabeledIssues(api, { repo: REPO, maxIssues: 25 });

    expect(long?.body).toContain(`[body truncated at ${BODY_CAP_CHARS} characters]`);
    expect(long?.body).not.toContain("x".repeat(BODY_CAP_CHARS + 1));
    expect(empty?.body).toBe("");
  });
});

describe("parseVerdicts", () => {
  test("keeps the number and the domain and drops anything else", () => {
    const raw = JSON.stringify([{ number: 7, domain: "routing", reason: "fallback did not fire" }]);
    expect(parseVerdicts(raw, DOMAINS)).toEqual({ kind: "verdicts", verdicts: [{ number: 7, domain: "routing" }] });
  });

  test.each([
    ["a domain outside the manifest", [{ number: 7, domain: "security" }]],
    ["a full label instead of a domain", [{ number: 7, domain: "domain:routing" }]],
    ["a number that is not an issue number", [{ number: "7", domain: "routing" }]],
    ["the same issue twice", [{ number: 7, domain: "routing" }, { number: 7, domain: "unknown" }]],
    ["an object instead of an array", { number: 7, domain: "routing" }],
  ])("rejects %s", (_name, verdicts) => {
    expect(parseVerdicts(JSON.stringify(verdicts), DOMAINS).kind).toBe("invalid");
  });

  test("rejects text that is not JSON", () => {
    expect(parseVerdicts("#7 is routing", DOMAINS).kind).toBe("invalid");
  });
});

describe("applyVerdicts", () => {
  const config = { repo: REPO, dryRun: false, maxIssues: 25 };

  test("adds one domain label per issue and nothing else", async () => {
    const { api, calls } = fakeApi([[issue(1), issue(4, ["bug"])]]);

    const outcomes = await applyVerdicts(api, config, [
      { number: 1, domain: "routing" },
      { number: 4, domain: "llm-translation" },
    ]);

    expect(outcomes.map((outcome) => outcome.kind)).toEqual(["labeled", "labeled"]);
    expect(writes(calls)).toEqual([
      `POST /repos/${REPO}/issues/1/labels {"labels":["domain:routing"]}`,
      `POST /repos/${REPO}/issues/4/labels {"labels":["domain:llm-translation"]}`,
    ]);
  });

  test("a dry run checks every issue and writes nothing", async () => {
    const { api, calls } = fakeApi([[issue(1)]]);

    const outcomes = await applyVerdicts(api, { ...config, dryRun: true }, [{ number: 1, domain: "routing" }]);

    expect(outcomes).toEqual([{ kind: "would-label", number: 1, domain: "routing" }]);
    expect(writes(calls)).toEqual([]);
  });

  test("skips a pull request, a closed issue, and an issue someone labeled in the meantime", async () => {
    const { api, calls } = fakeApi([
      [issue(1, [], { pull_request: {} }), issue(2, [], { state: "closed" }), issue(3, ["domain:ui"]), issue(4)],
    ]);

    const outcomes = await applyVerdicts(
      api,
      config,
      [1, 2, 3, 4].map((number) => ({ number, domain: "routing" })),
    );

    expect(outcomes.map((outcome) => outcome.kind)).toEqual(["skipped", "skipped", "skipped", "labeled"]);
    expect(writes(calls)).toEqual([`POST /repos/${REPO}/issues/4/labels {"labels":["domain:routing"]}`]);
  });

  test("refuses a batch larger than the cap before touching GitHub", async () => {
    const { api, calls } = fakeApi([[issue(1), issue(2)]]);
    const verdicts = [1, 2].map((number) => ({ number, domain: "routing" }));

    expect(applyVerdicts(api, { ...config, maxIssues: 1 }, verdicts)).rejects.toThrow("MAX_ISSUES=1");
    expect(calls).toEqual([]);
  });
});

describe("readConfig", () => {
  const env = { GITHUB_TOKEN: "token", GITHUB_REPOSITORY: REPO };

  test("is a dry run unless DRY_RUN is exactly false", () => {
    expect(readConfig(env).dryRun).toBe(true);
    expect(readConfig({ ...env, DRY_RUN: "true" }).dryRun).toBe(true);
    expect(readConfig({ ...env, DRY_RUN: "false" }).dryRun).toBe(false);
  });

  test.each([
    ["a missing token", { ...env, GITHUB_TOKEN: undefined }],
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
