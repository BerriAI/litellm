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

const ALLOWED = { domains: ["llm-translation", "routing", "unknown"], priorities: ["p0", "p1", "p2", "p3"] };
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
  test("lists open issues missing a domain or a priority label, and never pull requests", async () => {
    const { api } = fakeApi([
      [
        issue(1),
        issue(2, ["bug", "domain:ui", "priority:p2"]),
        issue(3, [], { pull_request: {} }),
        issue(4, ["domain:ui"]),
        issue(5, ["priority:p1"]),
      ],
    ]);

    const found = await unlabeledIssues(api, { repo: REPO, maxIssues: 25 });

    expect(found.map((item) => item.number)).toEqual([1, 4, 5]);
    expect(found[1]).toEqual({ number: 4, title: "issue 4", url: issue(4).html_url, labels: ["domain:ui"], body: "body 4" });
  });

  test("keeps paging until it has enough unlabeled issues, then stops at the cap", async () => {
    const labeled = Array.from({ length: PAGE_SIZE }, (_, index) => issue(index + 1, ["domain:ui", "priority:p3"]));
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
  test("keeps the number, the domain, and the priority, and drops anything else", () => {
    const raw = JSON.stringify([{ number: 7, domain: "routing", priority: "p2", reason: "fallback did not fire" }]);
    expect(parseVerdicts(raw, ALLOWED)).toEqual({
      kind: "verdicts",
      verdicts: [{ number: 7, domain: "routing", priority: "p2" }],
    });
  });

  const good = { number: 7, domain: "routing", priority: "p2" };

  test.each([
    ["a domain outside the manifest", [{ ...good, domain: "security" }]],
    ["a full label instead of a domain", [{ ...good, domain: "domain:routing" }]],
    ["a priority outside the manifest", [{ ...good, priority: "p4" }]],
    ["a missing priority", [{ number: 7, domain: "routing" }]],
    ["a number that is not an issue number", [{ ...good, number: "7" }]],
    ["the same issue twice", [good, { ...good, domain: "unknown" }]],
    ["an object instead of an array", good],
  ])("rejects %s", (_name, verdicts) => {
    expect(parseVerdicts(JSON.stringify(verdicts), ALLOWED).kind).toBe("invalid");
  });

  test("rejects text that is not JSON", () => {
    expect(parseVerdicts("#7 is routing", ALLOWED).kind).toBe("invalid");
  });
});

describe("applyVerdicts", () => {
  const config = { repo: REPO, dryRun: false, maxIssues: 25 };
  const verdict = (number: number) => ({ number, domain: "routing", priority: "p2" });

  test("adds the domain and the priority in one call and nothing else", async () => {
    const { api, calls } = fakeApi([[issue(1), issue(4, ["bug"])]]);

    const outcomes = await applyVerdicts(api, config, [verdict(1), { number: 4, domain: "llm-translation", priority: "p0" }]);

    expect(outcomes.map((outcome) => outcome.kind)).toEqual(["labeled", "labeled"]);
    expect(writes(calls)).toEqual([
      `POST /repos/${REPO}/issues/1/labels {"labels":["domain:routing","priority:p2"]}`,
      `POST /repos/${REPO}/issues/4/labels {"labels":["domain:llm-translation","priority:p0"]}`,
    ]);
  });

  test("keeps a domain or a priority that is already on the issue and adds only the other", async () => {
    const { api, calls } = fakeApi([[issue(1, ["domain:ui"]), issue(2, ["priority:p0"])]]);

    await applyVerdicts(api, config, [verdict(1), verdict(2)]);

    expect(writes(calls)).toEqual([
      `POST /repos/${REPO}/issues/1/labels {"labels":["priority:p2"]}`,
      `POST /repos/${REPO}/issues/2/labels {"labels":["domain:routing"]}`,
    ]);
  });

  test("a dry run checks every issue and writes nothing", async () => {
    const { api, calls } = fakeApi([[issue(1)]]);

    const outcomes = await applyVerdicts(api, { ...config, dryRun: true }, [verdict(1)]);

    expect(outcomes).toEqual([{ kind: "would-label", number: 1, labels: ["domain:routing", "priority:p2"] }]);
    expect(writes(calls)).toEqual([]);
  });

  test("skips a pull request, a closed issue, and an issue someone labeled in the meantime", async () => {
    const { api, calls } = fakeApi([
      [
        issue(1, [], { pull_request: {} }),
        issue(2, [], { state: "closed" }),
        issue(3, ["domain:ui", "priority:p1"]),
        issue(4),
      ],
    ]);

    const outcomes = await applyVerdicts(api, config, [1, 2, 3, 4].map(verdict));

    expect(outcomes.map((outcome) => outcome.kind)).toEqual(["skipped", "skipped", "skipped", "labeled"]);
    expect(writes(calls)).toEqual([`POST /repos/${REPO}/issues/4/labels {"labels":["domain:routing","priority:p2"]}`]);
  });

  test("refuses a batch larger than the cap before touching GitHub", async () => {
    const { api, calls } = fakeApi([[issue(1), issue(2)]]);

    expect(applyVerdicts(api, { ...config, maxIssues: 1 }, [verdict(1), verdict(2)])).rejects.toThrow("MAX_ISSUES=1");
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
  test("describes exactly the domains and the priorities in the label manifest", async () => {
    const prompt = await Bun.file(`${import.meta.dir}/../../.github/prompts/issue-domain.md`).text();
    const described = [...prompt.matchAll(/^- `([a-z0-9-]+)`:/gm)].map((match) => match[1]);
    const allowed = [...Object.keys(MANIFEST.domain), ...Object.keys(MANIFEST.priority)];
    expect(described.toSorted()).toEqual(allowed.toSorted());
  });
});
