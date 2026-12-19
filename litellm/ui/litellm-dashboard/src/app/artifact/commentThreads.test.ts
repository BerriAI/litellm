import { describe, expect, it } from "vitest";

import type { ArtifactComment } from "@/app/(dashboard)/artifacts/api";
import {
  agentPrompt,
  authorColor,
  commentedPassages,
  commentThreads,
  initials,
  openThreadCount,
  unicodeLength,
} from "./commentThreads";

const HASH = "a".repeat(64);

function comment(id: string, fields: Partial<ArtifactComment> = {}): ArtifactComment {
  return {
    comment_id: id,
    artifact_id: "artifact",
    parent_id: null,
    author_user_id: "owner",
    author_email: "owner@example.com",
    body: id,
    anchor: null,
    resolved: false,
    resolved_by: null,
    created_at: "2026-12-01T00:00:00Z",
    can_delete: true,
    ...fields,
  };
}

const anchored = comment("anchored", { anchor: { quote: "Ship", start: 3, end: 7, content_hash: HASH } });
const stale = comment("stale", { anchor: { quote: "Old", start: 0, end: 3, content_hash: "b".repeat(64) } });
const done = comment("done", { resolved: true, anchor: { quote: "Done", start: 9, end: 13, content_hash: HASH } });
const reply = comment("reply", { parent_id: "anchored" });
const all = [anchored, reply, stale, done];

describe("commentThreads", () => {
  it("groups replies under their thread and hides resolved threads unless asked", () => {
    expect(commentThreads(all, false).map(({ first, replies }) => [first.body, replies.map((r) => r.body)])).toEqual([
      ["anchored", ["reply"]],
      ["stale", []],
    ]);
    expect(commentThreads(all, true).map(({ first }) => first.body)).toEqual(["anchored", "stale", "done"]);
  });

  it("counts open threads, not replies or resolved threads", () => {
    expect(openThreadCount(all)).toBe(2);
  });
});

describe("commentedPassages", () => {
  it("highlights only open passages quoted from the revision on screen", () => {
    expect(commentedPassages(all, HASH)).toEqual([{ commentId: "anchored", start: 3, end: 7 }]);
  });
});

describe("authors", () => {
  it("gives each person one stable color and readable initials", () => {
    expect(authorColor("mate")).toBe(authorColor("mate"));
    expect(new Set(["a", "b", "c", "d", "e"].map(authorColor)).size).toBeGreaterThan(1);
    expect(initials("jane.doe@example.com")).toBe("JD");
    expect(initials("krrish@example.com")).toBe("KR");
  });
});

describe("unicodeLength", () => {
  it("counts Unicode code points rather than UTF-16 code units", () => {
    const text = "a".repeat(3000) + "\u{1F600}".repeat(600);
    expect(text.length).toBe(4200);
    expect(unicodeLength(text)).toBe(3600);
  });
});

describe("agentPrompt", () => {
  it("names the page and the tools the agent reads and resolves comments with", () => {
    const prompt = agentPrompt("https://gateway.example/ui/artifact?id=abc");
    expect(prompt).toContain("https://gateway.example/ui/artifact?id=abc");
    expect(prompt).toContain("litellm_list_artifact_comments");
    expect(prompt).toContain("litellm_resolve_artifact_comments");
  });
});
