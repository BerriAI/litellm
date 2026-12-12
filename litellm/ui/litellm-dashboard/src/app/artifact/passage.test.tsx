import { describe, expect, it } from "vitest";
import { passageFragment, passageRange } from "./passage";

const revision = "a".repeat(64);
const articleWithText = () => {
  const article = document.createElement("article");
  article.innerHTML = "<p>plan <strong>first</strong></p><p>then publish</p>";
  return article;
};

describe("passage links", () => {
  it("restores both endpoints across formatting and paragraphs in a fresh document", () => {
    const article = articleWithText();
    const range = document.createRange();
    range.setStart(article.querySelector("strong")!.firstChild!, 2);
    range.setEnd(article.lastElementChild!.firstChild!, 4);
    const hash = passageFragment(article, range, revision);
    expect(hash).toBe(`#passage-${revision}-7-14`);
    const restored = passageRange(articleWithText(), hash!, revision);
    expect(restored?.toString()).toBe("rstthen");
    expect(passageRange(article, hash!, "b".repeat(64))).toBe("stale");
  });

  it("ignores selections outside the article and invalid offsets", () => {
    const range = document.createRange();
    range.selectNodeContents(articleWithText());
    expect(passageFragment(articleWithText(), range, revision)).toBeUndefined();
    for (const offsets of ["99-101", "12-5", "1-1", "1-9007199254740992"]) {
      expect(passageRange(articleWithText(), `#passage-${revision}-${offsets}`, revision)).toBeUndefined();
    }
  });
});
