import { describe, expect, it } from "vitest";

import { scrollToReveal } from "./tabStripReveal";

const strip = { left: 100, right: 500 };

describe("scrollToReveal", () => {
  it("should leave the strip alone when the tab and its margins already fit", () => {
    expect(scrollToReveal(strip, { left: 200, right: 300 }, 64, 64)).toBe(0);
  });

  it("should scroll forward far enough to show the tab plus its end margin", () => {
    expect(scrollToReveal(strip, { left: 450, right: 560 }, 64, 64)).toBe(124);
  });

  it("should scroll back far enough to show the tab plus its start margin", () => {
    expect(scrollToReveal(strip, { left: 80, right: 180 }, 64, 64)).toBe(-84);
  });

  it("should keep the tab's start in view when the tab and its margins are wider than the strip", () => {
    expect(scrollToReveal(strip, { left: 300, right: 700 }, 64, 64)).toBe(136);
  });

  it("should scroll forward when the tab is fully visible but sits inside the end margin", () => {
    expect(scrollToReveal(strip, { left: 380, right: 480 }, 64, 64)).toBe(44);
  });
});
