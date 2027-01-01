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

  it("should show the whole tab when the tab fits the strip but its margins do not", () => {
    expect(scrollToReveal(strip, { left: 300, right: 700 }, 64, 64)).toBe(200);
  });

  it("should keep the tab's start in view when the tab is wider than the strip", () => {
    expect(scrollToReveal(strip, { left: 300, right: 760 }, 64, 64)).toBe(200);
  });

  it("should give up the start margin before the end margin when a forward click cannot fit both", () => {
    expect(scrollToReveal({ left: 16, right: 269 }, { left: 300, right: 467 }, 64, 64)).toBe(262);
  });

  it("should give up the end margin before the start margin when a backward click cannot fit both", () => {
    expect(scrollToReveal({ left: 16, right: 269 }, { left: -150, right: 100 }, 64, 64)).toBe(-169);
  });

  it("should scroll forward when the tab is fully visible but sits inside the end margin", () => {
    expect(scrollToReveal(strip, { left: 380, right: 480 }, 64, 64)).toBe(44);
  });
});
