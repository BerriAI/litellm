import { describe, expect, it } from "vitest";

import { scrollToReveal, type Span, type TabReveal, type Toward } from "./tabStripReveal";

const strip = { left: 100, right: 500 };

const reveal = (
  bounds: Span,
  tab: Span,
  neighbors: { readonly previous?: Span; readonly next?: Span } = {},
  toward: Toward = "travel",
) => {
  const request: TabReveal = { strip: bounds, tab, ...neighbors, startMargin: 64, endMargin: 64, toward };
  return scrollToReveal(request);
};

describe("scrollToReveal", () => {
  it("should leave the strip alone when the tab and its margins already fit", () => {
    expect(reveal(strip, { left: 200, right: 300 })).toBe(0);
  });

  it("should scroll forward far enough to show the tab plus its end margin", () => {
    expect(reveal(strip, { left: 450, right: 560 })).toBe(124);
  });

  it("should scroll back far enough to show the tab plus its start margin", () => {
    expect(reveal(strip, { left: 80, right: 180 })).toBe(-84);
  });

  it("should show the whole tab when the tab fits the strip but its margins do not", () => {
    expect(reveal(strip, { left: 300, right: 700 })).toBe(200);
  });

  it("should keep the tab's start in view when the tab is wider than the strip", () => {
    expect(reveal(strip, { left: 300, right: 760 })).toBe(200);
  });

  it("should give up the start margin before the end margin when a forward click cannot fit both", () => {
    expect(reveal({ left: 16, right: 269 }, { left: 300, right: 467 })).toBe(262);
  });

  it("should give up the end margin before the start margin when a backward click cannot fit both", () => {
    expect(reveal({ left: 16, right: 269 }, { left: -150, right: 100 })).toBe(-169);
  });

  it("should scroll forward when the tab is fully visible but sits inside the end margin", () => {
    expect(reveal(strip, { left: 380, right: 480 })).toBe(44);
  });

  it("should shrink the start margin only until the previous tab would stop peeking in", () => {
    expect(
      reveal(
        { left: 0, right: 265 },
        { left: 148, right: 315 },
        {
          previous: { left: 0, right: 124 },
          next: { left: 339, right: 437 },
        },
      ),
    ).toBe(100);
  });

  it("should stop scrolling toward the last tab where the tab before it would disappear", () => {
    expect(reveal({ left: 0, right: 218 }, { left: 224, right: 389 }, { previous: { left: 150, right: 200 } })).toBe(
      176,
    );
  });

  it("should keep the next tab peeking in after a forward click when the strip cannot also show the previous one", () => {
    expect(
      reveal(
        { left: 16, right: 146 },
        { left: 129, right: 244 },
        {
          previous: { left: 16, right: 105 },
          next: { left: 268, right: 306 },
        },
      ),
    ).toBe(146);
  });

  it("should keep the previous tab peeking in after a backward click when the strip cannot also show the next one", () => {
    expect(
      reveal(
        { left: 16, right: 146 },
        { left: -37, right: 78 },
        {
          previous: { left: -150, right: -61 },
          next: { left: 102, right: 140 },
        },
      ),
    ).toBe(-101);
  });

  it("should not move a strip that already shows a neighbor of the selected tab", () => {
    expect(
      reveal(
        { left: 16, right: 146 },
        { left: -17, right: 98 },
        { previous: { left: -130, right: -41 }, next: { left: 122, right: 160 } },
        "nearest",
      ),
    ).toBe(0);
  });

  it("should bring the selected tab back on screen with the next tab peeking in when the strip was scrolled away", () => {
    expect(
      reveal(
        { left: 0, right: 130 },
        { left: 138, right: 208 },
        { previous: { left: 0, right: 114 }, next: { left: 232, right: 341 } },
        "nearest",
      ),
    ).toBe(126);
  });

  it("should not move a strip that shows the selected tab next to the tab before it", () => {
    expect(
      reveal(
        { left: 16, right: 146 },
        { left: 64, right: 179 },
        { previous: { left: -49, right: 40 }, next: { left: 203, right: 241 } },
        "nearest",
      ),
    ).toBe(0);
  });

  it("should show the whole selected tab beside the next tab again when a narrower strip cuts it off", () => {
    expect(
      reveal(
        { left: 16, right: 184 },
        { left: 120, right: 234 },
        { previous: { left: 20, right: 96 }, next: { left: 258, right: 330 } },
        "nearest",
      ),
    ).toBe(98);
  });

  it("should not move a strip that shows the whole selected tab and more than a peek of the tab before it", () => {
    expect(
      reveal(
        { left: 16, right: 184 },
        { left: 66, right: 180 },
        { previous: { left: -20, right: 42 }, next: { left: 204, right: 270 } },
        "nearest",
      ),
    ).toBe(0);
  });

  it("should not move a strip that shows the whole selected tab and more than a peek of the tab after it", () => {
    expect(
      reveal(
        { left: 16, right: 200 },
        { left: 22, right: 136 },
        { previous: { left: -60, right: -2 }, next: { left: 160, right: 230 } },
        "nearest",
      ),
    ).toBe(0);
  });

  it("should not move a strip that sits a fraction of a pixel from where the tab before it peeks in", () => {
    expect(
      reveal(
        { left: 16, right: 146 },
        { left: 64, right: 179 },
        { previous: { left: -49, right: 40.4 }, next: { left: 203, right: 241 } },
        "nearest",
      ),
    ).toBe(0);
  });

  it("should bring the next tab into view when the selected first tab fills the strip", () => {
    expect(
      reveal({ left: 0, right: 130 }, { left: 0, right: 124 }, { next: { left: 148, right: 315 } }, "nearest"),
    ).toBe(42);
  });
});
