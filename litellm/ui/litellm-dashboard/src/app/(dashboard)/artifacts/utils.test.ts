import { describe, expect, it } from "vitest";

import { artifactViewerHref, selectableVisibilities } from "./utils";

const EVERYTHING = { publicLinks: true, everyone: true, team: true };

describe("selectableVisibilities", () => {
  it("offers public only when the gateway allows public links", () => {
    expect(selectableVisibilities({ ...EVERYTHING, publicLinks: false }, "private")).toEqual([
      "private",
      "team",
      "everyone",
    ]);
    expect(selectableVisibilities(EVERYTHING, "private")).toEqual(["private", "team", "everyone", "public"]);
  });

  it("offers team only for an artifact that has a team", () => {
    expect(selectableVisibilities({ ...EVERYTHING, team: false }, "private")).toEqual([
      "private",
      "everyone",
      "public",
    ]);
  });

  it("offers everyone on the gateway only when the gateway allows sharing that widely", () => {
    expect(selectableVisibilities({ ...EVERYTHING, everyone: false }, "private")).toEqual([
      "private",
      "team",
      "public",
    ]);
  });

  it("keeps the current visibility selectable even when it could not be chosen again", () => {
    const nothing = { publicLinks: false, everyone: false, team: false };
    expect(selectableVisibilities(nothing, "public")).toEqual(["private", "public"]);
    expect(selectableVisibilities(nothing, "everyone")).toEqual(["private", "everyone"]);
  });
});

describe("artifactViewerHref", () => {
  it("links to the viewer page with the artifact id as an escaped query value", () => {
    expect(artifactViewerHref("a b&c")).toMatch(/\/artifact\?id=a%20b%26c$/);
  });
});
