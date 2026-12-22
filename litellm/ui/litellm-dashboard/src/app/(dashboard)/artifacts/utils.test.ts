import { describe, expect, it } from "vitest";

import { allowsNewInvites, artifactViewerHref, selectableVisibilities } from "./utils";

const EVERYTHING = { publicLinks: true, everyone: true, team: true };

describe("allowsNewInvites", () => {
  it.each([
    ["none", false],
    ["users", true],
    ["public", true],
    [null, true],
    [undefined, true],
  ] as const)("under a limit of %s", (maxAudience, allowed) => {
    expect(allowsNewInvites(maxAudience)).toBe(allowed);
  });
});

describe("selectableVisibilities", () => {
  it("offers the organization only for an artifact that belongs to one", () => {
    expect(selectableVisibilities({ ...EVERYTHING, org: true }, "private")).toEqual([
      "private",
      "team",
      "org",
      "everyone",
      "public",
    ]);
    expect(selectableVisibilities(EVERYTHING, "private")).not.toContain("org");
  });

  it.each([
    ["none", ["private"]],
    ["users", ["private"]],
    ["team", ["private", "team"]],
    ["org", ["private", "team", "org"]],
    ["everyone", ["private", "team", "org", "everyone"]],
    ["public", ["private", "team", "org", "everyone", "public"]],
  ] as const)("offers nothing wider than an admin's limit of %s", (maxAudience, offered) => {
    expect(selectableVisibilities({ ...EVERYTHING, org: true, maxAudience }, "private")).toEqual(offered);
  });

  it("treats no limit as every audience the gateway allows", () => {
    expect(selectableVisibilities({ ...EVERYTHING, org: true, maxAudience: null }, "private")).toEqual([
      "private",
      "team",
      "org",
      "everyone",
      "public",
    ]);
  });

  it("keeps the current audience selectable when a later limit no longer allows it", () => {
    expect(selectableVisibilities({ ...EVERYTHING, maxAudience: "users" }, "everyone")).toEqual([
      "private",
      "everyone",
    ]);
  });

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
