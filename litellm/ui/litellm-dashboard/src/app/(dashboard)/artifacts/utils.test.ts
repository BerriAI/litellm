import { describe, expect, it } from "vitest";

import { selectableVisibilities } from "./utils";

const EVERYTHING = { publicLinks: true, everyone: true, team: true };

describe("selectableVisibilities", () => {
  it("offers public only when the gateway allows public links", () => {
    expect(selectableVisibilities({ ...EVERYTHING, publicLinks: false }, "private")).toEqual([
      "private",
      "team",
      "org",
    ]);
    expect(selectableVisibilities(EVERYTHING, "private")).toEqual(["private", "team", "org", "public"]);
  });

  it("offers team only for an artifact that has a team", () => {
    expect(selectableVisibilities({ ...EVERYTHING, team: false }, "private")).toEqual(["private", "org", "public"]);
  });

  it("offers everyone on the gateway only when the gateway allows this viewer to share that widely", () => {
    expect(selectableVisibilities({ ...EVERYTHING, everyone: false }, "private")).toEqual([
      "private",
      "team",
      "public",
    ]);
  });

  it("keeps the current visibility selectable even when it could not be chosen again", () => {
    expect(selectableVisibilities({ publicLinks: false, everyone: false, team: false }, "public")).toEqual([
      "private",
      "public",
    ]);
    expect(selectableVisibilities({ publicLinks: false, everyone: false, team: false }, "org")).toEqual([
      "private",
      "org",
    ]);
  });
});
