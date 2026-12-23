import { describe, expect, it } from "vitest";
import { mapControlPlaneRoleInput } from "./mapper";
import { defaultRoleFormValues } from "./schema";

describe("mapControlPlaneRoleInput", () => {
  it("splits comma-separated scopes and inherits while dropping blanks", () => {
    const values = {
      ...defaultRoleFormValues(),
      scopes: " proxy:read , , dataplanes:read ",
      inherits: " viewer, ,operator ",
    };
    const expected = {
      scopes: ["proxy:read", "dataplanes:read"],
      inherits: ["viewer", "operator"],
    };

    expect(mapControlPlaneRoleInput(values)).toEqual(expected);
  });
});

describe("defaultRoleFormValues", () => {
  it("clears direct scopes default when the role inherits from other roles", () => {
    const expected = {
      id: "operator",
      scopes: "",
      inherits: "viewer",
      confirmReplace: false,
    };

    expect(defaultRoleFormValues({ scopes: ["proxy:read", "proxy:write"], inherits: ["viewer"] }, "operator")).toEqual(
      expected,
    );
  });

  it("populates direct scopes when the role has no inherited roles", () => {
    const expected = {
      id: "viewer",
      scopes: "proxy:read, proxy:write",
      inherits: "",
      confirmReplace: false,
    };

    expect(defaultRoleFormValues({ scopes: ["proxy:read", "proxy:write"], inherits: [] }, "viewer")).toEqual(expected);
  });
});
