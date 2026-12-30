import { describe, expect, it } from "vitest";
import { mapControlPlaneLoginInput } from "./mapper";
import { controlPlaneLoginSchema, defaultControlPlaneLoginValues } from "./schema";

describe("controlPlaneLoginSchema", () => {
  it("starts with empty username and password defaults", () => {
    expect(defaultControlPlaneLoginValues).toEqual({
      username: "",
      password: "",
    });
  });

  it("preserves credentials verbatim", () => {
    expect(controlPlaneLoginSchema.parse({ username: " admin ", password: " secret " })).toEqual({
      username: " admin ",
      password: " secret ",
    });
  });
});

describe("mapControlPlaneLoginInput", () => {
  it("forwards username and password without trimming", () => {
    expect(mapControlPlaneLoginInput({ username: " admin ", password: " secret " })).toEqual({
      username: " admin ",
      password: " secret ",
    });
  });
});
