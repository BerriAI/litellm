import { describe, expect, it } from "vitest";
import { MAX_GUARDRAIL_TEST_IMAGE_BYTES, guardrailTestImageProblem } from "./guardrailTestImage";

describe("guardrailTestImageProblem", () => {
  it.each([
    ["image/png", 1],
    ["image/jpeg", MAX_GUARDRAIL_TEST_IMAGE_BYTES],
  ])("accepts a %s file of %d bytes", (type, size) => {
    expect(guardrailTestImageProblem({ type, size })).toBeNull();
  });

  it.each(["image/webp", "image/gif", "application/pdf", ""])("refuses the type %j", (type) => {
    expect(guardrailTestImageProblem({ type, size: 1 })).toBe("unsupportedType");
  });

  it("refuses a PNG one byte over the limit", () => {
    expect(guardrailTestImageProblem({ type: "image/png", size: MAX_GUARDRAIL_TEST_IMAGE_BYTES + 1 })).toBe("tooLarge");
  });
});
