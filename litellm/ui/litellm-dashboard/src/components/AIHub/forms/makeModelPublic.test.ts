import { describe, expect, it } from "vitest";
import { toModelPublicationRequest } from "./makeModelPublicMapper";
import { makeModelPublicSchema } from "./makeModelPublicSchema";

describe("Model publication", () => {
  it("keeps the selected identifiers in selection order in the request", () => {
    const modelGroups = ["model-z", "model-a"];
    expect(toModelPublicationRequest(makeModelPublicSchema.parse({ modelGroups }))).toEqual({
      model_groups: modelGroups,
    });
  });

  it("sends an empty list when nothing is selected", () => {
    expect(toModelPublicationRequest(makeModelPublicSchema.parse({ modelGroups: [] }))).toEqual({ model_groups: [] });
  });

  it("rejects a missing selection", () => {
    expect(makeModelPublicSchema.safeParse({}).success).toBe(false);
  });
});
