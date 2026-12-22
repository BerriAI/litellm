import { describe, expect, it } from "vitest";
import { resolveLensView } from "./lensView";

describe("resolveLensView", () => {
  it("opens Spend Insights by default", () => {
    expect(resolveLensView(null, null)).toBe("insights");
  });

  it("keeps Lens workspace deep links on Traces", () => {
    expect(resolveLensView(null, "traces")).toBe("traces");
  });

  it("lets an explicit choice win over workspace params", () => {
    expect(resolveLensView("insights", "traces")).toBe("insights");
    expect(resolveLensView("traces", null)).toBe("traces");
  });
});
