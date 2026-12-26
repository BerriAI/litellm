import { describe, expect, it } from "vitest";
import { toSkillRefreshPayload } from "./mapper";

describe("skill refresh payload", () => {
  it("sends the trimmed ref and token with the version the user was looking at", () => {
    expect(toSkillRefreshPayload({ ref: "  main ", accessToken: " typed-token " }, "2026-01-02T03:04:05Z")).toEqual({
      ref: "main",
      access_token: "typed-token",
      expected_updated_at: "2026-01-02T03:04:05Z",
    });
  });

  it.each([undefined, null, ""])("leaves out blank fields and an unknown version (%s)", (updatedAt) => {
    expect(toSkillRefreshPayload({ ref: "  ", accessToken: "" }, updatedAt)).toEqual({});
  });
});
