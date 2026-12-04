import { describe, expect, it } from "vitest";
import { buildSandboxToolPayload, sandboxUsageSnippet } from "./sandboxToolPayload";

describe("buildSandboxToolPayload", () => {
  it("sends the provider, key, base and ordered fallbacks under litellm_params", () => {
    expect(
      buildSandboxToolPayload({
        sandbox_tool_name: " prod-sandbox ",
        sandbox_provider: "e2b",
        api_key: "key-value",
        api_base: "https://sandbox.internal",
        fallbacks: ["modal-backup", "boat-backup"],
        description: "primary",
      }),
    ).toEqual({
      sandbox_tool_name: "prod-sandbox",
      litellm_params: {
        sandbox_provider: "e2b",
        api_key: "key-value",
        api_base: "https://sandbox.internal",
        fallbacks: ["modal-backup", "boat-backup"],
      },
      sandbox_tool_info: { description: "primary" },
    });
  });

  it("omits an empty api key so an edit keeps the stored one", () => {
    const payload = buildSandboxToolPayload({ sandbox_tool_name: "a", sandbox_provider: "e2b", api_key: "" });
    expect(payload.litellm_params).toEqual({ sandbox_provider: "e2b", fallbacks: [] });
  });

  it("never lists a tool as its own fallback", () => {
    const payload = buildSandboxToolPayload({ sandbox_tool_name: "a", sandbox_provider: "e2b", fallbacks: ["a", "b"] });
    expect(payload.litellm_params.fallbacks).toEqual(["b"]);
  });
});

describe("sandboxUsageSnippet", () => {
  it("targets the gateway's sandbox routes with the chosen tool", () => {
    const snippet = sandboxUsageSnippet("https://gateway.example", "prod-sandbox");
    expect(snippet).toContain("https://gateway.example/v1/sandboxes \\");
    expect(snippet).toContain('{"sandbox_tool_name": "prod-sandbox"}');
    expect(snippet).toContain("curl -X DELETE https://gateway.example/v1/sandboxes/$SANDBOX_ID");
  });
});
