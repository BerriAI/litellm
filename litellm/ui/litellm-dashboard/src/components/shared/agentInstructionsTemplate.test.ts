import { describe, expect, it } from "vitest";
import {
  DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE,
  hasCustomAgentInstructionsTemplate,
  insertTemplateVariable,
  isDefaultAgentInstructionsTemplate,
  renderAgentInstructions,
} from "./agentInstructionsTemplate";

describe("agentInstructionsTemplate", () => {
  it("falls back to the built-in template when custom template is null, undefined, or whitespace", () => {
    const expected = renderAgentInstructions("https://gw.example.com/", "<test-key>");
    expect(renderAgentInstructions("https://gw.example.com/", "<test-key>", null)).toBe(expected);
    expect(renderAgentInstructions("https://gw.example.com/", "<test-key>", undefined)).toBe(expected);
    expect(renderAgentInstructions("https://gw.example.com/", "<test-key>", "   \n\t ")).toBe(expected);
  });

  it("interpolates gateway_url without trailing slashes and virtual_key in a custom template", () => {
    const custom = [
      "Use Mistral Vibe.",
      "export MISTRAL_BASE_URL={{gateway_url}}",
      "export MISTRAL_API_KEY={{virtual_key}}",
      "Docs: {{gateway_url}}/docs",
    ].join("\n");

    expect(renderAgentInstructions("https://gw.example.com///", "<test-key>", custom)).toBe(
      [
        "Use Mistral Vibe.",
        "export MISTRAL_BASE_URL=https://gw.example.com",
        "export MISTRAL_API_KEY=<test-key>",
        "Docs: https://gw.example.com/docs",
      ].join("\n"),
    );
  });

  it("does not double-interpolate placeholders or interpret regex replacement tokens", () => {
    const custom = "URL={{gateway_url}} KEY={{virtual_key}}";
    expect(renderAgentInstructions("https://gw.example.com/{{virtual_key}}", "val-$&-$$-$1", custom)).toBe(
      "URL=https://gw.example.com/{{virtual_key}} KEY=val-$&-$$-$1",
    );
  });

  it("identifies custom vs default templates", () => {
    expect(hasCustomAgentInstructionsTemplate(null)).toBe(false);
    expect(hasCustomAgentInstructionsTemplate("   ")).toBe(false);
    expect(hasCustomAgentInstructionsTemplate("Custom text")).toBe(true);

    expect(isDefaultAgentInstructionsTemplate("")).toBe(true);
    expect(isDefaultAgentInstructionsTemplate("  \n ")).toBe(true);
    expect(isDefaultAgentInstructionsTemplate(DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE)).toBe(true);
    expect(isDefaultAgentInstructionsTemplate("Custom text")).toBe(false);
  });

  it("inserts a template variable at the cursor, replacing any selected range", () => {
    expect(insertTemplateVariable("URL: \nKey: ", "{{gateway_url}}", 5, 5)).toEqual({
      nextValue: "URL: {{gateway_url}}\nKey: ",
      cursorPosition: 20,
    });

    expect(insertTemplateVariable("URL: PLACEHOLDER", "{{gateway_url}}", 5, 16)).toEqual({
      nextValue: "URL: {{gateway_url}}",
      cursorPosition: 20,
    });

    expect(insertTemplateVariable("Key: ", "{{virtual_key}}", null, null)).toEqual({
      nextValue: "Key: {{virtual_key}}",
      cursorPosition: 20,
    });
  });
});
