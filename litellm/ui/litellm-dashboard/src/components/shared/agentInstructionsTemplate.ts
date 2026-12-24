export const AGENT_INSTRUCTIONS_MAX_LENGTH = 4000;

export const AGENT_INSTRUCTIONS_VARIABLES = ["{{gateway_url}}", "{{virtual_key}}"] as const;

export const PREVIEW_VIRTUAL_KEY_PLACEHOLDER = "<virtual-key-preview>";

export const DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE = [
  "Use this LiteLLM AI gateway for model inference.",
  "",
  "Gateway URL: {{gateway_url}}",
  "Virtual Key: {{virtual_key}}",
  "",
  "LiteLLM is a gateway that exposes OpenAI and Anthropic compatible APIs. Send the Virtual Key as a Bearer token (Authorization: Bearer {{virtual_key}}) to:",
  "- POST {{gateway_url}}/v1/chat/completions (OpenAI Chat Completions)",
  "- POST {{gateway_url}}/v1/responses (OpenAI Responses)",
  "- POST {{gateway_url}}/v1/messages (Anthropic Messages)",
  "- GET {{gateway_url}}/v1/models (models this key can use)",
  "",
  "To run Claude Code through this gateway, set ANTHROPIC_BASE_URL={{gateway_url}} and ANTHROPIC_AUTH_TOKEN={{virtual_key}}.",
  "To run Codex through this gateway, set OPENAI_BASE_URL={{gateway_url}}/v1 and OPENAI_API_KEY={{virtual_key}}.",
  "",
  "Docs for everything else LiteLLM supports: https://docs.litellm.ai/docs/",
].join("\n");

const TEMPLATE_VARIABLE_PATTERN = /\{\{(gateway_url|virtual_key)\}\}/g;

export function hasCustomAgentInstructionsTemplate(template: string | null | undefined): template is string {
  return typeof template === "string" && template.trim().length > 0;
}

export function isDefaultAgentInstructionsTemplate(draft: string): boolean {
  return draft.trim().length === 0 || draft === DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE;
}

export function renderAgentInstructions(baseUrl: string, apiKey: string, customTemplate?: string | null): string {
  const normalizedBaseUrl = baseUrl.replace(/\/+$/, "");
  const template = hasCustomAgentInstructionsTemplate(customTemplate)
    ? customTemplate
    : DEFAULT_AGENT_INSTRUCTIONS_TEMPLATE;

  return template.replace(TEMPLATE_VARIABLE_PATTERN, (_match, variable: string) =>
    variable === "gateway_url" ? normalizedBaseUrl : apiKey,
  );
}

export function insertTemplateVariable(
  template: string,
  variable: string,
  selectionStart: number | null,
  selectionEnd: number | null,
): { nextValue: string; cursorPosition: number } {
  const start = selectionStart ?? template.length;
  const end = selectionEnd ?? start;
  const nextValue = template.slice(0, start) + variable + template.slice(end);
  return {
    nextValue,
    cursorPosition: start + variable.length,
  };
}
