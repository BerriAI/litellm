export interface SandboxToolFormValues {
  sandbox_tool_name: string;
  sandbox_provider: string;
  api_key?: string | null;
  api_base?: string | null;
  fallbacks?: string[];
  description?: string | null;
}

export interface SandboxToolLiteLLMParams {
  sandbox_provider: string;
  api_key?: string | null;
  api_base?: string | null;
  fallbacks?: string[];
}

export interface SandboxTool {
  sandbox_tool_id?: string;
  sandbox_tool_name: string;
  litellm_params: SandboxToolLiteLLMParams;
  sandbox_tool_info?: { description?: string | null } | null;
  created_at?: string;
  updated_at?: string;
  is_from_config?: boolean;
}

export interface AvailableSandboxProvider {
  provider_name: string;
  ui_friendly_name: string;
}

export const buildSandboxToolLiteLLMParams = (values: SandboxToolFormValues): SandboxToolLiteLLMParams => ({
  sandbox_provider: values.sandbox_provider,
  ...(values.api_key ? { api_key: values.api_key } : {}),
  ...(values.api_base ? { api_base: values.api_base } : {}),
  fallbacks: (values.fallbacks ?? []).filter((name) => name !== values.sandbox_tool_name),
});

export const buildSandboxToolPayload = (values: SandboxToolFormValues): SandboxTool => ({
  sandbox_tool_name: values.sandbox_tool_name.trim(),
  litellm_params: buildSandboxToolLiteLLMParams(values),
  sandbox_tool_info: values.description ? { description: values.description } : {},
});

export const sandboxUsageSnippet = (baseUrl: string, sandboxToolName: string): string =>
  [
    `# 1. Create a sandbox (falls back to the next provider if this one fails)`,
    `curl -X POST ${baseUrl}/v1/sandboxes \\`,
    `  -H "Authorization: Bearer $LITELLM_KEY" -H "Content-Type: application/json" \\`,
    `  -d '{"sandbox_tool_name": "${sandboxToolName}"}'`,
    ``,
    `# 2. Run code in it, using the "id" from step 1`,
    `curl -X POST ${baseUrl}/v1/sandboxes/$SANDBOX_ID/run \\`,
    `  -H "Authorization: Bearer $LITELLM_KEY" -H "Content-Type: application/json" \\`,
    `  -d '{"code": "print(sum(range(10)))"}'`,
    ``,
    `# 3. Delete it. The final cost is added to the key's spend`,
    `curl -X DELETE ${baseUrl}/v1/sandboxes/$SANDBOX_ID \\`,
    `  -H "Authorization: Bearer $LITELLM_KEY"`,
  ].join("\n");
