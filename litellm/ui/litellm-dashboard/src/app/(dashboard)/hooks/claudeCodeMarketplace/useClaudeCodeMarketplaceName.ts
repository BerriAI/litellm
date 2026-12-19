import { $api } from "@/lib/http/api";

export const DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME = "litellm";

export const useClaudeCodeMarketplaceName = (): string =>
  $api.useQuery("get", "/.well-known/litellm-ui-config").data?.claude_code_marketplace_name ??
  DEFAULT_CLAUDE_CODE_MARKETPLACE_NAME;
