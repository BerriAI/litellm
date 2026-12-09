import type { GuardrailCardInfo } from "./guardrail_garden_data";
import { providerIdToProviderKey } from "./guardrail_info_helpers";

export interface GuardrailPreset {
  provider: string;
  categoryName?: string;
  guardrailNameSuggestion: string;
  // A guardrail that both rewrites the request and repairs the response needs two
  // modes seeded, not one; the form already normalises either shape.
  mode: string | string[];
  defaultOn: boolean;
  decisionProvider?: string;
}

export const GUARDRAIL_PRESETS: Record<string, GuardrailPreset> = {
  // ── LiteLLM Content Filter: Content Categories ──
  cf_denied_financial: {
    provider: "LitellmContentFilter",
    categoryName: "denied_financial_advice",
    guardrailNameSuggestion: "Denied Financial Advice",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_denied_legal: {
    provider: "LitellmContentFilter",
    categoryName: "denied_legal_advice",
    guardrailNameSuggestion: "Denied Legal Advice",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_denied_medical: {
    provider: "LitellmContentFilter",
    categoryName: "denied_medical_advice",
    guardrailNameSuggestion: "Denied Medical Advice",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_denied_insults: {
    provider: "LitellmContentFilter",
    categoryName: "denied_insults",
    guardrailNameSuggestion: "Insults & Personal Attacks",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_harmful_violence: {
    provider: "LitellmContentFilter",
    categoryName: "harmful_violence",
    guardrailNameSuggestion: "Harmful Violence",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_harmful_self_harm: {
    provider: "LitellmContentFilter",
    categoryName: "harmful_self_harm",
    guardrailNameSuggestion: "Harmful Self-Harm",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_harmful_child_safety: {
    provider: "LitellmContentFilter",
    categoryName: "harmful_child_safety",
    guardrailNameSuggestion: "Harmful Child Safety",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_harmful_illegal_weapons: {
    provider: "LitellmContentFilter",
    categoryName: "harmful_illegal_weapons",
    guardrailNameSuggestion: "Harmful Illegal Weapons",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_bias_gender: {
    provider: "LitellmContentFilter",
    categoryName: "bias_gender",
    guardrailNameSuggestion: "Bias: Gender",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_bias_racial: {
    provider: "LitellmContentFilter",
    categoryName: "bias_racial",
    guardrailNameSuggestion: "Bias: Racial",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_bias_religious: {
    provider: "LitellmContentFilter",
    categoryName: "bias_religious",
    guardrailNameSuggestion: "Bias: Religious",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_bias_sexual_orientation: {
    provider: "LitellmContentFilter",
    categoryName: "bias_sexual_orientation",
    guardrailNameSuggestion: "Bias: Sexual Orientation",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_prompt_injection_jailbreak: {
    provider: "LitellmContentFilter",
    categoryName: "prompt_injection_jailbreak",
    guardrailNameSuggestion: "Prompt Injection: Jailbreak",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_prompt_injection_data_exfil: {
    provider: "LitellmContentFilter",
    categoryName: "prompt_injection_data_exfiltration",
    guardrailNameSuggestion: "Prompt Injection: Data Exfiltration",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_prompt_injection_sql: {
    provider: "LitellmContentFilter",
    categoryName: "prompt_injection_sql",
    guardrailNameSuggestion: "Prompt Injection: SQL",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_prompt_injection_malicious_code: {
    provider: "LitellmContentFilter",
    categoryName: "prompt_injection_malicious_code",
    guardrailNameSuggestion: "Prompt Injection: Malicious Code",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_prompt_injection_system_prompt: {
    provider: "LitellmContentFilter",
    categoryName: "prompt_injection_system_prompt",
    guardrailNameSuggestion: "Prompt Injection: System Prompt",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_toxic_abuse: {
    provider: "LitellmContentFilter",
    categoryName: "harm_toxic_abuse",
    guardrailNameSuggestion: "Toxic & Abusive Language",
    mode: "pre_call",
    defaultOn: false,
  },

  // ── LiteLLM Content Filter: Patterns & Keywords (no category) ──
  cf_patterns: {
    provider: "LitellmContentFilter",
    guardrailNameSuggestion: "Pattern Matching",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_keywords: {
    provider: "LitellmContentFilter",
    guardrailNameSuggestion: "Keyword Blocking",
    mode: "pre_call",
    defaultOn: false,
  },
  block_code_execution: {
    provider: "BlockCodeExecution",
    guardrailNameSuggestion: "Block Code Execution",
    mode: "pre_call",
    defaultOn: false,
  },
  cf_competitor_intent: {
    provider: "LitellmContentFilter",
    guardrailNameSuggestion: "Competitor Name Blocking",
    mode: "pre_call",
    defaultOn: false,
  },

  // ── Decision Models ──
  dm_typesafe_jev: {
    provider: "DecisionModel",
    guardrailNameSuggestion: "TypeSafe Jev",
    mode: "pre_call",
    defaultOn: false,
    decisionProvider: "typesafe",
  },
  dm_perplexity: {
    provider: "DecisionModel",
    guardrailNameSuggestion: "Perplexity Decision",
    mode: "pre_call",
    defaultOn: false,
    decisionProvider: "perplexity",
  },
  dm_microsoft: {
    provider: "DecisionModel",
    guardrailNameSuggestion: "Microsoft Decision Model",
    mode: "pre_call",
    defaultOn: false,
    decisionProvider: "azure_ai",
  },
  dm_openai: {
    provider: "DecisionModel",
    guardrailNameSuggestion: "OpenAI Decision Model",
    mode: "pre_call",
    defaultOn: false,
    decisionProvider: "openai",
  },
  dm_databricks: {
    provider: "DecisionModel",
    guardrailNameSuggestion: "Databricks Decision Model",
    mode: "pre_call",
    defaultOn: false,
    decisionProvider: "databricks",
  },

  // ── Partner Guardrails ──
  presidio: {
    provider: "PresidioPII",
    guardrailNameSuggestion: "Presidio PII",
    mode: "pre_call",
    defaultOn: false,
  },
  bedrock: {
    provider: "Bedrock",
    guardrailNameSuggestion: "Bedrock Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  lakera: {
    provider: "Lakera",
    guardrailNameSuggestion: "Lakera",
    mode: "pre_call",
    defaultOn: false,
  },
  openai_moderation: {
    provider: "OpenaiModeration",
    guardrailNameSuggestion: "OpenAI Moderation",
    mode: "pre_call",
    defaultOn: false,
  },
  google_model_armor: {
    provider: "ModelArmor",
    guardrailNameSuggestion: "Google Cloud Model Armor",
    mode: "pre_call",
    defaultOn: false,
  },
  guardrails_ai: {
    provider: "GuardrailsAi",
    guardrailNameSuggestion: "Guardrails AI",
    mode: "pre_call",
    defaultOn: false,
  },
  zscaler: {
    provider: "ZscalerAiGuard",
    guardrailNameSuggestion: "Zscaler AI Guard",
    mode: "pre_call",
    defaultOn: false,
  },
  panw: {
    provider: "PanwPrismaAirs",
    guardrailNameSuggestion: "PANW Prisma AIRS",
    mode: "pre_call",
    defaultOn: false,
  },
  cisco_ai_defense: {
    provider: "CiscoAiDefense",
    guardrailNameSuggestion: "Cisco AI Defense",
    mode: "pre_call",
    defaultOn: false,
  },
  noma: {
    provider: "Noma",
    guardrailNameSuggestion: "Noma Security",
    mode: "pre_call",
    defaultOn: false,
  },
  aporia: {
    provider: "Aporia",
    guardrailNameSuggestion: "Aporia AI",
    mode: "during_call",
    defaultOn: false,
  },
  aim: {
    provider: "Aim",
    guardrailNameSuggestion: "AIM Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  cato_networks: {
    provider: "CatoNetworks",
    guardrailNameSuggestion: "Cato Networks Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  prompt_security: {
    provider: "PromptSecurity",
    guardrailNameSuggestion: "Prompt Security",
    mode: "pre_call",
    defaultOn: false,
  },
  lasso: {
    provider: "Lasso",
    guardrailNameSuggestion: "Lasso Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  pangea: {
    provider: "Pangea",
    guardrailNameSuggestion: "Pangea Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  enkryptai: {
    provider: "Enkryptai",
    guardrailNameSuggestion: "EnkryptAI",
    mode: "pre_call",
    defaultOn: false,
  },
  javelin: {
    provider: "Javelin",
    guardrailNameSuggestion: "Javelin Guardrails",
    mode: "pre_call",
    defaultOn: false,
  },
  pillar: {
    provider: "Pillar",
    guardrailNameSuggestion: "Pillar Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  akto: {
    provider: "Akto",
    guardrailNameSuggestion: "Akto Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  promptguard: {
    provider: "Promptguard",
    guardrailNameSuggestion: "PromptGuard",
    mode: "pre_call",
    defaultOn: false,
  },
  xecguard: {
    provider: "Xecguard",
    guardrailNameSuggestion: "XecGuard",
    mode: "pre_call",
    defaultOn: false,
  },
  deepkeep: {
    provider: "Deepkeep",
    guardrailNameSuggestion: "DeepKeep AI Firewall",
    mode: "pre_call",
    defaultOn: false,
  },
  repelloai: {
    provider: "Repelloai",
    guardrailNameSuggestion: "RepelloAI Argus",
    mode: "pre_call",
    defaultOn: false,
  },
  straiker: {
    provider: "Straiker",
    guardrailNameSuggestion: "Straiker Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  alice: {
    provider: "Alice",
    guardrailNameSuggestion: "Alice",
    mode: "pre_call",
    defaultOn: false,
  },
  agent_365: {
    provider: "Agent365",
    guardrailNameSuggestion: "Microsoft Agent 365 Guardrail",
    mode: "pre_mcp_call",
    // MCP-only: default_on is the only activation path on the MCP hook
    defaultOn: true,
  },
  llm_shield_proxy: {
    provider: "LlmShieldProxy",
    guardrailNameSuggestion: "LLM Shield Proxy",
    // Both halves are required. With only pre_call the request is redacted and the
    // placeholders are handed straight back to the caller.
    mode: ["pre_call", "post_call"],
    defaultOn: false,
  },
  conduct: {
    provider: "Conduct",
    guardrailNameSuggestion: "Conduct Guard",
    mode: "pre_call",
    defaultOn: false,
  },
  wingback: {
    provider: "Wingback",
    guardrailNameSuggestion: "Wingback Runtime Security",
    mode: "pre_call",
    defaultOn: false,
  },
  airia: {
    provider: "Airia",
    guardrailNameSuggestion: "Airia Guardrail",
    // Airia checks prompts and responses; the docs example seeds both halves so a
    // response-side redaction is not silently left out.
    mode: ["pre_call", "post_call"],
    defaultOn: false,
  },
  collieai: {
    provider: "Collieai",
    guardrailNameSuggestion: "CollieAi",
    mode: ["pre_call", "post_call"],
    defaultOn: false,
  },
  reco: {
    provider: "Reco",
    guardrailNameSuggestion: "Reco Guardrail",
    mode: "pre_call",
    defaultOn: false,
  },
  crowdstrike_aidr: {
    provider: "CrowdstrikeAidr",
    guardrailNameSuggestion: "CrowdStrike AIDR Guardrail",
    mode: ["pre_call", "post_call"],
    defaultOn: false,
  },
};

export const getGuardrailPreset = (card: GuardrailCardInfo): GuardrailPreset | undefined => {
  if (Object.prototype.hasOwnProperty.call(GUARDRAIL_PRESETS, card.id)) {
    return GUARDRAIL_PRESETS[card.id];
  }
  const providerId = card.providerId ?? card.id;
  if (!providerId) {
    return undefined;
  }
  return {
    provider: card.providerKey ?? providerIdToProviderKey(providerId),
    guardrailNameSuggestion: card.name,
    mode: card.defaultMode ?? "pre_call",
    defaultOn: card.defaultOn ?? false,
  };
};
