import { afterEach, describe, expect, it, vi } from "vitest";
import { readFileSync } from "fs";
import { resolve } from "path";
import {
  Providers,
  getPlaceholder,
  getProviderLogoAndName,
  getProviderModels,
  providerLogoMap,
  provider_map,
  resolveLitellmProviderSlug,
} from "./provider_info_helpers";

const PROVIDER_CREATE_FIELDS: { provider: string; provider_display_name: string; litellm_provider: string }[] =
  JSON.parse(
    readFileSync(resolve(__dirname, "../../../../proxy/public_endpoints/provider_create_fields.json"), "utf8"),
  );

const BUNDLED_MODEL_MAP: Record<string, { litellm_provider?: string }> = JSON.parse(
  readFileSync(resolve(__dirname, "../../../../../model_prices_and_context_window.json"), "utf8"),
);

describe("provider_info_helpers", () => {
  it("should identify the upstream LiteLLM Gateway consistently with provider metadata", () => {
    const metadata = PROVIDER_CREATE_FIELDS.find((provider) => provider.provider === "LITELLM_PROXY");
    expect(resolveLitellmProviderSlug("LITELLM_PROXY")).toBe(metadata?.litellm_provider);
    expect(Providers.LITELLM_PROXY).toBe(metadata?.provider_display_name);
    expect(getProviderLogoAndName("litellm_proxy")).toEqual({
      displayName: Providers.LITELLM_PROXY,
      logo: providerLogoMap[Providers.LITELLM_PROXY],
    });
    expect(providerLogoMap[Providers.LITELLM_PROXY]).toContain("litellm_monogram");
  });

  it("resolves Meta Model API separately from Meta Llama and isolates their bundled models", () => {
    expect(resolveLitellmProviderSlug("META")).toBe("meta");
    expect(getPlaceholder(Providers.META)).toBe("meta/muse-spark-1.1");
    expect(getProviderLogoAndName("meta").displayName).toBe("Meta Model API");
    const metaModels = Object.keys(BUNDLED_MODEL_MAP).filter(
      (key) => BUNDLED_MODEL_MAP[key]?.litellm_provider === "meta",
    );
    const llamaModels = Object.keys(BUNDLED_MODEL_MAP).filter(
      (key) => BUNDLED_MODEL_MAP[key]?.litellm_provider === "meta_llama",
    );
    expect(metaModels).toContain("meta/muse-spark-1.1");
    expect(llamaModels.length).toBeGreaterThan(0);
    expect(getProviderModels("META", BUNDLED_MODEL_MAP).sort()).toEqual(metaModels.sort());
    expect(getProviderModels("LLAMA", BUNDLED_MODEL_MAP).sort()).toEqual(llamaModels.sort());
  });

  it("keeps Perplexity Orchestrator models out of the Perplexity dropdown and lists them under their own provider", () => {
    const modelsOf = (provider: string) =>
      Object.keys(BUNDLED_MODEL_MAP).filter((key) => BUNDLED_MODEL_MAP[key]?.litellm_provider === provider);
    const orchestratorModels = modelsOf("perplexity_orchestrator");
    expect(orchestratorModels.length).toBeGreaterThan(0);
    expect(getProviderModels("Perplexity", BUNDLED_MODEL_MAP).sort()).toEqual(modelsOf("perplexity").sort());
    expect(getProviderModels("PERPLEXITY_ORCHESTRATOR", BUNDLED_MODEL_MAP).sort()).toEqual(orchestratorModels.sort());
  });

  it("lists Spark MaaS in Add Model with its logo and both X2.6 models", () => {
    const metadata = PROVIDER_CREATE_FIELDS.filter((entry) => entry.litellm_provider === "sparkmaas");
    expect(metadata).toMatchObject([
      {
        provider: "SparkMaaS",
        provider_display_name: "Spark MaaS",
        default_model_placeholder: getPlaceholder(Providers.SparkMaaS),
        credential_fields: [
          { key: "api_key", field_type: "password", required: true },
          { key: "api_base", field_type: "text", required: false, default_value: null },
        ],
      },
    ]);
    expect(getProviderLogoAndName("sparkmaas")).toEqual({
      displayName: "Spark MaaS",
      logo: providerLogoMap[Providers.SparkMaaS],
    });
    expect(providerLogoMap[Providers.SparkMaaS]).toContain("sparkmaas");
    expect(getProviderModels("SparkMaaS", BUNDLED_MODEL_MAP)).toEqual(
      expect.arrayContaining(["sparkmaas/spark-x2.6", "sparkmaas/spark-x2.6-4b"]),
    );
  });

  it("lists both CoreWeave routes and keeps their model prefixes separate", () => {
    const metadata = PROVIDER_CREATE_FIELDS.find((provider) => provider.provider === "COREWEAVE");
    expect(getProviderLogoAndName("coreweave").displayName).toBe(metadata?.provider_display_name);
    const legacy = PROVIDER_CREATE_FIELDS.find((provider) => provider.provider === "WANDB");
    expect(getProviderLogoAndName("wandb").displayName).toBe("CoreWeave (wandb)");
    expect(legacy?.provider_display_name).toBe(Providers.WANDB);
    expect(getPlaceholder("WANDB")).toBe(legacy?.default_model_placeholder);
    expect(getProviderModels("WANDB", BUNDLED_MODEL_MAP)).toContain(getPlaceholder("WANDB"));
    const placeholder = getPlaceholder("COREWEAVE");
    expect(getProviderModels("COREWEAVE", BUNDLED_MODEL_MAP)).toContain(placeholder);
    expect(getProviderModels("WANDB", BUNDLED_MODEL_MAP)).not.toContain(placeholder);
  });

  it("resolves BigModel metadata, name, logo and model placeholder", () => {
    const metadata = PROVIDER_CREATE_FIELDS.find((provider) => provider.provider === "BIGMODEL");
    expect(provider_map.BIGMODEL).toBe(metadata?.litellm_provider);
    expect(getProviderLogoAndName("bigmodel")).toEqual({
      displayName: "BigModel (Zhipu AI)",
      logo: providerLogoMap[Providers.BIGMODEL],
    });
    expect(getProviderLogoAndName("BIGMODEL")).toEqual(getProviderLogoAndName("bigmodel"));
    expect(providerLogoMap[Providers.BIGMODEL]).toContain("bigmodel");
    expect(getPlaceholder(Providers.BIGMODEL)).toMatch(/^bigmodel\//);
  });

  it("resolves ai& metadata, name, logo and model placeholder", () => {
    const metadata = PROVIDER_CREATE_FIELDS.find((provider) => provider.provider === "AIAND");
    expect(provider_map.AIAND).toBe(metadata?.litellm_provider);
    expect(getProviderLogoAndName("aiand")).toEqual({
      displayName: "ai&",
      logo: providerLogoMap[Providers.AIAND],
    });
    expect(getProviderLogoAndName("AIAND")).toEqual(getProviderLogoAndName("aiand"));
    expect(providerLogoMap[Providers.AIAND]).toContain("aiand");
    expect(getPlaceholder(Providers.AIAND)).toBe("aiand/openai/gpt-oss-120b");
  });

  it("resolves ResetData name, logo and model placeholder", () => {
    expect(provider_map.RESETDATA).toBe("resetdata");
    expect(getProviderLogoAndName("resetdata")).toEqual({
      displayName: "ResetData",
      logo: providerLogoMap[Providers.RESETDATA],
    });
    expect(getProviderLogoAndName("RESETDATA")).toEqual(getProviderLogoAndName("resetdata"));
    expect(providerLogoMap[Providers.RESETDATA]).toContain("resetdata");
    expect(getPlaceholder(Providers.RESETDATA)).toBe("resetdata/zai/glm-5.3");
  });

  it("maps Microsoft 365 Copilot to its chat model provider and placeholder", () => {
    expect(provider_map.MICROSOFT_365_COPILOT).toBe("microsoft_365_copilot");
    expect(getPlaceholder(Providers.MICROSOFT_365_COPILOT)).toBe("microsoft_365_copilot/chat");
  });

  it("shows the Microsoft 365 Copilot logo rather than the Azure one", () => {
    const { logo, displayName } = getProviderLogoAndName("microsoft_365_copilot");
    expect(displayName).toBe("Microsoft 365 Copilot");
    expect(logo).toContain("microsoft_365_copilot");
    expect(logo).not.toBe(providerLogoMap[Providers.Azure]);
  });

  describe("getProviderLogoAndName", () => {
    it("shows the Parallel AI logo for the parallel_ai slug", () => {
      const { logo, displayName } = getProviderLogoAndName("parallel_ai");
      expect(displayName).toBe(Providers.PARALLEL_AI);
      expect(logo).toContain("parallel_ai");
    });

    it("should return empty logo and dash display name when providerValue is empty", () => {
      const result = getProviderLogoAndName("");
      expect(result).toEqual({ logo: "", displayName: "-" });
    });

    it("should return empty logo and dash display name when providerValue is undefined", () => {
      const result = getProviderLogoAndName(undefined as any);
      expect(result).toEqual({ logo: "", displayName: "-" });
    });

    it("should handle gemini provider value case-insensitively", () => {
      const result = getProviderLogoAndName("gemini");
      expect(result.displayName).toBe(Providers.Google_AI_Studio);
      expect(result.logo).toBe(providerLogoMap[Providers.Google_AI_Studio]);
    });

    it("should handle GEMINI provider value in uppercase", () => {
      const result = getProviderLogoAndName("GEMINI");
      expect(result.displayName).toBe(Providers.Google_AI_Studio);
      expect(result.logo).toBe(providerLogoMap[Providers.Google_AI_Studio]);
    });

    it("should map openai provider value to OpenAI display name and logo", () => {
      const result = getProviderLogoAndName("openai");
      expect(result.displayName).toBe(Providers.OpenAI);
      expect(result.logo).toBe(providerLogoMap[Providers.OpenAI]);
    });

    it("should map anthropic provider value to Anthropic display name and logo", () => {
      const result = getProviderLogoAndName("anthropic");
      expect(result.displayName).toBe(Providers.Anthropic);
      expect(result.logo).toBe(providerLogoMap[Providers.Anthropic]);
    });

    it("should map azure provider value to Azure display name and logo", () => {
      const result = getProviderLogoAndName("azure");
      expect(result.displayName).toBe(Providers.Azure);
      expect(result.logo).toBe(providerLogoMap[Providers.Azure]);
    });

    it("should map bedrock provider value to Bedrock display name and logo", () => {
      const result = getProviderLogoAndName("bedrock");
      expect(result.displayName).toBe(Providers.Bedrock);
      expect(result.logo).toBe(providerLogoMap[Providers.Bedrock]);
    });

    it("should map groq provider value to Groq display name and logo", () => {
      const result = getProviderLogoAndName("groq");
      expect(result.displayName).toBe(Providers.Groq);
      expect(result.logo).toBe(providerLogoMap[Providers.Groq]);
    });

    it("should map scx-ai slug and SCX_AI enum key to the SCX.ai display name and logo", () => {
      const fromSlug = getProviderLogoAndName("scx-ai");
      expect(fromSlug.displayName).toBe(Providers.SCX_AI);
      expect(fromSlug.logo).toBe(providerLogoMap[Providers.SCX_AI]);
      expect(fromSlug.logo).toBeTruthy();

      const fromEnumKey = getProviderLogoAndName("SCX_AI");
      expect(fromEnumKey.displayName).toBe(Providers.SCX_AI);
      expect(fromEnumKey.logo).toBe(providerLogoMap[Providers.SCX_AI]);
    });

    it("should map bedrock_mantle slug to Bedrock Mantle display name and logo", () => {
      const result = getProviderLogoAndName("bedrock_mantle");
      expect(result.displayName).toBe(Providers.BedrockMantle);
      expect(result.logo).toBe(providerLogoMap[Providers.BedrockMantle]);
    });

    it("should map edenai slug and EDENAI enum key to the Eden AI display name and logo", () => {
      const fromSlug = getProviderLogoAndName("edenai");
      expect(fromSlug.displayName).toBe(Providers.EDENAI);
      expect(fromSlug.logo).toBe(providerLogoMap[Providers.EDENAI]);
      expect(fromSlug.logo).toBeTruthy();

      const fromEnumKey = getProviderLogoAndName("EDENAI");
      expect(fromEnumKey.displayName).toBe(Providers.EDENAI);
      expect(fromEnumKey.logo).toBe(providerLogoMap[Providers.EDENAI]);
    });

    it("should resolve the BedrockMantle enum key to the Bedrock Mantle logo", () => {
      // The Add Model dropdown passes the provider_map key ("BedrockMantle"),
      // not the slug ("bedrock_mantle"). Unlike "Bedrock", the key does not
      // lowercase-match its slug, so without the enum-key fallback this would
      // render a blank fallback logo for a Bedrock variant (LIT-3885).
      const result = getProviderLogoAndName("BedrockMantle");
      expect(result.displayName).toBe(Providers.BedrockMantle);
      expect(result.logo).toBe(providerLogoMap[Providers.BedrockMantle]);
    });

    it("should map the chatgpt slug and CHATGPT enum key to the ChatGPT Subscription name and OpenAI logo", () => {
      const fromSlug = getProviderLogoAndName("chatgpt");
      expect(fromSlug.displayName).toBe("ChatGPT Subscription");
      expect(fromSlug.logo).toContain("openai_small");

      const fromEnumKey = getProviderLogoAndName("CHATGPT");
      expect(fromEnumKey.displayName).toBe("ChatGPT Subscription");
      expect(fromEnumKey.logo).toContain("openai_small");
    });

    it("should handle provider values case-insensitively", () => {
      const result = getProviderLogoAndName("OPENAI");
      expect(result.displayName).toBe(Providers.OpenAI);
      expect(result.logo).toBe(providerLogoMap[Providers.OpenAI]);
    });

    it("should resolve the zai (Z.AI) provider value to the Z.AI display name", () => {
      // Regression test for https://github.com/BerriAI/litellm/issues/25482 —
      // the backend already returns `zai` from /public/providers and the docs
      // have a dedicated page, but the UI dropdown was missing an entry, so
      // `getProviderLogoAndName("zai")` previously returned the raw value as
      // the display name (no mapping).
      const result = getProviderLogoAndName("zai");
      expect(result.displayName).toBe(Providers.ZAI);
    });

    it("should give hosted_vllm and vllm distinct display names", () => {
      const hosted = getProviderLogoAndName("hosted_vllm");
      const local = getProviderLogoAndName("vllm");
      expect(hosted.displayName).toBe("Hosted vLLM");
      expect(local.displayName).toBe("Local vLLM");
      expect(hosted.displayName.toLowerCase()).not.toBe(local.displayName.toLowerCase());
      expect(hosted.logo).toBe(providerLogoMap[Providers.Hosted_Vllm]);
      expect(local.logo).toBe(providerLogoMap[Providers.VLLM]);
    });

    it("should resolve the nvidia_riva provider value to the Nvidia Riva display name and logo", () => {
      const result = getProviderLogoAndName("nvidia_riva");
      expect(result.displayName).toBe(Providers.NVIDIA_RIVA);
      expect(provider_map.NVIDIA_RIVA).toBe("nvidia_riva");
      expect(result.logo).toBe(providerLogoMap[Providers.NVIDIA_RIVA]);
      expect(result.logo).toBeTruthy();
    });

    it("should resolve the databricks slug and Databricks enum key to the Databricks display name", () => {
      expect(getProviderLogoAndName("databricks").displayName).toBe("Databricks");
      expect(getProviderLogoAndName("Databricks").displayName).toBe("Databricks");
      expect(getProviderLogoAndName("databricks").logo).toBe(providerLogoMap[Providers.Databricks]);
    });

    it("should resolve the qwen_ai_platform slug and Qwen_AI_Platform enum key to the Qianwen AI Platform display name", () => {
      expect(getProviderLogoAndName("qwen_ai_platform").displayName).toBe("Qianwen AI Platform");
      expect(getProviderLogoAndName("Qwen_AI_Platform").displayName).toBe("Qianwen AI Platform");
      expect(getProviderLogoAndName("qwencloud").displayName).toBe("QwenCloud");
      expect(getProviderLogoAndName("qwen_ai_platform").logo).toBe(providerLogoMap[Providers.Qwen_AI_Platform]);
    });

    it("should return provider value as display name when no mapping exists", () => {
      const unknownProvider = "unknown_provider";
      const result = getProviderLogoAndName(unknownProvider);
      expect(result.displayName).toBe(unknownProvider);
      expect(result.logo).toBe("");
    });

    it("should map provider_map values to valid display names", () => {
      const uniqueProviderValues = new Set(Object.values(provider_map));
      uniqueProviderValues.forEach((providerValue) => {
        if (providerValue.toLowerCase() !== "gemini") {
          const result = getProviderLogoAndName(providerValue);
          expect(result.displayName).not.toBe("-");
          expect(result.displayName).toBeTruthy();
        }
      });
    });
  });

  describe("provider logo bundled assets", () => {
    it("should map every provider to a bundled logo except the known logoless set, never a raw /ui/assets path", () => {
      const knownLogolessProviders = [
        Providers.AUTO_ROUTER,
        Providers.Bespoke,
        Providers.Bivia,
        Providers.BYTEZ,
        Providers.CLARIFAI,
        Providers.Cognition,
        Providers.COMPACTIFAI,
        Providers.CORALBRICKS,
        Providers.COREWEAVE,
        Providers.CYSUO,
        Providers.DATAROBOT,
        Providers.DOCKER_MODEL_RUNNER,
        Providers.DOTPROMPT,
        Providers.EMPIRIOLABS,
        Providers.EMPOWER,
        Providers.GALADRIEL,
        Providers.GradientAI,
        Providers.HEROKU,
        Providers.Laya,
        Providers.LEMONADE,
        Providers.LLAMAFILE,
        Providers.MARITALK,
        Providers.Nace,
        Providers.NLP_CLOUD,
        Providers.NSCALE,
        Providers.OVHCLOUD,
        Providers.PETALS,
        Providers.PG_VECTOR,
        Providers.PREDIBASE,
        Providers.Sail,
        Providers.StreamLake,
        Providers.WANDB,
        Providers.ZAI,
        Providers.ZeroGPU,
      ];
      const logolessProviders = Object.values(Providers).filter((provider) => !providerLogoMap[provider]);
      expect([...logolessProviders].sort()).toEqual([...knownLogolessProviders].sort());
      Object.values(providerLogoMap).forEach((logo) => {
        expect(logo?.startsWith("/ui/assets/")).toBe(false);
      });
    });

    it("should resolve a provider to its own bundled logo via getProviderLogoAndName", () => {
      const { logo } = getProviderLogoAndName("openai");
      expect(logo).toContain("openai_small");
    });

    it("should resolve the Tencent provider to its bundled logo", () => {
      const { logo } = getProviderLogoAndName("tencent");
      expect(logo).toContain("tencent");
    });

    it("should resolve the eevo slug and Eevo enum key to the Eevo name and bundled logo", () => {
      const fromSlug = getProviderLogoAndName("eevo");
      expect(fromSlug.displayName).toBe(Providers.Eevo);
      expect(fromSlug.logo).toContain("eevo");

      const fromEnumKey = getProviderLogoAndName("Eevo");
      expect(fromEnumKey.displayName).toBe(Providers.Eevo);
      expect(fromEnumKey.logo).toBe(fromSlug.logo);
    });

    it("should resolve the typesafe slug and TypeSafe enum key to the TypeSafe name and bundled logo", () => {
      const fromSlug = getProviderLogoAndName("typesafe");
      expect(fromSlug.displayName).toBe(Providers.TypeSafe);
      expect(fromSlug.logo).toContain("typesafe");

      const fromEnumKey = getProviderLogoAndName("TypeSafe");
      expect(fromEnumKey.displayName).toBe(Providers.TypeSafe);
      expect(fromEnumKey.logo).toBe(fromSlug.logo);
    });

    it("should resolve the strands_decider slug and StrandsDecider enum key to the Strands Decider name and bundled logo", () => {
      const fromSlug = getProviderLogoAndName("strands_decider");
      expect(fromSlug.displayName).toBe("Strands Decider");
      expect(fromSlug.logo).toContain("strands");

      const fromEnumKey = getProviderLogoAndName("StrandsDecider");
      expect(fromEnumKey.displayName).toBe(Providers.StrandsDecider);
      expect(fromEnumKey.logo).toBe(fromSlug.logo);
    });
  });

  describe("getPlaceholder", () => {
    it("should return aiml placeholder for AIML provider", () => {
      expect(getPlaceholder(Providers.AIML)).toBe("aiml/flux-pro/v1.1");
    });

    it("should return gemini-pro placeholder for Vertex_AI provider", () => {
      expect(getPlaceholder(Providers.Vertex_AI)).toBe("gemini-pro");
    });

    it("should return an scx-ai model placeholder for SCX_AI provider", () => {
      expect(getPlaceholder(Providers.SCX_AI)).toBe("scx-ai/GLM-5.2");
    });

    it("should return an edenai model placeholder for EDENAI provider", () => {
      expect(getPlaceholder(Providers.EDENAI)).toBe("edenai/openai/gpt-mini-latest");
    });

    it("should return claude-3-opus placeholder for Anthropic provider", () => {
      expect(getPlaceholder(Providers.Anthropic)).toBe("claude-3-opus");
    });

    it("should return claude-3-opus placeholder for Bedrock provider", () => {
      expect(getPlaceholder(Providers.Bedrock)).toBe("claude-3-opus");
    });

    it("should return sagemaker placeholder for SageMaker provider", () => {
      expect(getPlaceholder(Providers.SageMaker)).toBe("sagemaker/jumpstart-dft-meta-textgeneration-llama-2-7b");
    });

    it("should return gemini-pro placeholder for Google_AI_Studio provider", () => {
      expect(getPlaceholder(Providers.Google_AI_Studio)).toBe("gemini-pro");
    });

    it("should return azure_ai placeholder for Azure_AI_Studio provider", () => {
      expect(getPlaceholder(Providers.Azure_AI_Studio)).toBe("azure_ai/command-r-plus");
    });

    it("should return my-deployment placeholder for Azure provider", () => {
      expect(getPlaceholder(Providers.Azure)).toBe("my-deployment");
    });

    it("should return oci placeholder for Oracle provider", () => {
      expect(getPlaceholder(Providers.Oracle)).toBe("oci/xai.grok-4");
    });

    it("should return snowflake placeholder for Snowflake provider", () => {
      expect(getPlaceholder(Providers.Snowflake)).toBe("snowflake/mistral-7b");
    });

    it("should return voyage placeholder for Voyage provider", () => {
      expect(getPlaceholder(Providers.Voyage)).toBe("voyage/");
    });

    it("should return jina_ai placeholder for JinaAI provider", () => {
      expect(getPlaceholder(Providers.JinaAI)).toBe("jina_ai/");
    });

    it("should return volcengine placeholder for VolcEngine provider", () => {
      expect(getPlaceholder(Providers.VolcEngine)).toBe("volcengine/<any-model-on-volcengine>");
    });

    it("should return deepinfra placeholder for DeepInfra provider", () => {
      expect(getPlaceholder(Providers.DeepInfra)).toBe("deepinfra/<any-model-on-deepinfra>");
    });

    it("should return fal_ai placeholder for FalAI provider", () => {
      expect(getPlaceholder(Providers.FalAI)).toBe("fal_ai/fal-ai/flux-pro/v1.1-ultra");
    });

    it("should return runwayml placeholder for RunwayML provider", () => {
      expect(getPlaceholder(Providers.RunwayML)).toBe("runwayml/gen4_turbo");
    });

    it("should return watsonx placeholder for Watsonx provider", () => {
      expect(getPlaceholder(Providers.WATSONX)).toBe("watsonx/ibm/granite-3-3-8b-instruct");
    });

    it("should return zai/glm-4.5 placeholder for Z.AI provider", () => {
      expect(getPlaceholder(Providers.ZAI)).toBe("zai/glm-4.5");
    });

    it("should return the riva asr placeholder for NVIDIA_RIVA provider", () => {
      expect(getPlaceholder(Providers.NVIDIA_RIVA)).toBe("nvidia_riva/nvidia/parakeet-ctc-1_1b-asr");
    });

    it("should resolve enum keys from the provider dropdown, not just enum values", () => {
      expect(getPlaceholder("NVIDIA_RIVA")).toBe("nvidia_riva/nvidia/parakeet-ctc-1_1b-asr");
      expect(getPlaceholder("WATSONX")).toBe("watsonx/ibm/granite-3-3-8b-instruct");
    });

    it("should return cognition/swe-1.7 placeholder for Cognition provider", () => {
      expect(getPlaceholder(Providers.Cognition)).toBe("cognition/swe-1.7");
    });

    it("should return zerogpu/gpt-oss-120b placeholder for ZeroGPU provider", () => {
      expect(getPlaceholder("ZeroGPU")).toBe("zerogpu/gpt-oss-120b");
    });

    it("should return a chatgpt/ placeholder for the CHATGPT dropdown key", () => {
      expect(getPlaceholder("CHATGPT")).toBe("chatgpt/gpt-5.4");
    });

    it("should return a tencent/ placeholder for the Tencent provider", () => {
      expect(getPlaceholder(Providers.Tencent)).toBe("tencent/deepseek-v4-pro");
    });

    it("should return a coralbricks/ placeholder for the CoralBricks provider", () => {
      expect(getPlaceholder(Providers.CORALBRICKS)).toBe("coralbricks/glm-5.3-fast");
    });

    it("shows a Cysuo model example when the catalog is unavailable", () => {
      expect(getPlaceholder("CYSUO")).toBe("cysuo/deepseek-v4.1-flash-1017");
    });

    it("should return a perplexity_orchestrator/ placeholder for the Perplexity Orchestrator provider", () => {
      expect(getPlaceholder(Providers.PERPLEXITY_ORCHESTRATOR)).toBe(
        "perplexity_orchestrator/anthropic/claude-sonnet-5-5",
      );
    });

    it("should return decision model placeholders for the TypeSafe and StrandsDecider dropdown keys", () => {
      expect(getPlaceholder("TypeSafe")).toBe("typesafe/jev-latest");
      expect(getPlaceholder("StrandsDecider")).toBe("strands_decider/strands-decider-2B-hobson-v19");
    });

    it.each([
      [Providers.Laya, "laya/english"],
      [Providers.Bespoke, "bespoke/nimble"],
      [Providers.Eevo, "eevo/eevo-1"],
      [Providers.Bivia, "bivia/dec-1"],
    ])("should return the %s decisions model placeholder", (provider, placeholder) => {
      expect(getPlaceholder(provider)).toBe(placeholder);
    });

    it("should return default gpt-3.5-turbo placeholder for unknown provider", () => {
      expect(getPlaceholder("UnknownProvider" as any)).toBe("gpt-3.5-turbo");
    });

    it("should return default gpt-3.5-turbo placeholder for OpenAI provider", () => {
      expect(getPlaceholder(Providers.OpenAI)).toBe("gpt-3.5-turbo");
    });
  });

  describe("resolveLitellmProviderSlug", () => {
    it("should resolve every provider the backend serves to the slug that backend declares", () => {
      const misresolved = PROVIDER_CREATE_FIELDS.filter(
        (entry) => resolveLitellmProviderSlug(entry.provider) !== entry.litellm_provider,
      ).map(
        (entry) =>
          `${entry.provider} -> ${resolveLitellmProviderSlug(entry.provider)} (want ${entry.litellm_provider})`,
      );
      expect(misresolved).toEqual([]);
    });

    it("should resolve providers the backend spells in caps and provider_map spells in camel case", () => {
      expect(resolveLitellmProviderSlug("MINIMAX")).toBe("minimax");
      expect(resolveLitellmProviderSlug("CURSOR")).toBe("cursor");
      expect(resolveLitellmProviderSlug("RUNWAYML")).toBe("runwayml");
    });

    it("should resolve providers absent from provider_map to their lowercased value", () => {
      expect(resolveLitellmProviderSlug("MILVUS")).toBe("milvus");
      expect(resolveLitellmProviderSlug("LANGFUSE")).toBe("langfuse");
      expect(resolveLitellmProviderSlug("LITELLM_PROXY")).toBe("litellm_proxy");
    });

    it("should keep SAGEMAKER on the plain slug rather than the chat variant SageMaker maps to", () => {
      expect(resolveLitellmProviderSlug("SAGEMAKER")).toBe("sagemaker");
      expect(resolveLitellmProviderSlug("SageMaker")).toBe("sagemaker_chat");
    });

    it("should prefer an exact provider_map key over the lowercase fallback", () => {
      expect(resolveLitellmProviderSlug("Vertex_AI")).toBe("vertex_ai");
      expect(resolveLitellmProviderSlug("Google_AI_Studio")).toBe("gemini");
    });
  });

  describe("getProviderModels", () => {
    it("should return empty array when provider is not provided", () => {
      const modelMap = {};
      const result = getProviderModels(undefined as any, modelMap);
      expect(result).toEqual([]);
    });

    it("should return empty array when modelMap is not an object type", () => {
      const result = getProviderModels(Providers.OpenAI, "not-an-object" as any);
      expect(result).toEqual([]);
    });

    it("should return empty array when modelMap is undefined", () => {
      const result = getProviderModels(Providers.OpenAI, undefined as any);
      expect(result).toEqual([]);
    });

    it("should return empty array when modelMap is empty", () => {
      const modelMap = {};
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual([]);
    });

    it("should return models matching the provider from modelMap", () => {
      const modelMap = {
        "gpt-3.5-turbo": { litellm_provider: "openai" },
        "gpt-4": { litellm_provider: "openai" },
        "claude-3-opus": { litellm_provider: "anthropic" },
      };
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual(["gpt-3.5-turbo", "gpt-4"]);
    });

    it("should return StreamLake models and exclude models from other providers", () => {
      const modelMap = {
        "streamlake/GLM-5.3": { litellm_provider: "streamlake" },
        "streamlake/DeepSeek-V3": { litellm_provider: "streamlake" },
        "gpt-4o": { litellm_provider: "openai" },
      };
      const result = getProviderModels(Providers.StreamLake, modelMap);

      expect(provider_map.StreamLake).toBe("streamlake");
      expect(result).toEqual(["streamlake/GLM-5.3", "streamlake/DeepSeek-V3"]);
      expect(result).not.toContain("gpt-4o");
    });

    it("should return models whose litellm_provider is a prefix-anchored variant of the provider", () => {
      const modelMap = {
        "anthropic-text-model": { litellm_provider: "anthropic_text" },
        "claude-3-opus": { litellm_provider: "anthropic" },
      };
      const result = getProviderModels(Providers.Anthropic, modelMap);
      expect(result).toContain("anthropic-text-model");
      expect(result).toContain("claude-3-opus");
    });

    it("should not leak vertex_ai-anthropic_models into the Anthropic provider", () => {
      const modelMap = {
        "claude-3-opus": { litellm_provider: "anthropic" },
        "vertex_ai/claude-3-5-sonnet": { litellm_provider: "vertex_ai-anthropic_models" },
        "vertex_ai/claude-haiku-4-5": { litellm_provider: "vertex_ai-anthropic_models" },
      };
      const result = getProviderModels(Providers.Anthropic, modelMap);
      expect(result).toEqual(["claude-3-opus"]);
      expect(result).not.toContain("vertex_ai/claude-3-5-sonnet");
      expect(result).not.toContain("vertex_ai/claude-haiku-4-5");
    });

    it("should not leak vertex_ai-openai_models into the OpenAI provider", () => {
      const modelMap = {
        "gpt-4": { litellm_provider: "openai" },
        "vertex_ai/openai-something": { litellm_provider: "vertex_ai-openai_models" },
      };
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual(["gpt-4"]);
      expect(result).not.toContain("vertex_ai/openai-something");
    });

    // Note on the next three tests: in production, AddModelForm passes the
    // backend `provider` field (the provider_map *key*, e.g. "Vertex_AI",
    // "Bedrock", "FireworksAI") into getProviderModels, not the Providers
    // enum value. The `as Providers` cast in callers is misleading. We mirror
    // the production shape here by passing the key directly.
    it("should include all vertex_ai variants when called with 'Vertex_AI' provider key", () => {
      const modelMap = {
        "vertex_ai/gemini-pro": { litellm_provider: "vertex_ai" },
        "vertex_ai/claude-3-5-sonnet": { litellm_provider: "vertex_ai-anthropic_models" },
        "vertex_ai/text-bison": { litellm_provider: "vertex_ai-text-models" },
        "vertex_ai_beta/something": { litellm_provider: "vertex_ai_beta" },
        "anthropic-native": { litellm_provider: "anthropic" },
      };
      const result = getProviderModels("Vertex_AI" as Providers, modelMap);
      expect(result).toContain("vertex_ai/gemini-pro");
      expect(result).toContain("vertex_ai/claude-3-5-sonnet");
      expect(result).toContain("vertex_ai/text-bison");
      expect(result).toContain("vertex_ai_beta/something");
      expect(result).not.toContain("anthropic-native");
    });

    it("should list sail models when called with the 'Sail' provider key", () => {
      const modelMap = {
        "sail/openai/gpt-oss-120b": { litellm_provider: "sail" },
        "sagemaker-model": { litellm_provider: "sagemaker" },
      };
      expect(getProviderModels("Sail" as Providers, modelMap)).toEqual(["sail/openai/gpt-oss-120b"]);
    });

    it("lists Parallel decision models with their provider and model placeholder", () => {
      const modelMap = {
        "parallel_ai/decision": { litellm_provider: "parallel_ai", mode: "decisions" },
      };

      expect(getProviderModels("PARALLEL_AI", modelMap)).toEqual(["parallel_ai/decision"]);
      expect(getProviderLogoAndName("parallel_ai").displayName).toBe("Parallel AI");
      expect(getPlaceholder("PARALLEL_AI")).toBe("parallel_ai/decision");
    });

    it("lists Nace decision models and resolves the provider name and model placeholder", () => {
      const modelMap = {
        "nace/drex-latest": { litellm_provider: "nace", mode: "decisions" },
        "typesafe/jev-latest": { litellm_provider: "typesafe", mode: "decisions" },
      };
      expect(getProviderModels(Providers.Nace, modelMap)).toEqual(["nace/drex-latest"]);
      expect(getProviderLogoAndName("nace").displayName).toBe("Nace");
      expect(getPlaceholder("Nace")).toBe("nace/drex-latest");
    });

    it("should list only typesafe decision models for the 'TypeSafe' provider key, not the OpenRouter-hosted one", () => {
      const modelMap = {
        "typesafe/jev-latest": { litellm_provider: "typesafe", mode: "decisions" },
        "typesafe/jev-preview": { litellm_provider: "typesafe", mode: "decisions" },
        "openrouter/typesafe/jev-1.13": { litellm_provider: "openrouter", mode: "decisions" },
        "strands_decider/strands-decider-2B-hobson-v19": { litellm_provider: "strands_decider", mode: "decisions" },
      };
      expect(getProviderModels("TypeSafe" as Providers, modelMap)).toEqual([
        "typesafe/jev-latest",
        "typesafe/jev-preview",
      ]);
    });

    it("should list EmpirioLabs AI chat and decision models for the 'EMPIRIOLABS' provider key", () => {
      const modelMap = {
        "empiriolabs/aplomb-1": {
          litellm_provider: "empiriolabs",
          mode: "chat",
          supported_endpoints: ["/v1/chat/completions", "/v1/decisions"],
        },
        "empiriolabs/qwen3-7-plus": { litellm_provider: "empiriolabs", mode: "chat" },
        "typesafe/jev-latest": { litellm_provider: "typesafe", mode: "decisions" },
      };
      expect(getProviderModels("EMPIRIOLABS" as Providers, modelMap)).toEqual([
        "empiriolabs/aplomb-1",
        "empiriolabs/qwen3-7-plus",
      ]);
      expect(getProviderLogoAndName("empiriolabs").displayName).toBe("EmpirioLabs AI");
      expect(getPlaceholder("EMPIRIOLABS")).toBe("empiriolabs/aplomb-1");
    });

    it("should list only strands_decider models for the 'StrandsDecider' provider key", () => {
      const modelMap = {
        "strands_decider/strands-decider-2B-hobson-v19": { litellm_provider: "strands_decider", mode: "decisions" },
        "typesafe/jev-latest": { litellm_provider: "typesafe", mode: "decisions" },
        "openrouter/typesafe/jev-1.13": { litellm_provider: "openrouter", mode: "decisions" },
      };
      expect(getProviderModels("StrandsDecider" as Providers, modelMap)).toEqual([
        "strands_decider/strands-decider-2B-hobson-v19",
      ]);
    });

    it("should include bedrock converse but exclude standalone bedrock_mantle when called with 'Bedrock' provider key", () => {
      const modelMap = {
        "bedrock-base": { litellm_provider: "bedrock" },
        "bedrock-converse-model": { litellm_provider: "bedrock_converse" },
        "bedrock_mantle/openai.gpt-5.4": { litellm_provider: "bedrock_mantle" },
        "openai-model": { litellm_provider: "openai" },
      };
      const result = getProviderModels("Bedrock" as Providers, modelMap);
      expect(result).toContain("bedrock-base");
      expect(result).toContain("bedrock-converse-model");
      expect(result).not.toContain("bedrock_mantle/openai.gpt-5.4");
      expect(result).not.toContain("openai-model");
    });

    it("should return only bedrock_mantle models when called with 'BedrockMantle' provider key", () => {
      // Selecting "Amazon Bedrock Mantle" in the dropdown must populate the
      // model field with the Mantle models and exclude the regular Bedrock
      // ones, so onboarding a gpt-oss model is a one-click flow (LIT-3885).
      const modelMap = {
        "bedrock_mantle/openai.gpt-oss-120b": { litellm_provider: "bedrock_mantle" },
        "bedrock_mantle/openai.gpt-5.5": { litellm_provider: "bedrock_mantle" },
        "bedrock-base": { litellm_provider: "bedrock" },
        "bedrock-converse-model": { litellm_provider: "bedrock_converse" },
      };
      const result = getProviderModels("BedrockMantle" as Providers, modelMap);
      expect(result).toContain("bedrock_mantle/openai.gpt-oss-120b");
      expect(result).toContain("bedrock_mantle/openai.gpt-5.5");
      expect(result).not.toContain("bedrock-base");
      expect(result).not.toContain("bedrock-converse-model");
    });

    it("should keep Anthropic and Anthropic on Google Cloud models in separate lists", () => {
      const modelMap = {
        "claude-opus-5-5": { litellm_provider: "anthropic" },
        "anthropic_google_cloud/claude-opus-5-5": { litellm_provider: "anthropic_google_cloud" },
      };
      expect(getProviderModels("Anthropic" as Providers, modelMap)).toEqual(["claude-opus-5-5"]);
      expect(getProviderModels("ANTHROPIC_GOOGLE_CLOUD" as Providers, modelMap)).toEqual([
        "anthropic_google_cloud/claude-opus-5-5",
      ]);
    });

    it("should include fireworks_ai-embedding-models when called with 'FireworksAI' provider key", () => {
      const modelMap = {
        "fireworks-base": { litellm_provider: "fireworks_ai" },
        "fireworks-embed": { litellm_provider: "fireworks_ai-embedding-models" },
        "openai-model": { litellm_provider: "openai" },
      };
      const result = getProviderModels("FireworksAI" as Providers, modelMap);
      expect(result).toContain("fireworks-base");
      expect(result).toContain("fireworks-embed");
      expect(result).not.toContain("openai-model");
    });

    it("should filter out models with null values", () => {
      const modelMap = {
        "gpt-3.5-turbo": { litellm_provider: "openai" },
        "null-model": null,
        "gpt-4": { litellm_provider: "openai" },
      };
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual(["gpt-3.5-turbo", "gpt-4"]);
    });

    it("should filter out models without litellm_provider property", () => {
      const modelMap = {
        "gpt-3.5-turbo": { litellm_provider: "openai" },
        "no-provider-model": { someOtherProperty: "value" },
      };
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual(["gpt-3.5-turbo"]);
    });

    it("should include both cohere and cohere_chat models for Cohere provider", () => {
      const modelMap = {
        "cohere-model-1": { litellm_provider: "cohere" },
        "cohere-model-2": { litellm_provider: "cohere_chat" },
        "other-model": { litellm_provider: "openai" },
      };
      const result = getProviderModels(Providers.Cohere, modelMap);
      expect(result).toContain("cohere-model-1");
      expect(result).toContain("cohere-model-2");
      expect(result).not.toContain("other-model");
      expect(result.length).toBeGreaterThanOrEqual(2);
    });

    it("should include sagemaker_chat models for SageMaker provider", () => {
      const modelMap = {
        "sagemaker-model-1": { litellm_provider: "sagemaker_chat" },
        "sagemaker-model-2": { litellm_provider: "sagemaker" },
        "other-model": { litellm_provider: "openai" },
      };
      const result = getProviderModels(Providers.SageMaker, modelMap);
      expect(result).toContain("sagemaker-model-1");
      expect(result).not.toContain("other-model");
    });

    it("should handle modelMap with non-object values", () => {
      const modelMap = {
        "string-model": "not-an-object",
        "number-model": 123,
        "valid-model": { litellm_provider: "openai" },
      };
      const result = getProviderModels(Providers.OpenAI, modelMap);
      expect(result).toEqual(["valid-model"]);
    });

    it("should return empty array for provider with no matching models", () => {
      const modelMap = {
        "gpt-3.5-turbo": { litellm_provider: "openai" },
        "claude-3-opus": { litellm_provider: "anthropic" },
      };
      const result = getProviderModels(Providers.Bedrock, modelMap);
      expect(result).toEqual([]);
    });

    it("should populate models for a provider whose backend key is spelled differently from its provider_map key", () => {
      const modelMap = {
        "cursor/composer-1": { litellm_provider: "cursor" },
        "gpt-4": { litellm_provider: "openai" },
      };
      const result = getProviderModels("CURSOR" as Providers, modelMap);
      expect(result).toEqual(["cursor/composer-1"]);
    });

    it("should populate models for SAGEMAKER, whose key is absent from provider_map", () => {
      const modelMap = {
        "sagemaker-base": { litellm_provider: "sagemaker" },
        "gpt-4": { litellm_provider: "openai" },
      };
      expect(getProviderModels("SAGEMAKER" as Providers, modelMap)).toEqual(["sagemaker-base"]);
    });

    it("should populate MiniMax's bundled models from the real cost map", () => {
      const minimaxModels = Object.keys(BUNDLED_MODEL_MAP).filter(
        (key) => BUNDLED_MODEL_MAP[key]?.litellm_provider === "minimax",
      );
      expect(minimaxModels.length).toBeGreaterThan(0);

      const result = getProviderModels("MINIMAX" as Providers, BUNDLED_MODEL_MAP);

      expect([...result].sort()).toEqual([...minimaxModels].sort());
    });

    it("should handle multiple providers correctly", () => {
      const modelMap = {
        "gpt-3.5-turbo": { litellm_provider: "openai" },
        "claude-3-opus": { litellm_provider: "anthropic" },
        "groq-model": { litellm_provider: "groq" },
      };
      const openaiResult = getProviderModels(Providers.OpenAI, modelMap);
      const anthropicResult = getProviderModels(Providers.Anthropic, modelMap);
      const groqResult = getProviderModels(Providers.Groq, modelMap);

      expect(openaiResult).toEqual(["gpt-3.5-turbo"]);
      expect(anthropicResult).toEqual(["claude-3-opus"]);
      expect(groqResult).toContain("groq-model");
    });
  });
});

describe("getProviderLogoAndName under a custom server_root_path", () => {
  afterEach(() => {
    vi.resetModules();
    vi.doUnmock("@/lib/serverRootPath");
  });

  it("returns the bundled logo URL untouched under a sub-path mount", async () => {
    vi.resetModules();
    vi.doMock("@/lib/serverRootPath", () => ({ serverRootPath: "/litellm" }));
    const helpers = await import("./provider_info_helpers");
    const { logo } = helpers.getProviderLogoAndName("openai");
    expect(logo).toBe(helpers.providerLogoMap[helpers.Providers.OpenAI]);
    expect(logo.startsWith("/litellm")).toBe(false);
  });

  it("returns the bundled logo URL untouched at the root mount", async () => {
    vi.resetModules();
    vi.doMock("@/lib/serverRootPath", () => ({ serverRootPath: "/" }));
    const helpers = await import("./provider_info_helpers");
    expect(helpers.getProviderLogoAndName("openai").logo).toBe(helpers.providerLogoMap[helpers.Providers.OpenAI]);
  });
});
