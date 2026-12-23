import type { SearchSelectOption } from "@/components/shared/SearchSelect";
import { resolveLogoSrc } from "@/lib/assetPaths";
import a2aAgentLogo from "../../public/assets/logos/a2a_agent.png";
import ai21Logo from "../../public/assets/logos/ai21.svg";
import aiandLogo from "../../public/assets/logos/aiand.svg";
import aimlApiLogo from "../../public/assets/logos/aiml_api.svg";
import anthropicLogo from "../../public/assets/logos/anthropic.svg";
import assemblyaiSmallLogo from "../../public/assets/logos/assemblyai_small.png";
import basetenLogo from "../../public/assets/logos/baseten.svg";
import bedrockLogo from "../../public/assets/logos/bedrock.svg";
import bigmodelLogo from "../../public/assets/logos/bigmodel.png";
import cerebrasLogo from "../../public/assets/logos/cerebras.svg";
import cloudflareLogo from "../../public/assets/logos/cloudflare.svg";
import cohereLogo from "../../public/assets/logos/cohere.svg";
import cometapiLogo from "../../public/assets/logos/cometapi.svg";
import coreweaveLogo from "../../public/assets/logos/coreweave.png";
import cursorLogo from "../../public/assets/logos/cursor.svg";
import databricksLogo from "../../public/assets/logos/databricks.svg";
import deepgramLogo from "../../public/assets/logos/deepgram.png";
import deepinfraLogo from "../../public/assets/logos/deepinfra.png";
import opencodeLogo from "../../public/assets/moyai/logos/opencode.svg";
import deepseekLogo from "../../public/assets/logos/deepseek.svg";
import edenaiLogo from "../../public/assets/logos/edenai.svg";
import eevoLogo from "../../public/assets/logos/eevo.png";
import elevenlabsLogo from "../../public/assets/logos/elevenlabs.png";
import falAiLogo from "../../public/assets/logos/fal_ai.jpg";
import featherlessLogo from "../../public/assets/logos/featherless.svg";
import fireworksLogo from "../../public/assets/logos/fireworks.svg";
import friendliLogo from "../../public/assets/logos/friendli.svg";
import gigachatLogo from "../../public/assets/logos/gigachat.svg";
import githubCopilotLogo from "../../public/assets/logos/github_copilot.svg";
import googleLogo from "../../public/assets/logos/google.svg";
import groqLogo from "../../public/assets/logos/groq.svg";
import huggingfaceLogo from "../../public/assets/logos/huggingface.svg";
import hyperbolicLogo from "../../public/assets/logos/hyperbolic.svg";
import hostingerLogo from "../../public/assets/logos/hostinger.png";
import infinityLogo from "../../public/assets/logos/infinity.png";
import jinaLogo from "../../public/assets/logos/jina.png";
import lambdaLogo from "../../public/assets/logos/lambda.svg";
import litellmLogo from "../../public/assets/logos/litellm_monogram.svg";
import lmstudioLogo from "../../public/assets/logos/lmstudio.svg";
import metaLlamaLogo from "../../public/assets/logos/meta_llama.svg";
import microsoft365CopilotLogo from "../../public/assets/logos/microsoft_365_copilot.svg";
import microsoftAzureLogo from "../../public/assets/logos/microsoft_azure.svg";
import minimaxLogo from "../../public/assets/logos/minimax.svg";
import mistralLogo from "../../public/assets/logos/mistral.svg";
import moonshotLogo from "../../public/assets/logos/moonshot.svg";
import morphLogo from "../../public/assets/logos/morph.svg";
import nebiusLogo from "../../public/assets/logos/nebius.svg";
import novitaLogo from "../../public/assets/logos/novita.svg";
import nvidiaNimLogo from "../../public/assets/logos/nvidia_nim.svg";
import nvidiaTritonLogo from "../../public/assets/logos/nvidia_triton.png";
import ollamaLogo from "../../public/assets/logos/ollama.svg";
import openaiSmallLogo from "../../public/assets/logos/openai_small.svg";
import openrouterLogo from "../../public/assets/logos/openrouter.svg";
import oracleLogo from "../../public/assets/logos/oracle.svg";
import parallelAiLogo from "../../public/assets/logos/parallel_ai.png";
import perplexityAiLogo from "../../public/assets/logos/perplexity-ai.svg";
import qwenLogo from "../../public/assets/logos/qwen.png";
import recraftLogo from "../../public/assets/logos/recraft.svg";
import replicateLogo from "../../public/assets/logos/replicate.svg";
import resetdataLogo from "../../public/assets/logos/resetdata.svg";
import runwayLogo from "../../public/assets/logos/runway.png";
import sambanovaLogo from "../../public/assets/logos/sambanova.svg";
import sapLogo from "../../public/assets/logos/sap.png";
import scxAiLogo from "../../public/assets/logos/scx_ai.svg";
import snowflakeLogo from "../../public/assets/logos/snowflake.svg";
import sonioxLogo from "../../public/assets/logos/soniox.svg";
import strandsLogo from "../../public/assets/logos/strands.svg";
import tencentLogo from "../../public/assets/logos/tencent.svg";
import togetheraiLogo from "../../public/assets/logos/togetherai.svg";
import topazLogo from "../../public/assets/logos/topaz.svg";
import typesafeLogo from "../../public/assets/logos/typesafe.png";
import v0Logo from "../../public/assets/logos/v0.svg";
import vercelLogo from "../../public/assets/logos/vercel.svg";
import vllmLogo from "../../public/assets/logos/vllm.png";
import volcengineLogo from "../../public/assets/logos/volcengine.png";
import voyageLogo from "../../public/assets/logos/voyage.webp";
import watsonxLogo from "../../public/assets/logos/watsonx.svg";
import xaiLogo from "../../public/assets/logos/xai.svg";
import xinferenceLogo from "../../public/assets/logos/xinference.svg";

export enum Providers {
  A2A_Agent = "A2A Agent",
  AI21 = "Ai21",
  AI21_CHAT = "Ai21 Chat",
  AIAND = "ai&",
  AIML = "AI/ML API",
  AIOHTTP_OPENAI = "Aiohttp Openai",
  Anthropic = "Anthropic",
  ANTHROPIC_TEXT = "Anthropic Text",
  ANTHROPIC_GOOGLE_CLOUD = "Anthropic on Google Cloud",
  AssemblyAI = "AssemblyAI",
  AUTO_ROUTER = "Auto Router",
  Bedrock = "Amazon Bedrock",
  BedrockMantle = "Amazon Bedrock Mantle",
  SageMaker = "AWS SageMaker",
  Azure = "Azure",
  Azure_AI_Studio = "Azure AI Foundry (Studio)",
  Azure_Speech = "Azure AI Speech",
  AZURE_TEXT = "Azure Text",
  BASETEN = "Baseten",
  Bespoke = "Bespoke Nimble",
  Bivia = "Bivia (Articul8)",
  BYTEZ = "Bytez",
  Cerebras = "Cerebras",
  CHATGPT = "ChatGPT Subscription",
  CLARIFAI = "Clarifai",
  CLOUDFLARE = "Cloudflare",
  CODESTRAL = "Codestral",
  Cognition = "Cognition",
  Cohere = "Cohere",
  COHERE_CHAT = "Cohere Chat",
  COMETAPI = "Cometapi",
  COMPACTIFAI = "Compactifai",
  CORALBRICKS = "CoralBricks",
  COREWEAVE = "CoreWeave",
  Cursor = "Cursor",
  CYSUO = "Cysuo",
  Dashscope = "Dashscope",
  Databricks = "Databricks",
  DATAROBOT = "Datarobot",
  DeepInfra = "DeepInfra",
  Deepgram = "Deepgram",
  Deepseek = "Deepseek",
  DOCKER_MODEL_RUNNER = "Docker Model Runner",
  DOTPROMPT = "Dotprompt",
  EDENAI = "Eden AI",
  Eevo = "Eevo",
  ElevenLabs = "ElevenLabs",
  EMPIRIOLABS = "EmpirioLabs AI",
  EMPOWER = "Empower",
  FalAI = "Fal AI",
  FEATHERLESS_AI = "Featherless Ai",
  FireworksAI = "Fireworks AI",
  FRIENDLIAI = "Friendliai",
  GALADRIEL = "Galadriel",
  GIGACHAT = "GigaChat",
  GITHUB_COPILOT = "Github Copilot",
  Google_AI_Studio = "Google AI Studio",
  GradientAI = "GradientAI",
  Groq = "Groq",
  HEROKU = "Heroku",
  Hosted_Vllm = "Hosted vLLM",
  HUGGINGFACE = "Huggingface",
  HYPERBOLIC = "Hyperbolic",
  HOSTINGER_ROUTER = "Hostinger Router",
  Infinity = "Infinity",
  JinaAI = "Jina AI",
  OPENCODE = "OpenCode",
  OPENCODE_GO = "OpenCode Go",
  LAMBDA_AI = "Lambda Ai",
  Laya = "Laya",
  LEMONADE = "Lemonade",
  LITELLM_PROXY = "LiteLLM Gateway",
  LLAMAFILE = "Llamafile",
  LM_STUDIO = "Lm Studio",
  LLAMA = "Meta Llama",
  META = "Meta Model API",
  MARITALK = "Maritalk",
  MICROSOFT_365_COPILOT = "Microsoft 365 Copilot",
  MiniMax = "MiniMax",
  MistralAI = "Mistral AI",
  MOONSHOT = "Moonshot",
  MORPH = "Morph",
  NEBIUS = "Nebius",
  NLP_CLOUD = "Nlp Cloud",
  NOVITA = "Novita",
  NSCALE = "Nscale",
  NVIDIA_NIM = "Nvidia Nim",
  NVIDIA_RIVA = "Nvidia Riva",
  Ollama = "Ollama",
  OLLAMA_CHAT = "Ollama Chat",
  OOBABOOGA = "Oobabooga",
  OpenAI = "OpenAI",
  OPENAI_LIKE = "Openai Like",
  OpenAI_Compatible = "OpenAI-Compatible Chat Completions (Together AI, vLLM, etc.)",
  OpenAI_Text = "OpenAI Text Completion",
  OpenAI_Text_Compatible = "OpenAI-Compatible Completions (legacy /v1/completions)",
  Openrouter = "Openrouter",
  Oracle = "Oracle Cloud Infrastructure (OCI)",
  OVHCLOUD = "Ovhcloud",
  Perplexity = "Perplexity",
  PERPLEXITY_ORCHESTRATOR = "Perplexity Orchestrator",
  PETALS = "Petals",
  PG_VECTOR = "Pg Vector",
  PREDIBASE = "Predibase",
  Qwen_AI_Platform = "Qianwen AI Platform",
  QwenCloud = "QwenCloud",
  RECRAFT = "Recraft",
  REPLICATE = "Replicate",
  RESETDATA = "ResetData",
  RunwayML = "RunwayML",
  SAGEMAKER_LEGACY = "Sagemaker",
  Sail = "Sail",
  Sambanova = "Sambanova",
  SAP = "SAP Generative AI Hub",
  SCX_AI = "SCX.ai",
  Snowflake = "Snowflake",
  Soniox = "Soniox",
  StrandsDecider = "Strands Decider",
  StreamLake = "StreamLake",
  TEXT_COMPLETION_CODESTRAL = "Text-Completion-Codestral",
  Tencent = "Tencent",
  TogetherAI = "TogetherAI",
  TOPAZ = "Topaz",
  Triton = "Triton",
  TypeSafe = "TypeSafe",
  Nace = "Nace",
  PARALLEL_AI = "Parallel AI",
  V0 = "V0",
  VERCEL_AI_GATEWAY = "Vercel Ai Gateway",
  Vertex_AI = "Vertex AI (Anthropic, Gemini, etc.)",
  VERTEX_AI_BETA = "Vertex Ai Beta",
  VLLM = "Local vLLM",
  VolcEngine = "VolcEngine",
  Voyage = "VoyageAI by MongoDB",
  WANDB = "CoreWeave (wandb)",
  WATSONX = "Watsonx",
  WATSONX_TEXT = "Watsonx Text",
  xAI = "xAI",
  XINFERENCE = "Xinference",
  ZAI = "Z.AI (Zhipu AI)",
  BIGMODEL = "BigModel (Zhipu AI)",
  ZeroGPU = "ZeroGPU",
}

export const provider_map: Record<string, string> = {
  A2A_Agent: "a2a_agent",
  AI21: "ai21",
  AI21_CHAT: "ai21_chat",
  AIAND: "aiand",
  AIML: "aiml",
  AIOHTTP_OPENAI: "aiohttp_openai",
  Anthropic: "anthropic",
  ANTHROPIC_TEXT: "anthropic_text",
  ANTHROPIC_GOOGLE_CLOUD: "anthropic_google_cloud",
  AssemblyAI: "assemblyai",
  AUTO_ROUTER: "auto_router",
  Azure: "azure",
  Azure_AI_Studio: "azure_ai",
  Azure_Speech: "azure_speech",
  AZURE_TEXT: "azure_text",
  BASETEN: "baseten",
  Bedrock: "bedrock",
  BedrockMantle: "bedrock_mantle",
  Bespoke: "bespoke",
  Bivia: "bivia",
  BYTEZ: "bytez",
  Cerebras: "cerebras",
  CHATGPT: "chatgpt",
  CLARIFAI: "clarifai",
  CLOUDFLARE: "cloudflare",
  CODESTRAL: "codestral",
  Cognition: "cognition",
  Cohere: "cohere",
  COHERE_CHAT: "cohere_chat",
  COMETAPI: "cometapi",
  COMPACTIFAI: "compactifai",
  CORALBRICKS: "coralbricks",
  COREWEAVE: "coreweave",
  Cursor: "cursor",
  CYSUO: "cysuo",
  Dashscope: "dashscope",
  Databricks: "databricks",
  DATAROBOT: "datarobot",
  DeepInfra: "deepinfra",
  Deepgram: "deepgram",
  Deepseek: "deepseek",
  DOCKER_MODEL_RUNNER: "docker_model_runner",
  DOTPROMPT: "dotprompt",
  EDENAI: "edenai",
  Eevo: "eevo",
  ElevenLabs: "elevenlabs",
  EMPIRIOLABS: "empiriolabs",
  EMPOWER: "empower",
  FalAI: "fal_ai",
  FEATHERLESS_AI: "featherless_ai",
  FireworksAI: "fireworks_ai",
  FRIENDLIAI: "friendliai",
  GALADRIEL: "galadriel",
  GIGACHAT: "gigachat",
  GITHUB_COPILOT: "github_copilot",
  Google_AI_Studio: "gemini",
  GradientAI: "gradient_ai",
  Groq: "groq",
  HEROKU: "heroku",
  Hosted_Vllm: "hosted_vllm",
  HUGGINGFACE: "huggingface",
  HYPERBOLIC: "hyperbolic",
  HOSTINGER_ROUTER: "hostinger_router",
  Infinity: "infinity",
  JinaAI: "jina_ai",
  OPENCODE: "opencode",
  OPENCODE_GO: "opencode_go",
  LAMBDA_AI: "lambda_ai",
  Laya: "laya",
  LEMONADE: "lemonade",
  LITELLM_PROXY: "litellm_proxy",
  LLAMAFILE: "llamafile",
  LLAMA: "meta_llama",
  META: "meta",
  LM_STUDIO: "lm_studio",
  MICROSOFT_365_COPILOT: "microsoft_365_copilot",
  MARITALK: "maritalk",
  MiniMax: "minimax",
  MistralAI: "mistral",
  MOONSHOT: "moonshot",
  MORPH: "morph",
  NEBIUS: "nebius",
  NLP_CLOUD: "nlp_cloud",
  NOVITA: "novita",
  NSCALE: "nscale",
  NVIDIA_NIM: "nvidia_nim",
  NVIDIA_RIVA: "nvidia_riva",
  Ollama: "ollama",
  OLLAMA_CHAT: "ollama_chat",
  OOBABOOGA: "oobabooga",
  OpenAI: "openai",
  OPENAI_LIKE: "openai_like",
  OpenAI_Compatible: "openai",
  OpenAI_Text: "text-completion-openai",
  OpenAI_Text_Compatible: "text-completion-openai",
  Openrouter: "openrouter",
  Oracle: "oci",
  OVHCLOUD: "ovhcloud",
  Perplexity: "perplexity",
  PERPLEXITY_ORCHESTRATOR: "perplexity_orchestrator",
  PETALS: "petals",
  PG_VECTOR: "pg_vector",
  PREDIBASE: "predibase",
  Qwen_AI_Platform: "qwen_ai_platform",
  QwenCloud: "qwencloud",
  RECRAFT: "recraft",
  REPLICATE: "replicate",
  RESETDATA: "resetdata",
  RunwayML: "runwayml",
  SAGEMAKER_LEGACY: "sagemaker",
  SageMaker: "sagemaker_chat",
  Sail: "sail",
  Sambanova: "sambanova",
  SAP: "sap",
  SCX_AI: "scx-ai",
  Snowflake: "snowflake",
  Soniox: "soniox",
  StrandsDecider: "strands_decider",
  StreamLake: "streamlake",
  TEXT_COMPLETION_CODESTRAL: "text-completion-codestral",
  Tencent: "tencent",
  TogetherAI: "together_ai",
  TOPAZ: "topaz",
  Triton: "triton",
  TypeSafe: "typesafe",
  Nace: "nace",
  PARALLEL_AI: "parallel_ai",
  V0: "v0",
  VERCEL_AI_GATEWAY: "vercel_ai_gateway",
  Vertex_AI: "vertex_ai",
  VERTEX_AI_BETA: "vertex_ai_beta",
  VLLM: "vllm",
  VolcEngine: "volcengine",
  Voyage: "voyage",
  WANDB: "wandb",
  WATSONX: "watsonx",
  WATSONX_TEXT: "watsonx_text",
  xAI: "xai",
  XINFERENCE: "xinference",
  ZAI: "zai",
  BIGMODEL: "bigmodel",
  ZeroGPU: "zerogpu",
};

const standaloneSubproviderSlugs = new Set<string>([
  "anthropic_google_cloud",
  "bedrock_mantle",
  "meta_llama",
  "perplexity_orchestrator",
]);

export const resolveLitellmProviderSlug = (provider: string): string =>
  provider_map[provider] ?? provider.toLowerCase();

export const providerLogoMap: Partial<Record<Providers, string>> = {
  [Providers.BIGMODEL]: bigmodelLogo.src,
  [Providers.A2A_Agent]: a2aAgentLogo.src,
  [Providers.AI21]: ai21Logo.src,
  [Providers.AI21_CHAT]: ai21Logo.src,
  [Providers.AIAND]: aiandLogo.src,
  [Providers.AIML]: aimlApiLogo.src,
  [Providers.AIOHTTP_OPENAI]: openaiSmallLogo.src,
  [Providers.Anthropic]: anthropicLogo.src,
  [Providers.ANTHROPIC_TEXT]: anthropicLogo.src,
  [Providers.ANTHROPIC_GOOGLE_CLOUD]: anthropicLogo.src,
  [Providers.AssemblyAI]: assemblyaiSmallLogo.src,
  [Providers.Azure]: microsoftAzureLogo.src,
  [Providers.Azure_AI_Studio]: microsoftAzureLogo.src,
  [Providers.Azure_Speech]: microsoftAzureLogo.src,
  [Providers.AZURE_TEXT]: microsoftAzureLogo.src,
  [Providers.BASETEN]: basetenLogo.src,
  [Providers.Bedrock]: bedrockLogo.src,
  [Providers.BedrockMantle]: bedrockLogo.src,
  [Providers.SageMaker]: bedrockLogo.src,
  [Providers.Cerebras]: cerebrasLogo.src,
  [Providers.CHATGPT]: openaiSmallLogo.src,
  [Providers.CLOUDFLARE]: cloudflareLogo.src,
  [Providers.CODESTRAL]: mistralLogo.src,
  [Providers.Cohere]: cohereLogo.src,
  [Providers.COHERE_CHAT]: cohereLogo.src,
  [Providers.COMETAPI]: cometapiLogo.src,
  [Providers.COREWEAVE]: coreweaveLogo.src,
  [Providers.Cursor]: cursorLogo.src,
  [Providers.Databricks]: databricksLogo.src,
  [Providers.Dashscope]: qwenLogo.src,
  [Providers.Deepseek]: deepseekLogo.src,
  [Providers.Deepgram]: deepgramLogo.src,
  [Providers.DeepInfra]: deepinfraLogo.src,
  [Providers.EDENAI]: edenaiLogo.src,
  [Providers.Eevo]: eevoLogo.src,
  [Providers.ElevenLabs]: elevenlabsLogo.src,
  [Providers.FalAI]: falAiLogo.src,
  [Providers.FEATHERLESS_AI]: featherlessLogo.src,
  [Providers.FireworksAI]: fireworksLogo.src,
  [Providers.FRIENDLIAI]: friendliLogo.src,
  [Providers.GIGACHAT]: gigachatLogo.src,
  [Providers.GITHUB_COPILOT]: githubCopilotLogo.src,
  [Providers.Google_AI_Studio]: googleLogo.src,
  [Providers.Groq]: groqLogo.src,
  [Providers.Hosted_Vllm]: vllmLogo.src,
  [Providers.HUGGINGFACE]: huggingfaceLogo.src,
  [Providers.HYPERBOLIC]: hyperbolicLogo.src,
  [Providers.HOSTINGER_ROUTER]: hostingerLogo.src,
  [Providers.Infinity]: infinityLogo.src,
  [Providers.JinaAI]: jinaLogo.src,
  [Providers.OPENCODE]: opencodeLogo.src,
  [Providers.OPENCODE_GO]: opencodeLogo.src,
  [Providers.LAMBDA_AI]: lambdaLogo.src,
  [Providers.LITELLM_PROXY]: litellmLogo.src,
  [Providers.LM_STUDIO]: lmstudioLogo.src,
  [Providers.LLAMA]: metaLlamaLogo.src,
  [Providers.META]: metaLlamaLogo.src,
  [Providers.MiniMax]: minimaxLogo.src,
  [Providers.MICROSOFT_365_COPILOT]: microsoft365CopilotLogo.src,
  [Providers.MistralAI]: mistralLogo.src,
  [Providers.MOONSHOT]: moonshotLogo.src,
  [Providers.MORPH]: morphLogo.src,
  [Providers.NEBIUS]: nebiusLogo.src,
  [Providers.NOVITA]: novitaLogo.src,
  [Providers.NVIDIA_NIM]: nvidiaNimLogo.src,
  [Providers.NVIDIA_RIVA]: nvidiaNimLogo.src,
  [Providers.Ollama]: ollamaLogo.src,
  [Providers.OLLAMA_CHAT]: ollamaLogo.src,
  [Providers.OOBABOOGA]: openaiSmallLogo.src,
  [Providers.OpenAI]: openaiSmallLogo.src,
  [Providers.OPENAI_LIKE]: openaiSmallLogo.src,
  [Providers.OpenAI_Text]: openaiSmallLogo.src,
  [Providers.OpenAI_Text_Compatible]: openaiSmallLogo.src,
  [Providers.OpenAI_Compatible]: openaiSmallLogo.src,
  [Providers.Openrouter]: openrouterLogo.src,
  [Providers.Oracle]: oracleLogo.src,
  [Providers.PARALLEL_AI]: parallelAiLogo.src,
  [Providers.Perplexity]: perplexityAiLogo.src,
  [Providers.PERPLEXITY_ORCHESTRATOR]: perplexityAiLogo.src,
  [Providers.Qwen_AI_Platform]: qwenLogo.src,
  [Providers.QwenCloud]: qwenLogo.src,
  [Providers.RECRAFT]: recraftLogo.src,
  [Providers.REPLICATE]: replicateLogo.src,
  [Providers.RESETDATA]: resetdataLogo.src,
  [Providers.RunwayML]: runwayLogo.src,
  [Providers.SAGEMAKER_LEGACY]: bedrockLogo.src,
  [Providers.Sambanova]: sambanovaLogo.src,
  [Providers.SAP]: sapLogo.src,
  [Providers.SCX_AI]: scxAiLogo.src,
  [Providers.Snowflake]: snowflakeLogo.src,
  [Providers.Soniox]: sonioxLogo.src,
  [Providers.StrandsDecider]: strandsLogo.src,
  [Providers.Tencent]: tencentLogo.src,
  [Providers.TEXT_COMPLETION_CODESTRAL]: mistralLogo.src,
  [Providers.TogetherAI]: togetheraiLogo.src,
  [Providers.TOPAZ]: topazLogo.src,
  [Providers.Triton]: nvidiaTritonLogo.src,
  [Providers.TypeSafe]: typesafeLogo.src,
  [Providers.V0]: v0Logo.src,
  [Providers.VERCEL_AI_GATEWAY]: vercelLogo.src,
  [Providers.Vertex_AI]: googleLogo.src,
  [Providers.VERTEX_AI_BETA]: googleLogo.src,
  [Providers.VLLM]: vllmLogo.src,
  [Providers.VolcEngine]: volcengineLogo.src,
  [Providers.Voyage]: voyageLogo.src,
  [Providers.WANDB]: coreweaveLogo.src,
  [Providers.WATSONX]: watsonxLogo.src,
  [Providers.WATSONX_TEXT]: watsonxLogo.src,
  [Providers.xAI]: xaiLogo.src,
  [Providers.XINFERENCE]: xinferenceLogo.src,
};

export const getProviderLogoAndName = (providerValue: string): { logo: string; displayName: string } => {
  if (!providerValue) {
    return { logo: "", displayName: "-" };
  }

  // Handle special case for "gemini" provider value
  if (providerValue.toLowerCase() === "gemini") {
    const displayName = Providers.Google_AI_Studio;
    const logo = resolveLogoSrc(providerLogoMap[displayName]) ?? "";
    return { logo, displayName };
  }

  // Resolve by the litellm provider slug (e.g. "bedrock_mantle"); fall back to
  // the enum key (e.g. "BedrockMantle") for callers like the Add Model dropdown
  // that pass the key instead of the slug.
  const enumKey =
    Object.keys(provider_map).find((key) => provider_map[key].toLowerCase() === providerValue.toLowerCase()) ??
    Object.keys(provider_map).find((key) => key.toLowerCase() === providerValue.toLowerCase());

  if (!enumKey) {
    return { logo: "", displayName: providerValue };
  }

  // Get the display name from Providers enum and logo from map
  const displayName = Providers[enumKey as keyof typeof Providers];
  const logo = resolveLogoSrc(providerLogoMap[displayName]) ?? "";

  return { logo, displayName };
};

const isWandb = (provider: string | null) => provider?.toLowerCase() === "wandb";

export const getCredentialProviderInfo = (provider: string) =>
  getProviderLogoAndName(isWandb(provider) ? "coreweave" : provider);

export function getProviderPickerOptions(options: SearchSelectOption[], provider: string | null): SearchSelectOption[] {
  const hasCoreWeave = options.some(({ value }) => value === "COREWEAVE");
  const route = isWandb(provider) || !hasCoreWeave ? "WANDB" : "COREWEAVE";
  return options.flatMap((option) => {
    if (option.value !== "COREWEAVE" && option.value !== "WANDB") return option;
    return option.value === route ? { ...option, label: Providers.COREWEAVE, keywords: ["wandb", "w&b"] } : [];
  });
}

const providerPlaceholderMap: Partial<Record<Providers, string>> = {
  [Providers.AIML]: "aiml/flux-pro/v1.1",
  [Providers.AIAND]: "aiand/openai/gpt-oss-120b",
  [Providers.Anthropic]: "claude-3-opus",
  [Providers.ANTHROPIC_GOOGLE_CLOUD]: "anthropic_google_cloud/claude-opus-5-5",
  [Providers.Azure]: "my-deployment",
  [Providers.Azure_AI_Studio]: "azure_ai/command-r-plus",
  [Providers.Azure_Speech]: "azure_speech/short-audio",
  [Providers.Bedrock]: "claude-3-opus",
  [Providers.CHATGPT]: "chatgpt/gpt-5.4",
  [Providers.Cognition]: "cognition/swe-1.7",
  [Providers.CORALBRICKS]: "coralbricks/glm-5.3-fast",
  [Providers.COREWEAVE]: "coreweave/zai-org/GLM-5.3-Flash",
  [Providers.Cursor]: "cursor/claude-4-sonnet",
  [Providers.CYSUO]: "cysuo/deepseek-v4.1-flash-1017",
  [Providers.DeepInfra]: "deepinfra/<any-model-on-deepinfra>",
  [Providers.EDENAI]: "edenai/openai/gpt-mini-latest",
  [Providers.Eevo]: "eevo/eevo-1",
  [Providers.EMPIRIOLABS]: "empiriolabs/aplomb-1",
  [Providers.FalAI]: "fal_ai/fal-ai/flux-pro/v1.1-ultra",
  [Providers.Google_AI_Studio]: "gemini-pro",
  [Providers.HOSTINGER_ROUTER]: "hostinger_router/claude-sonnet-5",
  [Providers.JinaAI]: "jina_ai/",
  [Providers.LITELLM_PROXY]: "litellm_proxy/*",
  [Providers.META]: "meta/muse-spark-1.1",
  [Providers.MICROSOFT_365_COPILOT]: "microsoft_365_copilot/chat",
  [Providers.NVIDIA_RIVA]: "nvidia_riva/nvidia/parakeet-ctc-1_1b-asr",
  [Providers.Oracle]: "oci/xai.grok-4",
  [Providers.RunwayML]: "runwayml/gen4_turbo",
  [Providers.SageMaker]: "sagemaker/jumpstart-dft-meta-textgeneration-llama-2-7b",
  [Providers.Sail]: "sail/openai/gpt-oss-120b",
  [Providers.SCX_AI]: "scx-ai/GLM-5.2",
  [Providers.Bespoke]: "bespoke/nimble",
  [Providers.Bivia]: "bivia/dec-1",
  [Providers.Laya]: "laya/english",
  [Providers.Snowflake]: "snowflake/mistral-7b",
  [Providers.StrandsDecider]: "strands_decider/strands-decider-2B-hobson-v19",
  [Providers.Tencent]: "tencent/deepseek-v4-pro",
  [Providers.TypeSafe]: "typesafe/jev-latest",
  [Providers.Nace]: "nace/drex-latest",
  [Providers.PARALLEL_AI]: "parallel_ai/decision",
  [Providers.PERPLEXITY_ORCHESTRATOR]: "perplexity_orchestrator/anthropic/claude-sonnet-5-5",
  [Providers.StreamLake]: "streamlake/<model-or-endpoint>",
  [Providers.Vertex_AI]: "gemini-pro",
  [Providers.VolcEngine]: "volcengine/<any-model-on-volcengine>",
  [Providers.Voyage]: "voyage/",
  [Providers.WANDB]: "wandb/zai-org/GLM-5.3-Flash",
  [Providers.WATSONX]: "watsonx/ibm/granite-3-3-8b-instruct",
  [Providers.ZAI]: "zai/glm-4.5",
  [Providers.BIGMODEL]: "bigmodel/glm-5.3",
  [Providers.RESETDATA]: "resetdata/zai/glm-5.3",
  [Providers.ZeroGPU]: "zerogpu/gpt-oss-120b",
};

export const getPlaceholder = (selectedProvider: string): string => {
  const resolvedProvider = Providers[selectedProvider as keyof typeof Providers] ?? (selectedProvider as Providers);
  return providerPlaceholderMap[resolvedProvider] ?? "gpt-3.5-turbo";
};

export const getProviderModels = (provider: string, modelMap: any): Array<string> => {
  let providerKey = provider;
  let custom_llm_provider = providerKey ? resolveLitellmProviderSlug(providerKey) : undefined;

  let providerModels: Array<string> = [];

  if (providerKey && typeof modelMap === "object") {
    Object.entries(modelMap).forEach(([key, value]) => {
      if (value !== null && typeof value === "object" && "litellm_provider" in (value as object)) {
        const litellmProvider = (value as any)["litellm_provider"];
        const isPrefixVariant =
          typeof litellmProvider === "string" &&
          (litellmProvider.startsWith(`${custom_llm_provider}_`) ||
            litellmProvider.startsWith(`${custom_llm_provider}-`));
        if (
          litellmProvider === custom_llm_provider ||
          (isPrefixVariant && !standaloneSubproviderSlugs.has(litellmProvider))
        ) {
          providerModels.push(key);
        }
      }
    });
    // Special case for cohere
    // we need both cohere_chat and cohere models to show on dropdown
    if (providerKey == Providers.Cohere) {
      Object.entries(modelMap).forEach(([key, value]) => {
        if (
          value !== null &&
          typeof value === "object" &&
          "litellm_provider" in (value as object) &&
          (value as any)["litellm_provider"] === "cohere_chat"
        ) {
          providerModels.push(key);
        }
      });
    }

    // Special case for sagemaker
    // we need both sagemaker and sagemaker_chat models to show on dropdown
    if (providerKey == Providers.SageMaker) {
      Object.entries(modelMap).forEach(([key, value]) => {
        if (
          value !== null &&
          typeof value === "object" &&
          "litellm_provider" in (value as object) &&
          (value as any)["litellm_provider"] === "sagemaker_chat"
        ) {
          providerModels.push(key);
        }
      });
    }
  }

  return providerModels;
};
