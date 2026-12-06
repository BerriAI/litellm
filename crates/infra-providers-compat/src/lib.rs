#![deny(warnings)]
#![forbid(unsafe_code)]
//! OpenAI-compatible provider adapters driven by declarative specs (design §7.4). The adapter,
//! parameter matrix, cost bound and spec validator are shared infrastructure in
//! `infra-providers-core` and re-exported here.

pub use litellm_infra_providers_core::{adapter, bound, params, spec};

pub mod appended;
pub mod quirks;
pub mod services;
pub mod spec_loader;
pub mod spec_source;
pub mod validate;

/// The built-in specs as `(id, TOML)`, compiled in (§7.4.1) and pinned with each activated price
/// catalog version (D28). The compat specs are served by this crate's adapters, `openai` and `azure`
/// by `infra-providers-openai`, which reads the same two files.
pub const BUILTIN_SPECS: &[(&str, &str)] = &[
    ("mistral", include_str!("../specs/mistral.toml")),
    ("deepseek", include_str!("../specs/deepseek.toml")),
    ("xai", include_str!("../specs/xai.toml")),
    ("groq", include_str!("../specs/groq.toml")),
    ("fireworks_ai", include_str!("../specs/fireworks_ai.toml")),
    ("together_ai", include_str!("../specs/together_ai.toml")),
    ("abliteration", include_str!("../specs/abliteration.toml")),
    ("ai21", include_str!("../specs/ai21.toml")),
    ("aihubmix", include_str!("../specs/aihubmix.toml")),
    ("anyscale", include_str!("../specs/anyscale.toml")),
    ("apertis", include_str!("../specs/apertis.toml")),
    ("cerebras", include_str!("../specs/cerebras.toml")),
    (
        "charity_engine",
        include_str!("../specs/charity_engine.toml"),
    ),
    ("chutes", include_str!("../specs/chutes.toml")),
    (
        "clf_ai_gateway",
        include_str!("../specs/clf_ai_gateway.toml"),
    ),
    ("cognition", include_str!("../specs/cognition.toml")),
    ("crusoe", include_str!("../specs/crusoe.toml")),
    ("darkbloom", include_str!("../specs/darkbloom.toml")),
    ("datarobot", include_str!("../specs/datarobot.toml")),
    ("empower", include_str!("../specs/empower.toml")),
    ("galadriel", include_str!("../specs/galadriel.toml")),
    ("github", include_str!("../specs/github.toml")),
    (
        "github_copilot",
        include_str!("../specs/github_copilot.toml"),
    ),
    ("chatgpt", include_str!("../specs/chatgpt.toml")),
    ("gmi", include_str!("../specs/gmi.toml")),
    ("gradient_ai", include_str!("../specs/gradient_ai.toml")),
    ("helicone", include_str!("../specs/helicone.toml")),
    ("inception", include_str!("../specs/inception.toml")),
    ("kyma", include_str!("../specs/kyma.toml")),
    ("libertai", include_str!("../specs/libertai.toml")),
    ("llamagate", include_str!("../specs/llamagate.toml")),
    ("maritalk", include_str!("../specs/maritalk.toml")),
    ("morph", include_str!("../specs/morph.toml")),
    ("poe", include_str!("../specs/poe.toml")),
    ("publicai", include_str!("../specs/publicai.toml")),
    ("reka", include_str!("../specs/reka.toml")),
    ("scx-ai", include_str!("../specs/scx-ai.toml")),
    ("streamlake", include_str!("../specs/streamlake.toml")),
    ("synthetic", include_str!("../specs/synthetic.toml")),
    ("venice", include_str!("../specs/venice.toml")),
    ("xiaomi_mimo", include_str!("../specs/xiaomi_mimo.toml")),
    ("aiand", include_str!("../specs/aiand.toml")),
    ("coralbricks", include_str!("../specs/coralbricks.toml")),
    ("cortecs", include_str!("../specs/cortecs.toml")),
    ("inferenceapis", include_str!("../specs/inferenceapis.toml")),
    ("openinfer", include_str!("../specs/openinfer.toml")),
    ("prism", include_str!("../specs/prism.toml")),
    ("empiriolabs", include_str!("../specs/empiriolabs.toml")),
    ("neosantara", include_str!("../specs/neosantara.toml")),
    ("parasail", include_str!("../specs/parasail.toml")),
    ("pinstripes", include_str!("../specs/pinstripes.toml")),
    ("refuseless", include_str!("../specs/refuseless.toml")),
    ("tensormesh", include_str!("../specs/tensormesh.toml")),
    ("zerogpu", include_str!("../specs/zerogpu.toml")),
    (
        "featherless_ai",
        include_str!("../specs/featherless_ai.toml"),
    ),
    ("hyperbolic", include_str!("../specs/hyperbolic.toml")),
    ("lambda_ai", include_str!("../specs/lambda_ai.toml")),
    ("llamafile", include_str!("../specs/llamafile.toml")),
    ("meta_llama", include_str!("../specs/meta_llama.toml")),
    ("nano-gpt", include_str!("../specs/nano-gpt.toml")),
    ("nebius", include_str!("../specs/nebius.toml")),
    ("v0", include_str!("../specs/v0.toml")),
    ("wandb", include_str!("../specs/wandb.toml")),
    ("openai_like", include_str!("../specs/openai_like.toml")),
    ("eu_jev", include_str!("../specs/eu_jev.toml")),
    ("nace", include_str!("../specs/nace.toml")),
    ("laya", include_str!("../specs/laya.toml")),
    ("bespoke", include_str!("../specs/bespoke.toml")),
    ("cloudflare", include_str!("../specs/cloudflare.toml")),
    ("typesafe", include_str!("../specs/typesafe.toml")),
    ("sarvam", include_str!("../specs/sarvam.toml")),
    (
        "hostinger_router",
        include_str!("../specs/hostinger_router.toml"),
    ),
    ("lm_studio", include_str!("../specs/lm_studio.toml")),
    ("novita", include_str!("../specs/novita.toml")),
    ("nscale", include_str!("../specs/nscale.toml")),
    ("scaleway", include_str!("../specs/scaleway.toml")),
    ("xinference", include_str!("../specs/xinference.toml")),
    ("amazon_nova", include_str!("../specs/amazon_nova.toml")),
    ("compactifai", include_str!("../specs/compactifai.toml")),
    ("friendliai", include_str!("../specs/friendliai.toml")),
    ("heroku", include_str!("../specs/heroku.toml")),
    ("modelscope", include_str!("../specs/modelscope.toml")),
    ("nadir", include_str!("../specs/nadir.toml")),
    ("oobabooga", include_str!("../specs/oobabooga.toml")),
    ("sambanova", include_str!("../specs/sambanova.toml")),
    ("deepinfra", include_str!("../specs/deepinfra.toml")),
    ("moonshot", include_str!("../specs/moonshot.toml")),
    (
        "docker_model_runner",
        include_str!("../specs/docker_model_runner.toml"),
    ),
    ("lemonade", include_str!("../specs/lemonade.toml")),
    ("hosted_vllm", include_str!("../specs/hosted_vllm.toml")),
    ("baseten", include_str!("../specs/baseten.toml")),
    ("huggingface", include_str!("../specs/huggingface.toml")),
    ("ragflow", include_str!("../specs/ragflow.toml")),
    ("openrouter", include_str!("../specs/openrouter.toml")),
    ("opencode_go", include_str!("../specs/opencode_go.toml")),
    ("assemblyai", include_str!("../specs/assemblyai.toml")),
    (
        "vercel_ai_gateway",
        include_str!("../specs/vercel_ai_gateway.toml"),
    ),
    ("litellm_proxy", include_str!("../specs/litellm_proxy.toml")),
    ("ovhcloud", include_str!("../specs/ovhcloud.toml")),
    ("zai", include_str!("../specs/zai.toml")),
    ("bigmodel", include_str!("../specs/bigmodel.toml")),
    ("dashscope", include_str!("../specs/dashscope.toml")),
    (
        "qwen_ai_platform",
        include_str!("../specs/qwen_ai_platform.toml"),
    ),
    ("qwencloud", include_str!("../specs/qwencloud.toml")),
    ("minimax", include_str!("../specs/minimax.toml")),
    ("tencent", include_str!("../specs/tencent.toml")),
    ("volcengine", include_str!("../specs/volcengine.toml")),
    ("bytez", include_str!("../specs/bytez.toml")),
    ("snowflake", include_str!("../specs/snowflake.toml")),
    ("gdc", include_str!("../specs/gdc.toml")),
    ("databricks", include_str!("../specs/databricks.toml")),
    ("perplexity", include_str!("../specs/perplexity.toml")),
    (
        "bedrock_mantle",
        include_str!("../specs/bedrock_mantle.toml"),
    ),
    ("jina_ai", include_str!("../specs/jina_ai.toml")),
    ("tavily", include_str!("../specs/tavily.toml")),
    ("exa_ai", include_str!("../specs/exa_ai.toml")),
    ("firecrawl", include_str!("../specs/firecrawl.toml")),
    ("linkup", include_str!("../specs/linkup.toml")),
    ("parallel_ai", include_str!("../specs/parallel_ai.toml")),
    ("you_com", include_str!("../specs/you_com.toml")),
    ("fastcrw", include_str!("../specs/fastcrw.toml")),
    ("voyage", include_str!("../specs/voyage.toml")),
    ("recraft", include_str!("../specs/recraft.toml")),
    ("aiml", include_str!("../specs/aiml.toml")),
    ("clarifai", include_str!("../specs/clarifai.toml")),
    ("cometapi", include_str!("../specs/cometapi.toml")),
    ("edenai", include_str!("../specs/edenai.toml")),
    ("nvidia_nim", include_str!("../specs/nvidia_nim.toml")),
    ("sail", include_str!("../specs/sail.toml")),
    ("codestral", include_str!("../specs/codestral.toml")),
    (
        "text-completion-codestral",
        include_str!("../specs/text-completion-codestral.toml"),
    ),
    ("infinity", include_str!("../specs/infinity.toml")),
    ("serper", include_str!("../specs/serper.toml")),
    ("nimble", include_str!("../specs/nimble.toml")),
    ("brave", include_str!("../specs/brave.toml")),
    ("searchapi", include_str!("../specs/searchapi.toml")),
    ("searxng", include_str!("../specs/searxng.toml")),
    ("tinyfish", include_str!("../specs/tinyfish.toml")),
    ("apiserpent", include_str!("../specs/apiserpent.toml")),
    ("google_pse", include_str!("../specs/google_pse.toml")),
    ("duckduckgo", include_str!("../specs/duckduckgo.toml")),
    ("dataforseo", include_str!("../specs/dataforseo.toml")),
    ("fal_ai", include_str!("../specs/fal_ai.toml")),
    ("runwayml", include_str!("../specs/runwayml.toml")),
    ("deepgram", include_str!("../specs/deepgram.toml")),
    ("soniox", include_str!("../specs/soniox.toml")),
    ("elevenlabs", include_str!("../specs/elevenlabs.toml")),
    ("azure_speech", include_str!("../specs/azure_speech.toml")),
    ("topaz", include_str!("../specs/topaz.toml")),
    ("stability", include_str!("../specs/stability.toml")),
    (
        "black_forest_labs",
        include_str!("../specs/black_forest_labs.toml"),
    ),
    (
        "openai",
        include_str!("../../infra-providers-openai/specs/openai.toml"),
    ),
    (
        "azure",
        include_str!("../../infra-providers-openai/specs/azure.toml"),
    ),
];

/// One adapter per appended spec being served (§7.4.6). Each adapter's cost bound reads `specs`
/// for the breach state of the attestation its spec runs under ([用户裁定 2026-12-06：ruling 88]).
pub fn appended(
    deps: &adapter::CompatDeps,
    specs: &std::sync::Arc<appended::AppendedSpecs>,
) -> Result<Vec<litellm_ports::provider::ProviderPorts>, adapter::UnregisteredQuirk> {
    let trust: std::sync::Arc<dyn bound::CapTrust> =
        std::sync::Arc::clone(specs) as std::sync::Arc<dyn bound::CapTrust>;
    specs
        .loaded()
        .iter()
        .map(|spec| {
            adapter::CompatAdapter::new(deps.clone(), std::sync::Arc::clone(spec)).map(|adapter| {
                adapter
                    .with_cap_trust(std::sync::Arc::clone(&trust))
                    .ports()
            })
        })
        .collect()
}

/// One adapter per spec of the set.
pub fn all(
    deps: &adapter::CompatDeps,
    specs: &validate::SpecSet,
) -> Result<Vec<litellm_ports::provider::ProviderPorts>, adapter::UnregisteredQuirk> {
    specs
        .iter()
        .map(|spec| {
            adapter::CompatAdapter::new(deps.clone(), std::sync::Arc::clone(spec))
                .map(adapter::CompatAdapter::ports)
        })
        .collect()
}
