use litellm_llms_types::providers::bedrock::BedrockRegion;
use strum::{EnumString, IntoStaticStr};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CustomLlmProvider<'a> {
    pub model: &'a str,
    pub custom_llm_provider: &'a str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, EnumString, IntoStaticStr)]
pub enum LlmProviders {
    #[strum(serialize = "aiand")]
    Aiand,
    #[strum(serialize = "anthropic")]
    Anthropic,
    #[strum(serialize = "anthropic_google_cloud")]
    AnthropicGoogleCloud,
    #[strum(serialize = "aws_textract")]
    AwsTextract,
    #[strum(serialize = "azure_ai")]
    AzureAi,
    #[strum(serialize = "bedrock")]
    Bedrock,
    #[strum(serialize = "bedrock_mantle")]
    BedrockMantle,
    #[strum(serialize = "bigmodel")]
    Bigmodel,
    #[strum(serialize = "cohere")]
    Cohere,
    #[strum(serialize = "coralbricks")]
    Coralbricks,
    #[strum(serialize = "cortecs")]
    Cortecs,
    #[strum(serialize = "custom_openai")]
    CustomOpenai,
    #[strum(serialize = "cysuo")]
    Cysuo,
    #[strum(serialize = "dashscope")]
    Dashscope,
    #[strum(serialize = "databricks")]
    Databricks,
    #[strum(serialize = "deepseek")]
    Deepseek,
    #[strum(serialize = "edenai")]
    Edenai,
    #[strum(serialize = "github_copilot")]
    GithubCopilot,
    #[strum(serialize = "hosted_vllm")]
    HostedVllm,
    #[strum(serialize = "hostinger_router")]
    HostingerRouter,
    #[strum(serialize = "inferenceapis")]
    Inferenceapis,
    #[strum(serialize = "litellm_proxy")]
    LitellmProxy,
    #[strum(serialize = "meta")]
    Meta,
    #[strum(serialize = "minimax")]
    Minimax,
    #[strum(serialize = "mistral")]
    Mistral,
    #[strum(serialize = "nace")]
    Nace,
    #[strum(serialize = "oathbreaker")]
    Oathbreaker,
    #[strum(serialize = "openai")]
    Openai,
    #[strum(serialize = "openai_like")]
    OpenaiLike,
    #[strum(serialize = "opencode_go")]
    OpencodeGo,
    #[strum(serialize = "openinfer")]
    Openinfer,
    #[strum(serialize = "openrouter")]
    Openrouter,
    #[strum(serialize = "perplexity_orchestrator")]
    PerplexityOrchestrator,
    #[strum(serialize = "prism")]
    Prism,
    #[strum(serialize = "reducto")]
    Reducto,
    #[strum(serialize = "sail")]
    Sail,
    #[strum(serialize = "tencent")]
    Tencent,
    #[strum(serialize = "vertex_ai")]
    VertexAi,
}

pub fn get_custom_llm_provider<'a>(
    model: &'a str,
    custom_llm_provider: Option<&'a str>,
) -> Option<CustomLlmProvider<'a>> {
    if let Some(custom_llm_provider) = custom_llm_provider.filter(|provider| !provider.is_empty()) {
        return Some(CustomLlmProvider {
            model: strip_custom_llm_provider_prefix(model, custom_llm_provider),
            custom_llm_provider,
        });
    }

    let (custom_llm_provider, model) = model.split_once('/')?;
    if custom_llm_provider.is_empty() || model.is_empty() {
        return None;
    }
    Some(CustomLlmProvider {
        model,
        custom_llm_provider,
    })
}

/// The provider and model Python's `get_llm_provider` returns: [`get_custom_llm_provider`], with a
/// `bedrock_mantle` model's leading AWS region dropped, since that region only picks the endpoint.
pub fn get_llm_provider<'a>(
    model: &'a str,
    custom_llm_provider: Option<&'a str>,
) -> Option<CustomLlmProvider<'a>> {
    let named = get_custom_llm_provider(model, custom_llm_provider)?;
    match LlmProviders::try_from(named.custom_llm_provider) {
        Ok(LlmProviders::BedrockMantle) => Some(CustomLlmProvider {
            model: split_mantle_region_prefix(named.model).1,
            ..named
        }),
        _ => Some(named),
    }
}

pub fn split_mantle_region_prefix(model: &str) -> (Option<&str>, &str) {
    match model.split_once('/') {
        Some((head, tail)) if head.parse::<BedrockRegion>().is_ok() => (Some(head), tail),
        _ => (None, model),
    }
}

fn strip_custom_llm_provider_prefix<'a>(model: &'a str, custom_llm_provider: &str) -> &'a str {
    model
        .strip_prefix(custom_llm_provider)
        .and_then(|model| model.strip_prefix('/'))
        .unwrap_or(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gets_custom_llm_provider_from_model_prefix() {
        assert_eq!(
            get_custom_llm_provider("mistral/mistral-ocr-latest", None),
            Some(CustomLlmProvider {
                model: "mistral-ocr-latest",
                custom_llm_provider: "mistral",
            })
        );
        assert_eq!(
            get_custom_llm_provider("azure_ai/doc-intelligence/prebuilt-layout", None),
            Some(CustomLlmProvider {
                model: "doc-intelligence/prebuilt-layout",
                custom_llm_provider: "azure_ai",
            })
        );
        assert_eq!(get_custom_llm_provider("mistral-ocr-latest", None), None);
        assert_eq!(get_custom_llm_provider("/model", None), None);
        assert_eq!(get_custom_llm_provider("provider/", None), None);
    }

    #[test]
    fn explicit_custom_llm_provider_strips_matching_model_prefix() {
        assert_eq!(
            get_custom_llm_provider("mistral/mistral-ocr-latest", Some("mistral")),
            Some(CustomLlmProvider {
                model: "mistral-ocr-latest",
                custom_llm_provider: "mistral",
            })
        );
        assert_eq!(
            get_custom_llm_provider("mistral/mistral-ocr-latest", Some("vertex_ai")),
            Some(CustomLlmProvider {
                model: "mistral/mistral-ocr-latest",
                custom_llm_provider: "vertex_ai",
            })
        );
    }
}
