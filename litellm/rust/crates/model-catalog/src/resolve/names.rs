//! The spellings of a model name that Python's lookups try: `get_potential_model_names` and `_strip_model_name` in
//! `litellm/utils.py`, and the order each lookup tries them in

use litellm_llms_types::providers::bedrock::{
    bedrock_base_model, bedrock_model_name_from_arn, is_bedrock_region, split_bedrock_region_path,
    strip_bedrock_routing_prefix,
};
use litellm_llms_types::providers::fireworks_ai;

use super::InferredProvider;

const MANTLE: &str = "bedrock_mantle";

/// One spelling of a model name, named after the `get_potential_model_names` field that holds it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spelling {
    /// `combined_model_name`: the model under the provider it is called with
    Combined,
    /// The model as the caller named it
    AsGiven,
    /// `region_free_combined_model_name`: `Combined` without a Mantle model's region
    RegionFreeCombined,
    /// `split_model`: the model without its provider, Bedrock routing prefix, region path or ARN, or Mantle region
    Split,
    /// `combined_stripped_model_name`: `Stripped` under the provider it is called with
    CombinedStripped,
    /// `stripped_model_name`: the model without its dated snapshot, digit or fine-tune suffix, or Bedrock profile
    Stripped,
    /// `provider_prefixed_model_name`: the provider's own cost key when it has one, else `Combined` with the
    /// provider prefixed once more
    ProviderPrefixed,
    /// `{provider}/{split_model}`
    ProviderSplit,
}

/// The order `get_model_info` tries a model's spellings in (`_look_up_model_info`)
pub const MODEL_INFO_ORDER: [Spelling; 7] = [
    Spelling::Combined,
    Spelling::AsGiven,
    Spelling::RegionFreeCombined,
    Spelling::Split,
    Spelling::CombinedStripped,
    Spelling::Stripped,
    Spelling::ProviderPrefixed,
];

/// The keys `runtime_model_cost_registrations` reads `register_model` prices from, in its order
pub const REGISTRATION_KEYS: [Spelling; 5] = [
    Spelling::AsGiven,
    Spelling::Combined,
    Spelling::ProviderSplit,
    Spelling::Split,
    Spelling::Stripped,
];

/// The provider a model's spellings are read through
#[derive(Clone, Copy, Debug)]
pub enum Through<'a> {
    /// The provider the model is called with
    Named(&'a str),
    /// What `get_llm_provider(model)` inferred for a model called without one, `None` when it raised
    Inferred(Option<&'a InferredProvider>),
}

/// Every spelling of one model, built by `Spellings::of`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spellings {
    combined: String,
    as_given: String,
    region_free_combined: String,
    split: String,
    combined_stripped: String,
    stripped: String,
    provider_prefixed: String,
    provider_split: String,
}

impl Spellings {
    /// `get_potential_model_names(model, provider)`, the provider's own rules applied
    pub fn of(model: &str, through: Through) -> Self {
        let (named, provider, unprefixed, split) = match through {
            Through::Named(provider) => {
                let unprefixed = model.strip_prefix(&format!("{provider}/")).unwrap_or(model);
                (Some(provider), provider, unprefixed, unprefixed)
            }
            Through::Inferred(Some(inferred)) => (
                None,
                inferred.provider.as_str(),
                model,
                inferred.split_model.as_str(),
            ),
            Through::Inferred(None) => (None, "", model, model),
        };
        let under_named = |name: &str| match named {
            Some(provider) => format!("{provider}/{name}"),
            None => name.to_owned(),
        };
        let split = match provider {
            "bedrock" | "bedrock_converse" => {
                let region_free = split_bedrock_region_path(split).1;
                if region_free.starts_with("arn:") {
                    bedrock_model_name_from_arn(region_free)
                } else {
                    strip_bedrock_routing_prefix(split)
                }
            }
            MANTLE => without_mantle_region(split),
            _ => split,
        };
        let stripped = strip_model_name(unprefixed, provider);
        let combined = under_named(unprefixed);
        let is_mantle = provider == MANTLE;
        Self {
            region_free_combined: if is_mantle {
                format!("{MANTLE}/{split}")
            } else {
                combined.clone()
            },
            combined_stripped: if is_mantle {
                format!("{MANTLE}/{}", strip_model_name(split, provider))
            } else {
                under_named(&stripped)
            },
            provider_prefixed: match provider {
                "fireworks_ai" => fireworks_ai::model_cost_key(split),
                _ => under_named(model),
            },
            provider_split: format!("{provider}/{split}"),
            as_given: model.to_owned(),
            split: split.to_owned(),
            combined,
            stripped,
        }
    }

    /// `get_potential_model_names(model, provider)` and the provider it read the spellings through: `provider`, else
    /// the one `infer` reads off `model` as `get_llm_provider` would, `None` when it raised
    pub fn read<E>(
        model: &str,
        provider: Option<&str>,
        infer: impl FnOnce(&str) -> Result<Option<InferredProvider>, E>,
    ) -> Result<(Self, Option<String>), E> {
        if let Some(provider) = provider {
            return Ok((
                Self::of(model, Through::Named(provider)),
                Some(provider.to_owned()),
            ));
        }
        let inferred = infer(model)?;
        Ok((
            Self::of(model, Through::Inferred(inferred.as_ref())),
            inferred.map(|inferred| inferred.provider),
        ))
    }

    pub fn spelling(&self, spelling: Spelling) -> &str {
        match spelling {
            Spelling::Combined => &self.combined,
            Spelling::AsGiven => &self.as_given,
            Spelling::RegionFreeCombined => &self.region_free_combined,
            Spelling::Split => &self.split,
            Spelling::CombinedStripped => &self.combined_stripped,
            Spelling::Stripped => &self.stripped,
            Spelling::ProviderPrefixed => &self.provider_prefixed,
            Spelling::ProviderSplit => &self.provider_split,
        }
    }

    /// The names `order` spells, each name once, where it first appears
    pub fn in_order(&self, order: &[Spelling]) -> Vec<&str> {
        order.iter().map(|spelling| self.spelling(*spelling)).fold(
            Vec::with_capacity(order.len()),
            |mut names, name| {
                if !names.contains(&name) {
                    names.push(name);
                }
                names
            },
        )
    }
}

/// Port of Python's `_strip_model_name`
pub(crate) fn strip_model_name(model: &str, provider: &str) -> String {
    match provider {
        "bedrock" | "bedrock_converse" => bedrock_base_model(model).to_owned(),
        "vertex_ai" | "gemini" | "databricks" => without_digit_suffix(model).to_owned(),
        _ if model.contains("ft:") => without_finetune_suffix(model).to_owned(),
        _ => without_dated_snapshot(model).to_owned(),
    }
}

fn without_mantle_region(model: &str) -> &str {
    match model.split_once('/') {
        Some((region, rest)) if is_bedrock_region(region) => rest,
        _ => model,
    }
}

/// `re.sub(r"-\d+$", "", model)`
fn without_digit_suffix(model: &str) -> &str {
    match model.rsplit_once('-') {
        Some((head, digits)) if is_digits(digits) => head,
        _ => model,
    }
}

/// `re.sub(r"(:[^:]*){3}$", "", model)`, the organization, suffix and id of an OpenAI fine-tune
fn without_finetune_suffix(model: &str) -> &str {
    model
        .rmatch_indices(':')
        .nth(2)
        .map_or(model, |(index, _)| &model[..index])
}

/// `re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)`
fn without_dated_snapshot(model: &str) -> &str {
    let mut parts = model.rsplitn(4, '-');
    let (Some(day), Some(month), Some(year), Some(head)) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return model;
    };
    let dated = [(year, 4), (month, 2), (day, 2)]
        .into_iter()
        .all(|(part, width)| part.len() == width && is_digits(part));
    if dated { head } else { model }
}

fn is_digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::dated_snapshot("claude-opus-4-5-20251101", "anthropic", "claude-opus-4-5-20251101")]
    #[case::dashed_date("gpt-4o-2024-08-06", "openai", "gpt-4o")]
    #[case::short_date_kept("gpt-4o-2024-8-06", "openai", "gpt-4o-2024-8-06")]
    #[case::vertex_digit_suffix("gemini-1.5-pro-002", "vertex_ai", "gemini-1.5-pro")]
    #[case::vertex_version_kept(
        "claude-opus-4-5@20251101",
        "vertex_ai",
        "claude-opus-4-5@20251101"
    )]
    #[case::finetune(
        "ft:gpt-3.5-turbo:my-org:custom_suffix:id",
        "openai",
        "ft:gpt-3.5-turbo"
    )]
    #[case::finetune_empty_suffix(
        "ft:gpt-4o-2024-08-06:my-org::id",
        "openai",
        "ft:gpt-4o-2024-08-06"
    )]
    #[case::bedrock_profile("us.anthropic.claude-opus-5-5", "bedrock", "anthropic.claude-opus-5-5")]
    fn strip_model_name_matches_main(
        #[case] model: &str,
        #[case] provider: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(strip_model_name(model, provider), expected);
    }

    fn inferred(split_model: &str, provider: &str) -> InferredProvider {
        InferredProvider {
            split_model: split_model.to_owned(),
            provider: provider.to_owned(),
        }
    }

    #[rstest]
    #[case::combined_prefixes_the_provider(
        "claude-opus-5-5",
        "anthropic",
        Spelling::Combined,
        "anthropic/claude-opus-5-5"
    )]
    #[case::combined_keeps_a_named_prefix(
        "anthropic/claude-opus-5-5",
        "anthropic",
        Spelling::Combined,
        "anthropic/claude-opus-5-5"
    )]
    #[case::as_given(
        "anthropic/claude-opus-5-5",
        "anthropic",
        Spelling::AsGiven,
        "anthropic/claude-opus-5-5"
    )]
    #[case::split_drops_the_provider(
        "anthropic/claude-opus-5-5",
        "anthropic",
        Spelling::Split,
        "claude-opus-5-5"
    )]
    #[case::split_drops_a_bedrock_routing_prefix(
        "invoke/us.anthropic.claude-opus-5-5",
        "bedrock",
        Spelling::Split,
        "us.anthropic.claude-opus-5-5"
    )]
    #[case::split_reads_a_bedrock_arn(
        "us-east-1/arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-5-5",
        "bedrock_converse",
        Spelling::Split,
        "us.anthropic.claude-opus-5-5"
    )]
    #[case::split_drops_a_mantle_region(
        "us-gov-west-1/anthropic.claude-opus-5-5",
        "bedrock_mantle",
        Spelling::Split,
        "anthropic.claude-opus-5-5"
    )]
    #[case::split_keeps_a_mantle_path_that_is_not_a_region(
        "custom/anthropic.claude-opus-5-5",
        "bedrock_mantle",
        Spelling::Split,
        "custom/anthropic.claude-opus-5-5"
    )]
    #[case::region_free_combined_is_combined_off_mantle(
        "us-gov-west-1/anthropic.claude-opus-5-5",
        "bedrock",
        Spelling::RegionFreeCombined,
        "bedrock/us-gov-west-1/anthropic.claude-opus-5-5"
    )]
    #[case::region_free_combined_drops_a_mantle_region(
        "us-gov-west-1/anthropic.claude-opus-5-5",
        "bedrock_mantle",
        Spelling::RegionFreeCombined,
        "bedrock_mantle/anthropic.claude-opus-5-5"
    )]
    #[case::stripped_after_the_provider(
        "openai/gpt-4o-2024-08-06",
        "openai",
        Spelling::Stripped,
        "gpt-4o"
    )]
    #[case::stripped_keeps_a_mantle_region(
        "us-gov-west-1/anthropic.claude-opus-5-5-2025-11-01",
        "bedrock_mantle",
        Spelling::Stripped,
        "us-gov-west-1/anthropic.claude-opus-5-5"
    )]
    #[case::combined_stripped(
        "gpt-4o-2024-08-06",
        "openai",
        Spelling::CombinedStripped,
        "openai/gpt-4o"
    )]
    #[case::combined_stripped_drops_a_mantle_region(
        "us-gov-west-1/anthropic.claude-opus-5-5-2025-11-01",
        "bedrock_mantle",
        Spelling::CombinedStripped,
        "bedrock_mantle/anthropic.claude-opus-5-5"
    )]
    #[case::provider_prefixed_repeats_a_named_prefix(
        "anthropic/claude-opus-5-5",
        "anthropic",
        Spelling::ProviderPrefixed,
        "anthropic/anthropic/claude-opus-5-5"
    )]
    #[case::provider_prefixed_is_a_fireworks_cost_key(
        "fireworks_ai/glm-9-fast",
        "fireworks_ai",
        Spelling::ProviderPrefixed,
        "fireworks_ai/accounts/fireworks/routers/glm-9-fast"
    )]
    #[case::provider_split(
        "invoke/us.anthropic.claude-opus-5-5",
        "bedrock",
        Spelling::ProviderSplit,
        "bedrock/us.anthropic.claude-opus-5-5"
    )]
    fn a_named_provider_spells_like_main(
        #[case] model: &str,
        #[case] provider: &str,
        #[case] spelling: Spelling,
        #[case] expected: &str,
    ) {
        assert_eq!(
            Spellings::of(model, Through::Named(provider)).spelling(spelling),
            expected
        );
    }

    #[rstest]
    #[case::combined_is_as_given(
        "openai/gpt-4o-2024-08-06",
        Some(("gpt-4o-2024-08-06", "openai")),
        Spelling::Combined,
        "openai/gpt-4o-2024-08-06"
    )]
    #[case::split_is_inferred(
        "openai/gpt-4o-2024-08-06",
        Some(("gpt-4o-2024-08-06", "openai")),
        Spelling::Split,
        "gpt-4o-2024-08-06"
    )]
    #[case::split_is_as_given_when_inference_raised("my-model", None, Spelling::Split, "my-model")]
    #[case::stripped_by_the_inferred_provider(
        "gemini-1.5-pro-002",
        Some(("gemini-1.5-pro-002", "vertex_ai")),
        Spelling::Stripped,
        "gemini-1.5-pro"
    )]
    #[case::combined_stripped_has_no_prefix(
        "gpt-4o-2024-08-06",
        Some(("gpt-4o-2024-08-06", "openai")),
        Spelling::CombinedStripped,
        "gpt-4o"
    )]
    #[case::provider_prefixed_is_as_given(
        "openai/gpt-4o",
        Some(("gpt-4o", "openai")),
        Spelling::ProviderPrefixed,
        "openai/gpt-4o"
    )]
    #[case::bedrock_rule_follows_the_inferred_provider(
        "bedrock/invoke/us.anthropic.claude-opus-5-5",
        Some(("invoke/us.anthropic.claude-opus-5-5", "bedrock")),
        Spelling::Split,
        "us.anthropic.claude-opus-5-5"
    )]
    #[case::fireworks_rule_follows_the_inferred_provider(
        "fireworks_ai/glm-9-fast",
        Some(("glm-9-fast", "fireworks_ai")),
        Spelling::ProviderPrefixed,
        "fireworks_ai/accounts/fireworks/routers/glm-9-fast"
    )]
    fn an_inferred_provider_spells_like_main(
        #[case] model: &str,
        #[case] inferred_as: Option<(&str, &str)>,
        #[case] spelling: Spelling,
        #[case] expected: &str,
    ) {
        let inferred = inferred_as.map(|(split_model, provider)| inferred(split_model, provider));
        assert_eq!(
            Spellings::of(model, Through::Inferred(inferred.as_ref())).spelling(spelling),
            expected
        );
    }

    #[rstest]
    fn get_model_info_tries_each_name_once_in_main_order() {
        let spellings = Spellings::of(
            "us-gov-west-1/anthropic.claude-opus-5-5-2025-11-01",
            Through::Named("bedrock_mantle"),
        );
        assert_eq!(
            spellings.in_order(&MODEL_INFO_ORDER),
            [
                "bedrock_mantle/us-gov-west-1/anthropic.claude-opus-5-5-2025-11-01",
                "us-gov-west-1/anthropic.claude-opus-5-5-2025-11-01",
                "bedrock_mantle/anthropic.claude-opus-5-5-2025-11-01",
                "anthropic.claude-opus-5-5-2025-11-01",
                "bedrock_mantle/anthropic.claude-opus-5-5",
                "us-gov-west-1/anthropic.claude-opus-5-5",
            ]
        );
    }

    #[rstest]
    fn registrations_are_read_in_main_order() {
        let spellings = Spellings::of(
            "invoke/us.anthropic.claude-opus-5-5",
            Through::Named("bedrock"),
        );
        assert_eq!(
            spellings.in_order(&REGISTRATION_KEYS),
            [
                "invoke/us.anthropic.claude-opus-5-5",
                "bedrock/invoke/us.anthropic.claude-opus-5-5",
                "bedrock/us.anthropic.claude-opus-5-5",
                "us.anthropic.claude-opus-5-5",
                "anthropic.claude-opus-5-5",
            ]
        );
    }
}
