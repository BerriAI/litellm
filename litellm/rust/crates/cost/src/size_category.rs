//! The price row a Fireworks AI or Together AI model without a row of its own is billed under, picked from the
//! parameter count in its name (`chat/providers/fireworks_ai.py` `get_base_model_for_pricing`,
//! `chat/providers/together_ai.py` `get_model_params_and_category`). The host passes the thresholds, which
//! `litellm.constants` reads from the environment

/// `FIREWORKS_AI_*` in `litellm.constants`, in billions of parameters
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct FireworksSizes {
    pub small: f64,
    pub medium: f64,
    pub small_mixture: f64,
    pub large_mixture: f64,
}

/// `TOGETHER_AI_*` in `litellm.constants`: chat tiers in billions of parameters, embedding tiers in millions
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Deserialize))]
pub struct TogetherSizes {
    pub chat: [f64; 6],
    pub embedding: [f64; 2],
}

const TOGETHER_CHAT: [&str; 6] = [
    "together-ai-up-to-4b",
    "together-ai-4.1b-8b",
    "together-ai-8.1b-21b",
    "together-ai-21.1b-41b",
    "together-ai-41.1b-80b",
    "together-ai-81.1b-110b",
];

const TOGETHER_EMBEDDING: [&str; 2] = [
    "together-ai-embedding-up-to-150m",
    "together-ai-embedding-151m-to-350m",
];

/// The digit runs of `name` with what follows each, in order
fn digit_runs(name: &str) -> impl Iterator<Item = (&str, &str)> {
    let mut rest = name;
    std::iter::from_fn(move || {
        let start = rest.find(|c: char| c.is_ascii_digit())?;
        let from = &rest[start..];
        let end = from
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(from.len());
        let (digits, after) = from.split_at(end);
        rest = after;
        Some((digits, after))
    })
}

fn leading_digits(text: &str) -> Option<(&str, &str)> {
    digit_runs(text)
        .next()
        .filter(|(digits, _)| text.starts_with(digits))
}

/// The first `<n>x<m>b` in the name, as `n * m`
fn mixture_size(name: &str) -> Option<f64> {
    digit_runs(name).find_map(|(experts, after)| {
        let (each, after) = leading_digits(after.strip_prefix('x')?)?;
        after
            .starts_with('b')
            .then(|| Some(experts.parse::<f64>().ok()? * each.parse::<f64>().ok()?))?
    })
}

/// The first `<n>b` or `<n>p<m>b` in the name, where `p` is a decimal point
fn fireworks_size(name: &str) -> Option<f64> {
    digit_runs(name).find_map(|(whole, after)| {
        let fraction = after
            .strip_prefix('p')
            .and_then(leading_digits)
            .filter(|(_, after)| after.starts_with('b'));
        match fraction {
            Some((fraction, _)) => format!("{whole}.{fraction}").parse().ok(),
            None => after.starts_with('b').then(|| whole.parse().ok())?,
        }
    })
}

/// The first `<n><letter>` in the name
fn counted(name: &str, letter: char) -> Option<f64> {
    digit_runs(name)
        .find(|(_, after)| after.starts_with(letter))
        .and_then(|(digits, _)| digits.parse().ok())
}

pub fn fireworks_category(model: &str, sizes: &FireworksSizes) -> &'static str {
    let name = model.to_lowercase();
    let mixture = mixture_size(&name).and_then(|total| {
        if total <= sizes.small_mixture {
            Some("fireworks-ai-moe-up-to-56b")
        } else if total <= sizes.large_mixture {
            Some("fireworks-ai-56b-to-176b")
        } else {
            None
        }
    });
    mixture.unwrap_or_else(|| match fireworks_size(&name) {
        Some(size) if size <= sizes.small => "fireworks-ai-up-to-4b",
        Some(size) if size <= sizes.medium => "fireworks-ai-4.1b-to-16b",
        Some(_) => "fireworks-ai-above-16b",
        None => "fireworks-ai-default",
    })
}

/// `None` where the name fits no tier, and Python looks the lowercased name up instead
pub fn together_category(
    model: &str,
    embedding: bool,
    sizes: &TogetherSizes,
) -> Option<&'static str> {
    let name = model.to_lowercase();
    let tier = |size: f64, limits: &[f64], names: &[&'static str]| {
        limits
            .iter()
            .position(|limit| size <= *limit)
            .map(|at| names[at])
    };
    match embedding {
        true => tier(counted(&name, 'm')?, &sizes.embedding, &TOGETHER_EMBEDDING),
        false => tier(counted(&name, 'b')?, &sizes.chat, &TOGETHER_CHAT),
    }
}

#[cfg(test)]
mod parity {
    //! `fixtures/size_category_parity.json` was captured once from Python with the default thresholds

    use rstest::rstest;
    use serde_json::Value;

    use super::{FireworksSizes, TogetherSizes, fireworks_category, together_category};

    const FIXTURE: &str = include_str!("../fixtures/size_category_parity.json");

    const FIREWORKS: FireworksSizes = FireworksSizes {
        small: 4.0,
        medium: 16.0,
        small_mixture: 56.0,
        large_mixture: 176.0,
    };

    const TOGETHER: TogetherSizes = TogetherSizes {
        chat: [4.0, 8.0, 21.0, 41.0, 80.0, 110.0],
        embedding: [150.0, 350.0],
    };

    fn python(provider: &str, model: &str) -> String {
        let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
        fixture["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| case["provider"] == provider && case["model"] == model)
            .unwrap_or_else(|| panic!("no fixture case {provider} {model}"))["category"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    #[rstest]
    #[case::small("llama-v3p2-3b-instruct")]
    #[case::decimal_point("phi-3p5b-mini")]
    #[case::at_the_small_limit("model-4b")]
    #[case::medium("llama-v3p1-8b-instruct")]
    #[case::at_the_medium_limit("model-16b")]
    #[case::large("llama-v3p3-70b-instruct")]
    #[case::small_mixture("mixtral-8x7b-instruct")]
    #[case::large_mixture("mixtral-8x22b-instruct")]
    #[case::mixture_past_every_tier("giant-16x22b")]
    #[case::upper_case("Qwen2p5-Coder-32B")]
    #[case::no_size("accounts/fireworks/models/deepseek-v3")]
    #[case::digits_without_a_unit("model-2024-08")]
    fn fireworks_models_bill_under_their_size_tier(#[case] model: &str) {
        assert_eq!(
            fireworks_category(model, &FIREWORKS),
            python("fireworks_ai", model)
        );
    }

    #[rstest]
    #[case::small("together_ai/llama-3b", false)]
    #[case::at_a_limit("together_ai/model-8b", false)]
    #[case::medium("togethercomputer/llama-2-13b-chat", false)]
    #[case::large("together_ai/Meta-Llama-3.1-70B-Instruct", false)]
    #[case::largest_tier("together_ai/model-110b", false)]
    #[case::past_every_tier("together_ai/model-405b", false)]
    #[case::no_size("together_ai/Mixtral-Instruct", false)]
    #[case::small_embedding("together_ai/bert-110m", true)]
    #[case::large_embedding("together_ai/bge-335m", true)]
    #[case::embedding_past_every_tier("together_ai/e5-560m", true)]
    #[case::embedding_without_a_size("together_ai/bge-large", true)]
    fn together_models_bill_under_their_size_tier(#[case] model: &str, #[case] embedding: bool) {
        let provider = match embedding {
            true => "together_ai_embedding",
            false => "together_ai",
        };
        assert_eq!(
            together_category(model, embedding, &TOGETHER).map_or(model.to_lowercase(), Into::into),
            python(provider, model)
        );
    }
}
