//! A Messages stream's usage, folded from the `usage` its events report. `message_start` reports the prompt side and a
//! placeholder output count, and each later event states what it knows by then. Pricing, cost injection, logging, and
//! the token counters all read a stream's usage through this fold, so they cannot disagree on what the stream used

use litellm_llms_types::formats::messages::{
    CacheCreationUsage, MessagesOutputTokensDetails, MessagesUsage, ServerToolUsage,
};
use serde_json::{Map, Value};

/// A count the provider knows when the stream starts. A later event that sends null or 0 for it, or leaves it out,
/// does not carry it, as some gateways send such placeholders, so the count an earlier event reported stands
pub fn prompt_count(later: Option<u64>, earlier: Option<u64>) -> Option<u64> {
    later.filter(|count| *count > 0).or(earlier)
}

/// A count that is final only when the stream ends, so the latest one an event states stands, 0 included
pub fn output_count(later: Option<u64>, earlier: Option<u64>) -> Option<u64> {
    later.or(earlier)
}

/// The fields the format's type does not name, a later event's over an earlier one's unless it sends null
fn unnamed(later: Map<String, Value>, earlier: Map<String, Value>) -> Map<String, Value> {
    earlier
        .into_iter()
        .chain(later.into_iter().filter(|(_, value)| !value.is_null()))
        .collect()
}

fn both<T>(later: Option<T>, earlier: Option<T>, over: fn(T, T) -> T) -> Option<T> {
    match (later, earlier) {
        (Some(later), Some(earlier)) => Some(over(later, earlier)),
        (later, earlier) => later.or(earlier),
    }
}

fn cache_creation_over(
    later: CacheCreationUsage,
    earlier: CacheCreationUsage,
) -> CacheCreationUsage {
    CacheCreationUsage {
        ephemeral_1h_input_tokens: prompt_count(
            later.ephemeral_1h_input_tokens,
            earlier.ephemeral_1h_input_tokens,
        ),
        ephemeral_5m_input_tokens: prompt_count(
            later.ephemeral_5m_input_tokens,
            earlier.ephemeral_5m_input_tokens,
        ),
        extra: unnamed(later.extra, earlier.extra),
    }
}

fn server_tool_use_over(later: ServerToolUsage, earlier: ServerToolUsage) -> ServerToolUsage {
    ServerToolUsage {
        web_search_requests: output_count(later.web_search_requests, earlier.web_search_requests),
        web_fetch_requests: output_count(later.web_fetch_requests, earlier.web_fetch_requests),
        extra: unnamed(later.extra, earlier.extra),
    }
}

fn output_details_over(
    later: MessagesOutputTokensDetails,
    earlier: MessagesOutputTokensDetails,
) -> MessagesOutputTokensDetails {
    MessagesOutputTokensDetails {
        thinking_tokens: output_count(later.thinking_tokens, earlier.thinking_tokens),
        extra: unnamed(later.extra, earlier.extra),
    }
}

/// The usage a stream is at once an event reports `later` after its events so far added up to `earlier`
pub fn over(later: MessagesUsage, earlier: MessagesUsage) -> MessagesUsage {
    MessagesUsage {
        input_tokens: prompt_count(later.input_tokens, earlier.input_tokens),
        output_tokens: output_count(later.output_tokens, earlier.output_tokens),
        cache_creation_input_tokens: prompt_count(
            later.cache_creation_input_tokens,
            earlier.cache_creation_input_tokens,
        ),
        cache_read_input_tokens: prompt_count(
            later.cache_read_input_tokens,
            earlier.cache_read_input_tokens,
        ),
        server_tool_use: both(
            later.server_tool_use,
            earlier.server_tool_use,
            server_tool_use_over,
        ),
        cache_creation: both(
            later.cache_creation,
            earlier.cache_creation,
            cache_creation_over,
        ),
        output_tokens_details: both(
            later.output_tokens_details,
            earlier.output_tokens_details,
            output_details_over,
        ),
        service_tier: later.service_tier.or(earlier.service_tier),
        inference_geo: later.inference_geo.or(earlier.inference_geo),
        speed: later.speed.or(earlier.speed),
        iterations: later.iterations.or(earlier.iterations),
        extra: unnamed(later.extra, earlier.extra),
    }
}

/// The ways a stream's last `message_delta` states its usage, for every reader of a stream's usage to be tested on
#[cfg(any(test, feature = "test-support"))]
pub mod testing {
    use serde_json::{Map, Value, json};

    /// A stream that starts on [`started`] and whose last `message_delta` reports `last`, `None` for a stream cut
    /// before it, ends on the usage `ends_on`
    #[derive(Clone, Debug)]
    pub struct FinalShape {
        pub name: &'static str,
        pub last: Option<Map<String, Value>>,
        pub ends_on: Map<String, Value>,
    }

    fn fields(value: Value) -> Map<String, Value> {
        match value {
            Value::Object(fields) => fields,
            _ => Map::new(),
        }
    }

    /// The usage every shape's `message_start` reports: a prompt with a 1 hour cache write and a cache read, and the
    /// placeholder output count
    pub fn started() -> Map<String, Value> {
        fields(json!({
            "input_tokens": 621,
            "output_tokens": 1,
            "cache_creation_input_tokens": 300,
            "cache_read_input_tokens": 7000,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 300}
        }))
    }

    fn ending(input_tokens: u64, output_tokens: u64) -> Map<String, Value> {
        fields(json!({
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_creation_input_tokens": 300,
            "cache_read_input_tokens": 7000,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 300}
        }))
    }

    pub fn final_shapes() -> Vec<FinalShape> {
        let shape = |name, last: Value, ends_on| FinalShape {
            name,
            last: Some(fields(last)),
            ends_on,
        };
        vec![
            shape("omitted", json!({"output_tokens": 20}), ending(621, 20)),
            shape(
                "null",
                json!({
                    "input_tokens": null, "output_tokens": 20,
                    "cache_creation_input_tokens": null, "cache_read_input_tokens": null
                }),
                ending(621, 20),
            ),
            shape(
                "zero",
                json!({
                    "input_tokens": 0, "output_tokens": 20,
                    "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0
                }),
                ending(621, 20),
            ),
            shape("restated", Value::Object(ending(621, 20)), ending(621, 20)),
            shape(
                "restated_with_a_larger_input",
                Value::Object(ending(900, 20)),
                ending(900, 20),
            ),
            shape(
                "partly_restated",
                json!({"input_tokens": 621, "output_tokens": 20, "cache_read_input_tokens": 0}),
                ending(621, 20),
            ),
            shape(
                "input_restated_with_null_cache_counts",
                json!({
                    "input_tokens": 621, "output_tokens": 20,
                    "cache_creation_input_tokens": null, "cache_read_input_tokens": null
                }),
                ending(621, 20),
            ),
            shape(
                "cache_creation_split_zeroed",
                json!({
                    "output_tokens": 20,
                    "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}
                }),
                ending(621, 20),
            ),
            shape("no_output", json!({"output_tokens": 0}), ending(621, 0)),
            FinalShape {
                name: "cut_before_the_last_usage",
                last: None,
                ends_on: started(),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::{Map, Value, json};

    use super::testing::{final_shapes, started};
    use super::*;

    fn typed(usage: Map<String, Value>) -> MessagesUsage {
        serde_json::from_value(Value::Object(usage)).unwrap()
    }

    #[rstest]
    fn a_stream_ends_on_the_usage_its_final_shape_says() {
        for shape in final_shapes() {
            let ended = match shape.last {
                Some(last) => over(typed(last), typed(started())),
                None => typed(started()),
            };
            assert_eq!(ended, typed(shape.ends_on), "{}", shape.name);
        }
    }

    #[rstest]
    fn a_later_event_states_the_output_side_and_what_the_type_does_not_name() {
        let earlier = json!({
            "input_tokens": 5, "output_tokens": 1, "service_tier": "standard", "vendor_count": 1,
            "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}
        });
        let later = json!({
            "output_tokens": 9, "service_tier": "priority", "vendor_count": 2, "vendor_note": null,
            "server_tool_use": {"web_search_requests": 2},
            "output_tokens_details": {"thinking_tokens": 4}
        });
        assert_eq!(
            json!(over(
                serde_json::from_value(later).unwrap(),
                serde_json::from_value(earlier).unwrap()
            )),
            json!({
                "input_tokens": 5, "output_tokens": 9, "service_tier": "priority", "vendor_count": 2,
                "server_tool_use": {"web_search_requests": 2, "web_fetch_requests": 0},
                "output_tokens_details": {"thinking_tokens": 4}
            })
        );
    }
}
