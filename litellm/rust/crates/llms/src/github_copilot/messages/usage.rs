//! Copilot's cache counts, which it reports beside `usage` instead of in it.

use serde_json::{Map, Value};

const CACHE_READ: &str = "cache_read_input_tokens";
const CACHE_WRITE: &str = "cache_creation_input_tokens";

/// `usage` with the cache counts `copilot_usage` reports. A count `usage` already holds wins over
/// the reported one.
pub(super) fn with_cache_counts(usage: Value, copilot_usage: Option<&Value>) -> Value {
    let (Value::Object(fields), Some(rows)) = (
        &usage,
        copilot_usage
            .and_then(|reported| reported.get("token_details"))
            .and_then(Value::as_array),
    ) else {
        return usage;
    };
    let detail = |name: &str| fields.get("prompt_tokens_details")?.get(name);
    let counts = [
        (
            CACHE_READ,
            cache_count(
                rows,
                "cache_read",
                [fields.get(CACHE_READ), detail("cached_tokens"), None],
            ),
        ),
        (
            CACHE_WRITE,
            cache_count(
                rows,
                "cache_write",
                [
                    fields.get(CACHE_WRITE),
                    detail("cache_write_tokens"),
                    detail("cache_creation_tokens"),
                ],
            ),
        ),
    ];
    Value::Object(
        counts
            .into_iter()
            .fold(fields.clone(), |fields, (name, count)| match count {
                Some(count) => fields
                    .into_iter()
                    .filter(|(key, _)| key != name)
                    .chain([(name.to_owned(), Value::from(count))])
                    .collect::<Map<_, _>>(),
                None => fields,
            }),
    )
}

fn cache_count(rows: &[Value], token_type: &str, standard: [Option<&Value>; 3]) -> Option<u64> {
    let reported = rows.iter().find_map(|row| {
        (row.get("token_type")?.as_str() == Some(token_type))
            .then(|| row.get("token_count")?.as_u64())
            .flatten()
    })?;
    Some(
        standard
            .into_iter()
            .flatten()
            .find_map(Value::as_u64)
            .unwrap_or(reported),
    )
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case::both(
        json!({"input_tokens": 1}),
        json!([{"token_type": "cache_read", "token_count": 4}, {"token_type": "cache_write", "token_count": 9}]),
        json!({"input_tokens": 1, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 9})
    )]
    #[case::only_read(
        json!({"input_tokens": 1}),
        json!([{"token_type": "cache_read", "token_count": 4}]),
        json!({"input_tokens": 1, "cache_read_input_tokens": 4})
    )]
    #[case::a_standard_count_wins(
        json!({"cache_read_input_tokens": 0}),
        json!([{"token_type": "cache_read", "token_count": 4}]),
        json!({"cache_read_input_tokens": 0})
    )]
    #[case::a_prompt_detail_wins(
        json!({"prompt_tokens_details": {"cached_tokens": 2}}),
        json!([{"token_type": "cache_read", "token_count": 4}]),
        json!({"prompt_tokens_details": {"cached_tokens": 2}, "cache_read_input_tokens": 2})
    )]
    #[case::not_a_count(
        json!({"input_tokens": 1}),
        json!([{"token_type": "cache_read", "token_count": -1}, {"token_type": "cache_write", "token_count": "3"}]),
        json!({"input_tokens": 1})
    )]
    fn reported_cache_counts_join_the_usage(
        #[case] usage: Value,
        #[case] rows: Value,
        #[case] expected: Value,
    ) {
        let reported = json!({"token_details": rows});
        assert_eq!(with_cache_counts(usage, Some(&reported)), expected);
    }

    #[rstest]
    #[case::absent(None)]
    #[case::null(Some(Value::Null))]
    #[case::not_an_object(Some(json!([1])))]
    fn usage_without_a_report_is_untouched(#[case] reported: Option<Value>) {
        let usage = json!({"input_tokens": 1});
        assert_eq!(with_cache_counts(usage.clone(), reported.as_ref()), usage);
    }
}
