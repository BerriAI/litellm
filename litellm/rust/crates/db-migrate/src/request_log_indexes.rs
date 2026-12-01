//! The request-log indexes built after the migrations instead of by one: a plain `CREATE INDEX` blocks writes for
//! the whole build, and `CREATE INDEX CONCURRENTLY` is refused on a partitioned parent. Names match what Prisma
//! derives from the `@@index` declarations in schema.prisma, so an index a database already has is never rebuilt.

use std::time::Duration;

use sha2::{Digest, Sha256};

const IDENTIFIER_MAX_BYTES: usize = 63;
const DIGEST_LENGTH: usize = 8;
const RETRY_BASE: Duration = Duration::from_millis(250);
const RETRY_MAX: Duration = Duration::from_secs(8);

const END_USER_RESTRICTED_PREDICATE: &str = "(blocked OR (budget_id IS NOT NULL) OR (allowed_model_region IS NOT NULL) \
     OR (default_model IS NOT NULL) OR (object_permission_id IS NOT NULL) OR (models <> '{}'::text[]))";

/// One index the migration job owns: its table, the exact Prisma index name, the quoted column list as written
/// after `ON <table>`, and the partial index predicate as PostgreSQL deparses it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestLogIndex {
    pub table: &'static str,
    pub name: &'static str,
    keys: &'static str,
    predicate: Option<&'static str>,
}

const fn index(table: &'static str, name: &'static str, keys: &'static str) -> RequestLogIndex {
    RequestLogIndex {
        table,
        name,
        keys,
        predicate: None,
    }
}

pub const REQUEST_LOG_INDEXES: [RequestLogIndex; 8] = [
    index(
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogs_api_key_startTime_idx",
        r#"("api_key", "startTime")"#,
    ),
    index(
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogs_litellm_call_id_idx",
        r#"("litellm_call_id")"#,
    ),
    index(
        "LiteLLM_DailyUserSpend",
        "LiteLLM_DailyUserSpend_api_key_date_idx",
        r#"("api_key", "date")"#,
    ),
    RequestLogIndex {
        predicate: Some(END_USER_RESTRICTED_PREDICATE),
        ..index(
            "LiteLLM_EndUserTable",
            "LiteLLM_EndUserTable_restricted_idx",
            r#"("user_id")"#,
        )
    },
    index(
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogs_session_id_idx",
        r#"("session_id")"#,
    ),
    index(
        "LiteLLM_SpendLogs",
        "LiteLLM_SpendLogs_startTime_request_id_idx",
        r#"("startTime", "request_id")"#,
    ),
    index(
        "LiteLLM_SpendLogToolIndex",
        "LiteLLM_SpendLogToolIndex_tool_name_start_time_idx",
        r#"("tool_name", "start_time")"#,
    ),
    index(
        "LiteLLM_SpendLogToolIndex",
        "LiteLLM_SpendLogToolIndex_start_time_idx",
        r#"("start_time")"#,
    ),
];

impl RequestLogIndex {
    /// What follows `ON <table>` in the `CREATE INDEX` statement.
    pub fn definition(&self) -> String {
        match self.predicate {
            Some(predicate) => format!("{} WHERE {predicate}", self.keys),
            None => self.keys.to_owned(),
        }
    }

    /// The indexed columns, in order.
    pub fn columns(&self) -> Vec<String> {
        self.keys
            .split('"')
            .skip(1)
            .step_by(2)
            .map(str::to_owned)
            .collect()
    }

    pub fn predicate(&self) -> Option<&'static str> {
        self.predicate
    }

    /// The child index name for one partition, built the way PostgreSQL names the children of a partitioned
    /// index, and cut to the 63-byte identifier limit with a digest of the full name.
    pub fn partition_index_name(&self, partition: &str) -> String {
        partition_index_name(self.table, self.name, partition)
    }
}

pub(crate) fn partition_index_name(table: &str, index: &str, partition: &str) -> String {
    let suffix = index
        .strip_prefix(table)
        .and_then(|rest| rest.strip_prefix('_'))
        .unwrap_or(index);
    let name = format!("{partition}_{suffix}");
    if name.len() <= IDENTIFIER_MAX_BYTES {
        return name;
    }
    let digest = &hex::encode(Sha256::digest(name.as_bytes()))[..DIGEST_LENGTH];
    let budget = IDENTIFIER_MAX_BYTES - DIGEST_LENGTH - 1;
    let end = (0..=budget)
        .rev()
        .find(|end| name.is_char_boundary(*end))
        .unwrap_or(0);
    format!("{}_{digest}", &name[..end])
}

/// How long to wait before the `attempt`th try of a DDL statement that timed out on its lock: doubling from
/// 250 ms, capped at 8 s, scaled by `jitter` in [0.5, 1.0]. The first attempt does not wait.
pub(crate) fn retry_delay(attempt: u32, jitter: f64) -> Duration {
    if attempt == 0 {
        return Duration::ZERO;
    }
    let doubled = RETRY_BASE.saturating_mul(1 << attempt.min(16));
    doubled.min(RETRY_MAX).mul_f64(jitter)
}

/// An index whose name marks the leftover of an interrupted `REINDEX CONCURRENTLY`, which is dropped rather
/// than rebuilt.
pub(crate) fn is_reindex_leftover(name: &str) -> bool {
    ["_ccnew", "_ccold"].iter().any(|marker| {
        name.rfind(marker).is_some_and(|start| {
            name[start + marker.len()..]
                .bytes()
                .all(|byte| byte.is_ascii_digit())
        })
    })
}

/// A PostgreSQL text array literal of `values`, for binding as `$n::text[]`.
pub(crate) fn text_array(values: &[String]) -> String {
    let quoted: Vec<String> = values
        .iter()
        .map(|value| format!("\"{}\"", value.replace('\\', "\\\\").replace('"', "\\\"")))
        .collect();
    format!("{{{}}}", quoted.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn named(name: &str) -> RequestLogIndex {
        REQUEST_LOG_INDEXES
            .into_iter()
            .find(|index| index.name == name)
            .unwrap()
    }

    #[rstest]
    fn writes_the_predicate_after_the_columns() {
        assert_eq!(
            named("LiteLLM_EndUserTable_restricted_idx").definition(),
            format!(r#"("user_id") WHERE {END_USER_RESTRICTED_PREDICATE}"#)
        );
        assert_eq!(
            named("LiteLLM_SpendLogs_session_id_idx").definition(),
            r#"("session_id")"#
        );
    }

    #[rstest]
    #[case::two_columns("LiteLLM_SpendLogs_api_key_startTime_idx", &["api_key", "startTime"], None)]
    #[case::partial("LiteLLM_EndUserTable_restricted_idx", &["user_id"], Some(END_USER_RESTRICTED_PREDICATE))]
    fn reads_columns_and_predicate_from_the_definition(
        #[case] name: &str,
        #[case] columns: &[&str],
        #[case] predicate: Option<&str>,
    ) {
        let found = named(name);
        assert_eq!(found.columns(), columns);
        assert_eq!(found.predicate(), predicate);
    }

    #[rstest]
    #[case::short(
        "LiteLLM_SpendLogs_p2026_01",
        "LiteLLM_SpendLogs_p2026_01_session_id_idx"
    )]
    #[case::long(
        "LiteLLM_SpendLogs_partition_for_the_whole_of_2026",
        "LiteLLM_SpendLogs_partition_for_the_whole_of_2026_sess_0adbed32"
    )]
    fn names_partition_indexes_within_the_identifier_limit(
        #[case] partition: &str,
        #[case] expected: &str,
    ) {
        let name = named("LiteLLM_SpendLogs_session_id_idx").partition_index_name(partition);
        assert_eq!(name, expected);
        assert!(name.len() <= IDENTIFIER_MAX_BYTES);
    }

    #[rstest]
    fn cuts_a_long_partition_name_on_a_character_boundary() {
        let name = partition_index_name("t", "t_idx", &"é".repeat(40));
        assert_eq!(name, format!("{}_b880368c", "é".repeat(27)));
    }

    #[rstest]
    #[case::first(0, 1.0, Duration::ZERO)]
    #[case::second(1, 1.0, Duration::from_millis(500))]
    #[case::third_half_jitter(2, 0.5, Duration::from_millis(500))]
    #[case::capped(9, 1.0, Duration::from_secs(8))]
    fn backs_off_with_a_cap(#[case] attempt: u32, #[case] jitter: f64, #[case] delay: Duration) {
        assert_eq!(retry_delay(attempt, jitter), delay);
    }

    #[rstest]
    #[case::new("LiteLLM_SpendLogs_session_id_idx_ccnew", true)]
    #[case::numbered("LiteLLM_SpendLogs_session_id_idx_ccold12", true)]
    #[case::plain("LiteLLM_SpendLogs_session_id_idx", false)]
    #[case::marker_mid_name("LiteLLM_ccnew_idx", false)]
    fn recognizes_reindex_leftovers(#[case] name: &str, #[case] leftover: bool) {
        assert_eq!(is_reindex_leftover(name), leftover);
    }

    #[rstest]
    fn quotes_each_text_array_element() {
        assert_eq!(
            text_array(&["api_key".into(), r#"we"ird\"#.into()]),
            r#"{"api_key","we\"ird\\"}"#
        );
    }
}
