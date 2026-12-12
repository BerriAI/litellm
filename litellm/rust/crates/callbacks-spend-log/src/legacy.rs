//! One written row as the legacy spend writer's balance and daily queues hold it, for a writer
//! that delivers there instead of to the ledger.

use litellm_spend_log_row::{SpendLogRow, SpendLogStatus};
use litellm_spend_log_writer::legacy::{
    BalanceTargets, DailyAttribution, DailyCharge, DailyCounts, DailyRow, LegacyCharge,
};
use serde::Deserialize;

/// The cache token counts of the row's `usage_object`, in either shape a provider reports them.
#[derive(Default, Deserialize)]
#[serde(default)]
struct Metadata {
    usage_object: Option<Usage>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Usage {
    cache_read_input_tokens: Option<i64>,
    cache_creation_input_tokens: Option<i64>,
    prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(default)]
struct PromptTokensDetails {
    cached_tokens: Option<i64>,
    cache_write_tokens: Option<i64>,
    cache_creation_tokens: Option<i64>,
}

impl Usage {
    fn cache_read(&self) -> i64 {
        self.cache_read_input_tokens
            .filter(|tokens| *tokens != 0)
            .or(self.prompt_tokens_details.unwrap_or_default().cached_tokens)
            .unwrap_or_default()
    }

    fn cache_creation(&self) -> i64 {
        let details = self.prompt_tokens_details.unwrap_or_default();
        self.cache_creation_input_tokens
            .filter(|tokens| *tokens != 0)
            .or(details.cache_write_tokens)
            .or(details.cache_creation_tokens)
            .unwrap_or_default()
    }
}

/// `row` charged `spend` to `targets`, with a daily row for its user and team and for each
/// organization, agent, end user and tag it names.
pub(crate) fn charge(row: &SpendLogRow, spend: f64, targets: BalanceTargets) -> LegacyCharge {
    let usage = serde_json::from_str::<Metadata>(&row.metadata)
        .unwrap_or_default()
        .usage_object
        .unwrap_or_default();
    let successful = row.status == SpendLogStatus::Success;
    let DailyCounts {
        api_requests,
        successful_requests,
        failed_requests,
        total_response_time_ms,
        timed_requests,
    } = DailyCounts::new(
        true,
        successful,
        row.request_duration_ms.filter(|ms| successful && *ms >= 0),
    );
    let attributions = [
        Some(DailyAttribution::User {
            id: Some(row.user.clone()),
        }),
        Some(DailyAttribution::Team {
            id: row.team_id.clone(),
        }),
        targets
            .organization_id
            .clone()
            .map(|id| DailyAttribution::Org { id }),
        row.agent_id
            .clone()
            .filter(|id| !id.is_empty())
            .map(|id| DailyAttribution::Agent { id }),
        (!row.end_user.is_empty()).then(|| DailyAttribution::EndUser {
            id: row.end_user.clone(),
        }),
    ]
    .into_iter()
    .flatten()
    .chain(
        targets
            .tags
            .iter()
            .enumerate()
            .filter(|(seen, tag)| !targets.tags[..*seen].contains(tag))
            .map(|(_, tag)| DailyAttribution::Tag {
                id: tag.clone(),
                request_id: Some(row.request_id.clone()),
            }),
    )
    .collect();
    LegacyCharge {
        daily: Some(DailyCharge {
            row: DailyRow {
                date: row
                    .start_time
                    .split('T')
                    .next()
                    .unwrap_or_default()
                    .to_owned(),
                api_key: row.api_key.clone(),
                model: Some(row.model.clone()),
                model_group: Some(row.model_group.clone()),
                mcp_namespaced_tool_name: row.mcp_namespaced_tool_name.clone(),
                custom_llm_provider: Some(row.custom_llm_provider.clone()),
                endpoint: None,
                prompt_tokens: row.prompt_tokens,
                completion_tokens: row.completion_tokens,
                cache_read_input_tokens: usage.cache_read(),
                cache_creation_input_tokens: usage.cache_creation(),
                compression_saved_tokens: 0,
                compression_savings_spend: 0.0,
                prompt_caching_savings_spend: 0.0,
                gateway_injected_caching_savings_spend: 0.0,
                autorouter_savings_spend: 0.0,
                guardrail_spend: 0.0,
                customer_margin_spend: 0.0,
                spend,
                api_requests,
                successful_requests,
                failed_requests,
                total_response_time_ms,
                timed_requests,
            },
            attributions,
        }),
        targets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use litellm_spend_log_writer::legacy::{BalanceEntity, LegacyEntries};
    use rstest::rstest;
    use serde_json::json;

    fn row(overrides: serde_json::Value) -> SpendLogRow {
        let mut row = json!({
            "request_id": "req",
            "call_type": "anthropic_messages",
            "api_key": "hashed",
            "spend": 0.5,
            "total_tokens": 3,
            "prompt_tokens": 1,
            "completion_tokens": 2,
            "startTime": "2026-11-02T12:00:00+00:00",
            "endTime": "2026-11-02T12:00:01+00:00",
            "completionStartTime": null,
            "model": "claude",
            "model_id": "deployment",
            "model_group": "group",
            "mcp_namespaced_tool_name": null,
            "agent_id": null,
            "billing_agent_id": null,
            "api_base": "https://example.test",
            "user": "user",
            "metadata": "{}",
            "cache_hit": "False",
            "cache_key": "Cache OFF",
            "request_tags": "[]",
            "team_id": "",
            "organization_id": "",
            "end_user": "",
            "requester_ip_address": null,
            "custom_llm_provider": "anthropic",
            "messages": "[]",
            "response": "{}",
            "proxy_server_request": "{}",
            "session_id": null,
            "request_duration_ms": 1000,
            "status": "success",
            "litellm_call_id": null,
        });
        row.as_object_mut()
            .unwrap()
            .extend(overrides.as_object().unwrap().clone());
        serde_json::from_value(row).unwrap()
    }

    fn entries(row: &SpendLogRow, targets: BalanceTargets) -> LegacyEntries {
        charge(row, 0.5, targets).entries().unwrap()
    }

    #[rstest]
    #[case::anthropic(
        json!({"cache_read_input_tokens": 40, "cache_creation_input_tokens": 15}),
        (40, 15)
    )]
    #[case::openai_details(
        json!({"cache_read_input_tokens": 0, "prompt_tokens_details": {"cached_tokens": 7, "cache_write_tokens": 3}}),
        (7, 3)
    )]
    #[case::cache_creation_details(
        json!({"prompt_tokens_details": {"cache_creation_tokens": 9}}),
        (0, 9)
    )]
    #[case::no_cache(json!({"prompt_tokens": 1}), (0, 0))]
    #[case::no_usage(json!(null), (0, 0))]
    fn the_daily_row_counts_cache_tokens_in_either_usage_shape(
        #[case] usage: serde_json::Value,
        #[case] cached: (i64, i64),
    ) {
        let metadata = json!({"usage_object": usage}).to_string();
        let charged = charge(
            &row(json!({"metadata": metadata})),
            0.5,
            BalanceTargets::default(),
        );
        let daily = charged.daily.unwrap().row;
        assert_eq!(
            (
                daily.cache_read_input_tokens,
                daily.cache_creation_input_tokens
            ),
            cached
        );
    }

    #[rstest]
    #[case::success(json!({"status": "success"}), (1, 0, 1000, 1))]
    #[case::failure(json!({"status": "failure"}), (0, 1, 0, 0))]
    #[case::untimed(json!({"request_duration_ms": null}), (1, 0, 0, 0))]
    fn the_daily_row_counts_the_request_and_times_a_success(
        #[case] overrides: serde_json::Value,
        #[case] counts: (i32, i32, i64, i32),
    ) {
        let daily = charge(&row(overrides), 0.5, BalanceTargets::default())
            .daily
            .unwrap()
            .row;
        assert_eq!(
            (
                daily.api_requests,
                daily.spend,
                daily.date.as_str(),
                (
                    daily.successful_requests,
                    daily.failed_requests,
                    daily.total_response_time_ms,
                    daily.timed_requests
                )
            ),
            (1, 0.5, "2026-11-02", counts)
        );
    }

    #[rstest]
    #[case::a_key_alone(json!({}), BalanceTargets::default(), &["user", "team"])]
    #[case::every_association(
        json!({"agent_id": "agent", "end_user": "customer", "team_id": "team"}),
        BalanceTargets {
            organization_id: Some("org".to_owned()),
            tags: vec!["prod".to_owned(), "canary".to_owned()],
            ..BalanceTargets::default()
        },
        &["user", "team", "org", "agent", "end_user", "tag", "tag"]
    )]
    #[case::an_unnamed_agent(json!({"agent_id": ""}), BalanceTargets::default(), &["user", "team"])]
    #[case::a_tag_named_twice(
        json!({}),
        BalanceTargets {
            tags: vec!["User-Agent: curl".to_owned(), "User-Agent: curl".to_owned()],
            ..BalanceTargets::default()
        },
        &["user", "team", "tag"]
    )]
    fn a_row_is_attributed_in_the_table_of_each_association_it_names(
        #[case] overrides: serde_json::Value,
        #[case] targets: BalanceTargets,
        #[case] tables: &[&str],
    ) {
        let found: Vec<&'static str> = entries(&row(overrides), targets)
            .daily
            .iter()
            .map(|entry| (&entry.attribution).into())
            .collect();
        assert_eq!(found, tables);
    }

    #[rstest]
    fn the_charge_posts_to_the_targets_it_was_given() {
        let targets = BalanceTargets {
            api_key: Some("hashed".to_owned()),
            project_id: Some("project".to_owned()),
            model_access_groups: vec!["group".to_owned()],
            ..BalanceTargets::default()
        };
        assert_eq!(
            entries(&row(json!({})), targets).balances,
            vec![
                (BalanceEntity::Key, "hashed".to_owned()),
                (BalanceEntity::Project, "project".to_owned()),
                (BalanceEntity::ModelAccessGroup, "group".to_owned()),
            ]
        );
    }
}
