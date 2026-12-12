//! The failed calls the gateway counts for `LiteLLM_DailyRequestErrors`, as
//! `request_error_tracking.py` counts each failure row the proxy's spend writer is handed: by the
//! row's UTC day, key, team, user, model group, and status.
//!
//! The counts fold in memory, and each flush appends them to the Redis list the Python writer
//! drains into the table. Counts Redis refuses go back into the fold for the next flush.

use std::collections::HashMap;

use futures_util::future::BoxFuture;
use litellm_callbacks::{
    Activation, Callback, Field, FieldSet, Hook, HookInput, HookOutput, Manifest, Selection,
    Subscription, typed,
};
use litellm_redis_store::transaction_buffer::TransactionBuffer;
use parking_lot::Mutex;
use serde::Deserialize;

pub const NAME: &str = "request_errors";

/// `REQUEST_ERRORS_UNKNOWN_STATUS_CODE`.
const UNKNOWN_STATUS: i32 = 0;

fn manifest() -> Manifest {
    Manifest {
        selection: Selection {
            activation: Activation::Required,
            opt_out_by: Vec::new(),
            ..Selection::with_name(NAME)
        },
        subscriptions: vec![Subscription {
            reads: FieldSet::of(&[Field::SpendLogInput]),
            ..Subscription::on(Hook::PostCallFailure)
        }],
        has_request_state: false,
    }
}

/// `RequestErrorKey`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    date: String,
    api_key: String,
    team_id: String,
    user_id: String,
    model_group: String,
    status_code: i32,
}

/// What a failed call's spend log input tells its count.
#[derive(Deserialize)]
struct FailedCall {
    identity: Who,
    rows: Vec<Logged>,
}

#[derive(Deserialize)]
struct Who {
    token: Option<String>,
    team_id: Option<String>,
    user_id: Option<String>,
}

#[derive(Deserialize)]
struct Logged {
    row: Row,
}

#[derive(Deserialize)]
struct Row {
    start_time: Started,
    metadata: Metadata,
}

#[derive(Deserialize)]
struct Started {
    utc: String,
}

#[derive(Deserialize)]
struct Metadata {
    model_group: String,
    error_information: ErrorInformation,
}

#[derive(Deserialize)]
struct ErrorInformation {
    error_code: Option<String>,
}

impl FailedCall {
    /// What the call counts under, read from its final attempt's row. `None` for a call that
    /// logs no row.
    fn key(self) -> Option<Key> {
        let row = self.rows.into_iter().next()?.row;
        let (date, _) = row.start_time.utc.split_once('T')?;
        Some(Key {
            date: date.to_owned(),
            api_key: self.identity.token.unwrap_or_default(),
            team_id: self.identity.team_id.unwrap_or_default(),
            user_id: self.identity.user_id.unwrap_or_default(),
            model_group: row.metadata.model_group,
            status_code: row
                .metadata
                .error_information
                .error_code
                .and_then(|code| code.parse().ok())
                .filter(|code| (100..600).contains(code))
                .unwrap_or(UNKNOWN_STATUS),
        })
    }
}

/// `RequestErrorAccumulator` as a callback: the fold each failed call is counted into and each
/// flush drains.
pub struct RequestErrors {
    manifest: Manifest,
    counts: Mutex<HashMap<Key, i64>>,
}

impl Default for RequestErrors {
    fn default() -> Self {
        Self {
            manifest: manifest(),
            counts: Mutex::default(),
        }
    }
}

impl RequestErrors {
    fn count(&self, call: FailedCall) {
        if let Some(key) = call.key() {
            *self.counts.lock().entry(key).or_default() += 1;
        }
    }

    /// Appends the counts held to the request error list of `buffer`, keeping them when Redis
    /// refuses them.
    pub(crate) async fn flush(&self, buffer: &TransactionBuffer) {
        let counts = std::mem::take(&mut *self.counts.lock());
        let rows: Vec<_> = counts
            .iter()
            .map(|(key, count)| {
                (
                    key.date.clone(),
                    key.api_key.clone(),
                    key.team_id.clone(),
                    key.user_id.clone(),
                    key.model_group.clone(),
                    key.status_code,
                    *count,
                )
            })
            .collect();
        if let Err(error) = buffer.request_errors(&rows).await {
            tracing::warn!(%error, "Redis request error push failed");
            let mut held = self.counts.lock();
            for (key, count) in counts {
                *held.entry(key).or_default() += count;
            }
        }
    }
}

impl Callback for RequestErrors {
    type State = ();

    fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    fn handle<'a>(
        &'a self,
        input: &'a HookInput,
        _state: Option<&'a ()>,
    ) -> BoxFuture<'a, HookOutput> {
        Box::pin(async move {
            let Some(raw) = input.fields.get::<typed::SpendLogInput>()? else {
                return Ok(None);
            };
            match serde_json::from_value(raw) {
                Ok(call) => self.count(call),
                Err(error) => {
                    tracing::error!(%error, "the failed call's spend log input does not parse, so it is not counted");
                }
            }
            Ok(None)
        })
    }
}

#[cfg(test)]
mod tests {
    use futures_util::FutureExt;
    use jiff::Timestamp;
    use litellm_gateway_auth_core::record::Label;
    use litellm_gateway_inference::{
        CallType,
        record::{self, CallFailure, CallRecord, Charged},
    };
    use rstest::rstest;
    use serde_json::{Map, Value, json};

    use super::{super::fields, *};

    /// The day a call that the client left began on, and what the fields layer hands this
    /// callback of it, with the row's status replaced by `status` when one is given.
    fn left_by_its_client(status: Option<Value>) -> (String, HookInput) {
        let reads = manifest().subscriptions[0].reads;
        let (start, mut input) = record::scope(CallRecord::new(), async {
            record::write(|entries| {
                entries.call_type = Some(CallType::AnthropicMessages);
                entries.hold(Map::from_iter([("model".to_owned(), json!("claude"))]));
                entries.release();
                entries.charged = Charged {
                    key_hash: Some("hashed".to_owned()),
                    user_id: Some("user-1".to_owned()),
                    team: Some(Label {
                        id: "team-1".to_owned(),
                        alias: None,
                    }),
                    ..Charged::default()
                };
                entries.fail(CallFailure::ClientDisconnected, None);
                (
                    entries.start(),
                    fields::input(entries, Hook::PostCallFailure, reads, None),
                )
            })
        })
        .now_or_never()
        .flatten()
        .expect("a call record in scope");
        if let Some(status) = status {
            let mut document = input
                .fields
                .raw(Field::SpendLogInput)
                .expect("a declared read")
                .expect("a failure input")
                .clone();
            document["rows"][0]["row"]["metadata"]["error_information"]["error_code"] = status;
            input.fields.insert(Field::SpendLogInput, document);
        }
        let day = Timestamp::try_from(start)
            .expect("a timestamp")
            .strftime("%Y-%m-%d")
            .to_string();
        (day, input)
    }

    #[rstest]
    #[case::the_status_the_call_failed_with(None, 499)]
    #[case::a_provider_status(Some(json!("429")), 429)]
    #[case::no_status(Some(Value::Null), 0)]
    #[case::a_status_that_is_no_number(Some(json!("timeout")), 0)]
    #[case::a_status_no_response_carries(Some(json!("700")), 0)]
    fn a_failed_call_is_counted_under_its_day_key_team_user_model_and_status(
        #[case] status: Option<Value>,
        #[case] counted: i32,
    ) {
        let errors = RequestErrors::default();
        let (date, input) = left_by_its_client(status);
        let ran = [
            errors.handle(&input, None).now_or_never(),
            errors.handle(&input, None).now_or_never(),
        ];
        assert!(
            ran.iter().all(|ran| matches!(ran, Some(Ok(None)))),
            "{ran:?}"
        );
        let key = Key {
            date,
            api_key: "hashed".to_owned(),
            team_id: "team-1".to_owned(),
            user_id: "user-1".to_owned(),
            model_group: "claude".to_owned(),
            status_code: counted,
        };
        assert_eq!(*errors.counts.lock(), HashMap::from([(key, 2)]));
    }
}
