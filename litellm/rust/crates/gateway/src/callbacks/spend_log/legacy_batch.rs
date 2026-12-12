//! Legacy Messages charges for the Python spend writer's balance and daily transaction lists.
//!
//! The Python drain pops a fixed number of entries from each list per pass, so a gateway pass
//! appends one entry per list as a Python pod does, never one per request.

use std::collections::{BTreeMap, btree_map::Entry};

use litellm_redis_store::transaction_buffer::{LegacySpendBatch, Queue, TransactionBuffer};
use litellm_spend_log_writer::{
    QueuedSpendLog, SpendLogWriter,
    ledger::LedgerStore,
    legacy::{self, AttributedRow, BalanceEntity, DailyAttribution, LegacyEntries},
};
use serde_json::json;

use super::PASS_ROWS;

fn queue(attribution: &DailyAttribution) -> Queue {
    match attribution {
        DailyAttribution::User { .. } => Queue::DailyUser,
        DailyAttribution::Team { .. } => Queue::DailyTeam,
        DailyAttribution::Org { .. } => Queue::DailyOrg,
        DailyAttribution::EndUser { .. } => Queue::DailyEndUser,
        DailyAttribution::Agent { .. } => Queue::DailyAgent,
        DailyAttribution::Tag { .. } => Queue::DailyTag,
    }
}

/// The spend and the entries of `entry`'s legacy charge. An entry with none, or one whose daily
/// rows cannot be keyed, is logged and left out, since no retry would deliver it.
fn charged(entry: &QueuedSpendLog) -> Option<(f64, LegacyEntries)> {
    let Some(charge) = entry.legacy() else {
        tracing::error!(
            request_id = entry.request_id(),
            "Spend tracking - dropping a spend entry that carries no legacy charge"
        );
        return None;
    };
    let spend = charge.daily.as_ref().map_or(0.0, |daily| daily.row.spend);
    match charge.clone().entries() {
        Ok(entries) => Some((spend, entries)),
        Err(error) => {
            tracing::error!(
                request_id = entry.request_id(),
                %error,
                "Spend tracking - dropping a legacy charge whose daily rows cannot be keyed"
            );
            None
        }
    }
}

/// What the charges of `rows` append to each list: their balance postings summed in one map,
/// their daily rows summed by key in one map per table, and each row's spend log when
/// `keep_logs`.
fn entries(rows: &[QueuedSpendLog], keep_logs: bool) -> Vec<(Queue, String)> {
    let mut postings: Vec<(BalanceEntity, String, f64)> = Vec::new();
    let mut daily: BTreeMap<Queue, BTreeMap<String, AttributedRow>> = BTreeMap::new();
    for (spend, charge) in rows.iter().filter_map(charged) {
        postings.extend(
            charge
                .balances
                .into_iter()
                .map(|(entity, id)| (entity, id, spend)),
        );
        for row in charge.daily {
            match daily
                .entry(queue(&row.attribution))
                .or_default()
                .entry(row.key)
            {
                Entry::Occupied(mut held) => held.get_mut().absorb(&row.row),
                Entry::Vacant(slot) => {
                    slot.insert(row.row);
                }
            }
        }
    }
    let balances = (!postings.is_empty()).then(|| {
        (
            Queue::Balances,
            json!(legacy::balances(postings)).to_string(),
        )
    });
    let logs = rows
        .iter()
        .filter(|_| keep_logs)
        .filter_map(QueuedSpendLog::row)
        .map(|row| (Queue::SpendLogs, json!(row).to_string()));
    balances
        .into_iter()
        .chain(
            daily
                .into_iter()
                .map(|(queue, rows)| (queue, json!(rows).to_string())),
        )
        .chain(logs)
        .collect()
}

/// Where a batch is published, which a test replaces.
trait Lists: Sync {
    type Refused;

    /// Publishes `batch` and leaves in it only what a retry owes.
    fn publish(
        &self,
        batch: &mut LegacySpendBatch,
    ) -> impl Future<Output = Result<(), Self::Refused>> + Send;
}

impl Lists for TransactionBuffer {
    type Refused = litellm_redis_store::Error;

    async fn publish(&self, batch: &mut LegacySpendBatch) -> Result<(), Self::Refused> {
        self.publish_legacy_owed(batch).await
    }
}

/// What a refused publish left of its batch, retried under the same delivery ID before another is
/// built. A list Redis confirmed is not sent again, and with scripting a receipt keeps a list
/// whose answer was lost from taking its values twice.
#[derive(Default)]
struct Unsent(tokio::sync::Mutex<Option<LegacySpendBatch>>);

impl Unsent {
    /// Publishes the batch held, then each batch `next` builds, until `next` has none or
    /// `lists` refuses one.
    async fn deliver<L: Lists>(
        &self,
        mut next: impl FnMut() -> Option<LegacySpendBatch> + Send,
        lists: &L,
    ) -> Result<(), L::Refused> {
        let mut unsent = self.0.lock().await;
        loop {
            if unsent.is_none() {
                *unsent = next();
            }
            let Some(batch) = unsent.as_mut() else {
                return Ok(());
            };
            if !batch.is_empty() {
                lists.publish(batch).await?;
            }
            *unsent = None;
        }
    }
}

/// The Redis lists the Python spend writer drains.
pub(super) struct LegacyQueues {
    buffer: TransactionBuffer,
    unsent: Unsent,
}

impl LegacyQueues {
    pub(super) fn new(buffer: TransactionBuffer) -> Self {
        Self {
            buffer,
            unsent: Unsent::default(),
        }
    }

    pub(super) fn buffer(&self) -> &TransactionBuffer {
        &self.buffer
    }

    /// Publishes one batch for each [`PASS_ROWS`] rows `writer` holds until it holds none. A
    /// batch Redis refuses stays for the next call.
    pub(super) async fn deliver<S: LedgerStore>(
        &self,
        writer: &SpendLogWriter<S>,
        keep_logs: bool,
    ) -> Result<(), litellm_redis_store::Error> {
        self.unsent
            .deliver(
                || {
                    (!writer.is_empty()).then(|| {
                        LegacySpendBatch::fresh(entries(&writer.take(PASS_ROWS), keep_logs))
                    })
                },
                &self.buffer,
            )
            .await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use litellm_spend_log_writer::legacy::{BalanceTargets, DailyCharge, LegacyCharge};
    use rstest::rstest;
    use serde_json::{Value, json};

    use super::*;

    fn charge(spend: f64) -> LegacyCharge {
        let daily: DailyCharge = serde_json::from_value(json!({
            "row": {
                "date": "2026-12-07", "api_key": "hashed", "model": "claude", "model_group": "claude",
                "mcp_namespaced_tool_name": null, "custom_llm_provider": "anthropic", "endpoint": null,
                "prompt_tokens": 10, "completion_tokens": 5, "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0, "compression_saved_tokens": 0,
                "compression_savings_spend": 0.0, "prompt_caching_savings_spend": 0.0,
                "gateway_injected_caching_savings_spend": 0.0, "spend": spend,
                "api_requests": 1, "successful_requests": 1, "failed_requests": 0,
            },
            "attributions": [{"table": "user", "id": "user-1"}],
        }))
        .expect("a daily charge");
        LegacyCharge {
            targets: BalanceTargets {
                api_key: Some("hashed".to_owned()),
                ..BalanceTargets::default()
            },
            daily: Some(daily),
        }
    }

    fn posted(rows: &[QueuedSpendLog], keep_logs: bool) -> Vec<(&'static str, Value)> {
        entries(rows, keep_logs)
            .into_iter()
            .map(|(queue, entry)| (queue.into(), serde_json::from_str(&entry).expect("JSON")))
            .collect()
    }

    #[rstest]
    fn the_charges_of_a_pass_post_one_summed_entry_per_list() {
        let rows = [
            super::super::tests::row("first").with_legacy(charge(0.25)),
            super::super::tests::row("second").with_legacy(charge(0.5)),
        ];
        let posted = posted(&rows, false);
        let [(balances, totals), (daily, days)] = posted.as_slice() else {
            panic!("one balance entry and one daily entry, got {posted:?}");
        };
        let day = days
            .as_object()
            .and_then(|days| days.values().next())
            .expect("a daily row");
        assert_eq!(
            (
                *balances,
                &totals["key_list_transactions"]["hashed"],
                *daily,
                days.as_object().map(serde_json::Map::len),
                &day["spend"],
                &day["api_requests"],
                &day["prompt_tokens"],
            ),
            (
                "litellm_spend_update_buffer",
                &json!(0.75),
                "litellm_daily_spend_update_buffer",
                Some(1),
                &json!(0.75),
                &json!(2),
                &json!(20),
            )
        );
    }

    #[rstest]
    #[case::logs_kept(true, vec!["first", "second"])]
    #[case::logs_off(false, vec![])]
    fn each_row_posts_its_own_spend_log_when_logs_are_kept(
        #[case] keep_logs: bool,
        #[case] logged: Vec<&str>,
    ) {
        let rows = [
            super::super::tests::row("first").with_legacy(charge(0.25)),
            super::super::tests::row("second").with_legacy(charge(0.5)),
        ];
        let logs: Vec<_> = posted(&rows, keep_logs)
            .into_iter()
            .filter(|(queue, _)| *queue == "litellm_spend_logs_buffer")
            .map(|(_, row)| row["request_id"].clone())
            .collect();
        assert_eq!(logs, logged);
    }

    #[rstest]
    fn a_row_without_a_legacy_charge_posts_no_charge() {
        assert_eq!(
            posted(&[super::super::tests::row("uncharged")], false),
            vec![]
        );
    }

    /// Lists that count the batches they took, and refuse every one while `down`.
    #[derive(Default)]
    struct Counted {
        down: AtomicBool,
        published: AtomicUsize,
    }

    impl Lists for Counted {
        type Refused = ();

        async fn publish(&self, _: &mut LegacySpendBatch) -> Result<(), ()> {
            if self.down.load(Ordering::SeqCst) {
                return Err(());
            }
            self.published.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[rstest]
    #[tokio::test]
    async fn a_batch_redis_refuses_is_sent_again_before_the_next_one() {
        let unsent = Unsent::default();
        let lists = Counted::default();
        let waiting = AtomicUsize::new(2);
        let next = || {
            waiting
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                    left.checked_sub(1)
                })
                .ok()
                .map(|_| LegacySpendBatch::fresh([(Queue::Balances, "{}".to_owned())]))
        };
        lists.down.store(true, Ordering::SeqCst);
        let refused = unsent.deliver(next, &lists).await;
        let left = waiting.load(Ordering::SeqCst);
        lists.down.store(false, Ordering::SeqCst);
        let sent = unsent.deliver(next, &lists).await;
        assert_eq!(
            (
                refused,
                left,
                sent,
                lists.published.load(Ordering::SeqCst),
                waiting.load(Ordering::SeqCst)
            ),
            (Err(()), 1, Ok(()), 2, 0)
        );
    }
}
