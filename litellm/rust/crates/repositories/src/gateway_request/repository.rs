//! The gateway request repository: adds the request counts the gateway folds at its edge onto
//! `LiteLLM_DailyGatewayRequests`, and the failed ones by status code onto
//! `LiteLLM_DailyGatewayFailedRequests`, the tables the admin UI reads successful gateway
//! requests from.

use std::collections::BTreeMap;

use litellm_db::Call;

use super::queries::{self, FailedColumns, TotalColumns};
use crate::database::DefaultSchema;
use crate::{Database, Side};

const COMMIT_GATEWAY_REQUESTS: Call = Call {
    call_type: "commit_gateway_requests",
    table: Some("LiteLLM_DailyGatewayRequests"),
    operation: None,
};

/// The requests to one route of one category on one UTC date that answered `status_code`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct GatewayRequestCount {
    pub date: String,
    pub category: String,
    pub route: String,
    pub status_code: Option<i32>,
    pub successful_requests: i64,
    pub failed_requests: i64,
}

/// Writes `LiteLLM_DailyGatewayRequests` and `LiteLLM_DailyGatewayFailedRequests`.
pub struct GatewayRequestRepository {
    database: Database,
}

impl GatewayRequestRepository {
    pub fn new(database: Database) -> Self {
        Self { database }
    }

    /// Adds `counts` onto the stored rows in one statement on the writer. No counts is no round
    /// trip.
    pub async fn increment(&self, counts: &[GatewayRequestCount]) -> Result<(), litellm_db::Error> {
        if counts.is_empty() {
            return Ok(());
        }
        let (failed, totals) = (failed_columns(counts), total_columns(counts)?);
        self.database
            .run(COMMIT_GATEWAY_REQUESTS, || {
                self.database
                    .query(Side::Writer, DefaultSchema::SearchPath, async |db| {
                        queries::increment_gateway_requests(db, &failed, &totals).await
                    })
            })
            .await
    }
}

fn total_columns(counts: &[GatewayRequestCount]) -> Result<TotalColumns, sqlx::Error> {
    fn add(left: i64, right: i64) -> Result<i64, sqlx::Error> {
        left.checked_add(right)
            .ok_or_else(|| sqlx::Error::InvalidArgument("gateway request count overflow".into()))
    }

    let mut totals = BTreeMap::new();
    for count in counts {
        let entry = totals
            .entry((&count.date, &count.category, &count.route))
            .or_insert((0, 0));
        entry.0 = add(entry.0, count.successful_requests)?;
        entry.1 = add(entry.1, count.failed_requests)?;
    }
    let mut columns = TotalColumns::default();
    for ((date, category, route), (successful, failed)) in totals {
        columns.dates.push(date.clone());
        columns.categories.push(category.clone());
        columns.routes.push(route.clone());
        columns.successful_requests.push(successful);
        columns.failed_requests.push(failed);
    }
    Ok(columns)
}

fn failed_columns(counts: &[GatewayRequestCount]) -> FailedColumns {
    let mut failed = counts
        .iter()
        .filter(|row| row.failed_requests > 0)
        .filter_map(|row| {
            Some((
                &row.date,
                &row.category,
                &row.route,
                row.status_code?,
                row.failed_requests,
            ))
        })
        .collect::<Vec<_>>();
    failed.sort_unstable();
    let mut columns = FailedColumns::default();
    for (date, category, route, code, count) in failed {
        columns.dates.push(date.clone());
        columns.categories.push(category.clone());
        columns.routes.push(route.clone());
        columns.status_codes.push(code);
        columns.failed_requests.push(count);
    }
    columns
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn count(route: &str, status_code: i32, successful: i64, failed: i64) -> GatewayRequestCount {
        GatewayRequestCount {
            date: "2026-11-23".to_owned(),
            category: "llm".into(),
            route: route.to_owned(),
            status_code: Some(status_code),
            successful_requests: successful,
            failed_requests: failed,
        }
    }

    #[rstest]
    fn totals_sum_every_status_code_of_a_route_in_key_order() -> Result<(), sqlx::Error> {
        let counts = [
            count("/v1/messages", 200, 3, 0),
            count("/ocr", 200, 1, 0),
            count("/v1/messages", 500, 0, 2),
            count("/v1/messages", 429, 1, 1),
        ];

        assert_eq!(
            total_columns(&counts)?,
            TotalColumns {
                dates: vec!["2026-11-23".to_owned(); 2],
                categories: vec!["llm".to_owned(); 2],
                routes: vec!["/ocr".to_owned(), "/v1/messages".to_owned()],
                successful_requests: vec![1, 4],
                failed_requests: vec![0, 3],
            }
        );
        Ok(())
    }

    #[rstest]
    fn legacy_totals_do_not_create_an_unknown_status_or_overflow() -> Result<(), sqlx::Error> {
        let legacy = GatewayRequestCount {
            status_code: None,
            ..count("/chat", 200, 2, 3)
        };
        assert!(
            failed_columns(std::slice::from_ref(&legacy))
                .status_codes
                .is_empty()
        );
        assert_eq!(
            total_columns(std::slice::from_ref(&legacy))?.failed_requests,
            vec![3]
        );
        assert!(total_columns(&[legacy, count("/chat", 200, i64::MAX, 0)]).is_err());
        Ok(())
    }

    #[rstest]
    fn only_a_status_code_with_failures_gets_a_failure_row_in_key_order() {
        let counts = [
            count("/v1/messages", 500, 0, 2),
            count("/v1/messages", 200, 3, 0),
            count("/v1/messages", 429, 0, 1),
        ];

        assert_eq!(
            failed_columns(&counts),
            FailedColumns {
                dates: vec!["2026-11-23".to_owned(); 2],
                categories: vec!["llm".to_owned(); 2],
                routes: vec!["/v1/messages".to_owned(); 2],
                status_codes: vec![429, 500],
                failed_requests: vec![1, 2],
            }
        );
    }
}
