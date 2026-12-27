use std::sync::Arc;

use litellm_repositories::AutoRouterSessionRepository;
use pyo3::prelude::*;

use crate::db::{RustDatabase, map_error};

#[pyclass(frozen)]
pub(crate) struct RustAutoRouterSessionRepository(Arc<AutoRouterSessionRepository>);

#[pymethods]
impl RustAutoRouterSessionRepository {
    #[new]
    fn new(database: &RustDatabase) -> PyResult<Self> {
        Ok(Self(Arc::new(AutoRouterSessionRepository::new(
            database.repository_database()?,
        ))))
    }

    #[pyo3(signature = (api_key, session_id, *, use_writer=false))]
    fn first_record_by_api_key_and_session_id_by_last_turn_at_desc<'py>(
        &self,
        py: Python<'py>,
        api_key: String,
        session_id: String,
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .first_record_by_api_key_and_session_id_by_last_turn_at_desc(
                        &api_key,
                        &session_id,
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.map(super::record_json))
            })?,
        )
    }
    #[pyo3(signature = (session, cost, cache, baseline, detail))]
    fn record_turn<'py>(
        &self,
        py: Python<'py>,
        session: (String, String, String, String, String, String),
        cost: (i64, f64, f64, f64),
        cache: (i32, i32, Option<i32>, i32),
        baseline: (Option<String>, Option<String>, i32, f64, f64),
        detail: (String, i32),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (api_key, session_id, router_name, router_type, model, turn_at) = session;
        let (total_tokens, spend, saved_spend, classifier_cost) = cost;
        let (covered, cache_hit, cache_ttl_seconds, cache_touched) = cache;
        let (
            tier,
            baseline_model,
            savings_estimated_turns,
            savings_estimated_actual_spend,
            savings_estimated_saved_spend,
        ) = baseline;
        let (user_id, token_counts_recorded) = detail;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_turn(litellm_repositories::RecordTurnParams {
                        api_key: &api_key,
                        session_id: &session_id,
                        router_name: &router_name,
                        router_type: &router_type,
                        model: &model,
                        turn_at: &turn_at,
                        total_tokens,
                        spend,
                        saved_spend,
                        classifier_cost,
                        covered,
                        cache_hit,
                        cache_ttl_seconds,
                        cache_touched,
                        tier: tier.as_deref(),
                        baseline_model: baseline_model.as_deref(),
                        savings_estimated_turns,
                        savings_estimated_actual_spend,
                        savings_estimated_saved_spend,
                        user_id: &user_id,
                        token_counts_recorded,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }

    #[pyo3(signature = (session, cost, cache, baseline, detail))]
    fn record_user_turn<'py>(
        &self,
        py: Python<'py>,
        session: (String, String, String, String, String, String),
        cost: (i64, f64, f64, f64),
        cache: (i32, i32, Option<i32>, i32),
        baseline: (Option<String>, Option<String>, i32, f64, f64),
        detail: (String, i32),
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (api_key, session_id, router_name, router_type, model, turn_at) = session;
        let (total_tokens, spend, saved_spend, classifier_cost) = cost;
        let (covered, cache_hit, cache_ttl_seconds, cache_touched) = cache;
        let (
            tier,
            baseline_model,
            savings_estimated_turns,
            savings_estimated_actual_spend,
            savings_estimated_saved_spend,
        ) = baseline;
        let (user_id, token_counts_recorded) = detail;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .record_user_turn(litellm_repositories::RecordUserTurnParams {
                        api_key: &api_key,
                        session_id: &session_id,
                        router_name: &router_name,
                        router_type: &router_type,
                        model: &model,
                        turn_at: &turn_at,
                        total_tokens,
                        spend,
                        saved_spend,
                        classifier_cost,
                        covered,
                        cache_hit,
                        cache_ttl_seconds,
                        cache_touched,
                        tier: tier.as_deref(),
                        baseline_model: baseline_model.as_deref(),
                        savings_estimated_turns,
                        savings_estimated_actual_spend,
                        savings_estimated_saved_spend,
                        user_id: &user_id,
                        token_counts_recorded,
                    })
                    .await
                    .map_err(map_error)?;
                Ok(row)
            })?,
        )
    }
    #[pyo3(signature = (interval, scope, dates, *, use_writer=false))]
    fn benchmarks<'py>(
        &self,
        py: Python<'py>,
        interval: (chrono::DateTime<chrono::Utc>, chrono::DateTime<chrono::Utc>),
        scope: (Option<String>, Option<String>),
        dates: (String, String),
        use_writer: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let repository = Arc::clone(&self.0);
        let (start, end) = interval;
        let (api_key, user_id) = scope;
        let (first_day, last_day) = dates;

        crate::execution::run_async_value(
            py,
            crate::db::for_caller(py, async move {
                let row = repository
                    .benchmarks(
                        litellm_repositories::BenchmarksParams {
                            start,
                            end,
                            api_key: api_key.as_deref(),
                            user_id: user_id.as_deref(),
                            first_day: &first_day,
                            last_day: &last_day,
                        },
                        super::side(use_writer),
                    )
                    .await
                    .map_err(map_error)?;
                Ok(row.into_iter().map(super::record_json).collect::<Vec<_>>())
            })?,
        )
    }
}
