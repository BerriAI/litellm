use std::{collections::HashMap, sync::Arc};

use litellm_redis_store::{
    Send,
    router_cooldowns::{Cooldown, RouterCooldowns},
};
use litellm_router_types::CooldownId;
use pyo3::{
    Borrowed,
    exceptions::PyTypeError,
    prelude::*,
    types::{PyString, PyTuple},
};

use super::{
    PyData, PyNumber, RustPending, duration, kind_error, pending, policy::router_tier_policies,
    redis_async, redis_sync, remote, request::RustSend,
};
use crate::redis::client::PyRedisClient;

/// One router's cooldown store. The router's sync completion path calls `put`, `active_sync`,
/// `minimum` and `increment_allowed_fails`, so those block with the GIL released like redis-py; the
/// `async_` twins return awaitables for async callers.
#[pyclass(frozen, name = "RustRouterCooldowns")]
pub(crate) struct RustRouterCooldowns(Arc<RouterCooldowns>);

/// The Python side of a `CooldownId`: a plain `str` for a named deployment, or a frozen
/// `ModelCooldownId` with `deployment_id`, `model` and `batch` for a model scope. The bridge reads
/// which the caller passed and answers in the same shape, so no string marker distinguishes a model
/// scope from a deployment id.
pub(crate) struct PyCooldownId(CooldownId);

impl<'a, 'py> FromPyObject<'a, 'py> for PyCooldownId {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if value.is_instance_of::<PyString>() {
            return Ok(Self(CooldownId::Deployment(value.extract()?)));
        }
        if let (Ok(deployment_id), Ok(model), Ok(batch)) = (
            value.getattr("deployment_id"),
            value.getattr("model"),
            value.getattr("batch"),
        ) {
            return Ok(Self(CooldownId::Model {
                deployment_id: deployment_id.extract()?,
                model: model.extract()?,
                batch: batch.extract()?,
            }));
        }
        Err(PyTypeError::new_err(
            "a cooldown id is a str or a ModelCooldownId with deployment_id, model and batch",
        ))
    }
}

impl<'py> IntoPyObject<'py> for PyCooldownId {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0 {
            CooldownId::Deployment(id) => Ok(id.into_pyobject(py)?.into_any()),
            CooldownId::Model {
                deployment_id,
                model,
                batch,
            } => py
                .import("litellm.redis.stores.router_cooldowns.types")?
                .getattr("ModelCooldownId")?
                .call1((deployment_id, model, batch))
                .map(Bound::into_any),
        }
    }
}

/// `[(model_id, cooldown), ...]` the way `RedisCache` hands the router its batch read.
struct PyActive(Vec<(CooldownId, Cooldown)>);

impl<'py> IntoPyObject<'py> for PyActive {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        active_to_py(py, self.0)?
            .into_pyobject(py)
            .map(Bound::into_any)
    }
}

fn active_to_py(
    py: Python<'_>,
    active: Vec<(CooldownId, Cooldown)>,
) -> PyResult<Vec<Bound<'_, PyTuple>>> {
    active
        .into_iter()
        .map(|(model_id, cooldown)| {
            PyTuple::new(
                py,
                [
                    PyCooldownId(model_id).into_pyobject(py)?,
                    PyData(cooldown).into_pyobject(py)?,
                ],
            )
        })
        .collect()
}

#[pymethods]
impl RustRouterCooldowns {
    #[new]
    fn new(py: Python<'_>, client: Option<PyRef<'_, PyRedisClient>>) -> PyResult<Self> {
        let remote = client.map(|client| remote(&client));
        let policy = router_tier_policies(py)?.cooldowns();
        Ok(Self(Arc::new(RouterCooldowns::new(remote, policy))))
    }

    /// Adds the Redis tier and keeps memory; `false` when one was already attached.
    fn attach(&self, client: PyRef<'_, PyRedisClient>) -> bool {
        self.0.attach(remote(&client))
    }

    #[getter]
    fn has_redis(&self) -> bool {
        self.0.has_redis()
    }

    fn put(
        &self,
        py: Python<'_>,
        model_id: PyCooldownId,
        cooldown: PyData<Cooldown>,
        ttl_seconds: f64,
    ) -> PyResult<()> {
        let store = self.0.clone();
        let ttl = duration(ttl_seconds)?;
        redis_sync(py, "set_cache", kind_error, async move {
            store.put_str(&model_id.0, &cooldown.0, ttl).await
        })
    }

    fn increment_allowed_fails(
        &self,
        py: Python<'_>,
        model_id: PyCooldownId,
        suffix: Option<String>,
        ttl_seconds: f64,
    ) -> PyResult<i64> {
        let store = self.0.clone();
        let ttl = duration(ttl_seconds)?;
        redis_sync(py, "increment_cache", kind_error, async move {
            store
                .increment_allowed_fails_int(&model_id.0, suffix.as_deref(), ttl)
                .await
        })
    }

    fn async_put<'py>(
        &self,
        py: Python<'py>,
        model_id: PyCooldownId,
        cooldown: PyData<Cooldown>,
        ttl_seconds: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.0.clone();
        let ttl = duration(ttl_seconds)?;
        redis_async(py, "async_set_cache", kind_error, async move {
            store.put(&model_id.0, &cooldown.0, ttl).await
        })
    }

    fn async_increment_allowed_fails<'py>(
        &self,
        py: Python<'py>,
        model_id: PyCooldownId,
        suffix: Option<String>,
        ttl_seconds: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.0.clone();
        let ttl = duration(ttl_seconds)?;
        redis_async(py, "async_increment", kind_error, async move {
            store
                .increment_allowed_fails(&model_id.0, suffix.as_deref(), ttl)
                .await
        })
    }

    /// The deployments still cooling down, read on the batch `send` picks.
    fn active(&self, model_ids: Vec<PyCooldownId>, send: &RustSend) -> PyResult<RustPending> {
        let model_ids = unwrap_ids(model_ids);
        let active = self.0.active(send.send(), &model_ids).map_err(kind_error)?;
        Ok(pending(
            "async_batch_get_cache",
            kind_error,
            active,
            PyActive,
        ))
    }

    /// `active` on its own with the GIL released, for the router's sync completion path.
    fn active_sync<'py>(
        &self,
        py: Python<'py>,
        model_ids: Vec<PyCooldownId>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let model_ids = unwrap_ids(model_ids);
        let active = self.0.active(Send::Now, &model_ids).map_err(kind_error)?;
        let active = redis_sync(py, "batch_get_cache", kind_error, active)?;
        active_to_py(py, active)
    }

    fn get_min_cooldown(
        &self,
        py: Python<'_>,
        model_ids: Vec<PyCooldownId>,
    ) -> PyResult<Option<PyNumber>> {
        let store = self.0.clone();
        let model_ids = unwrap_ids(model_ids);
        redis_sync(py, "batch_get_cache", kind_error, async move {
            store
                .get_min_cooldown(&model_ids)
                .await
                .map(|minimum| minimum.map(PyNumber))
        })
    }

    fn delete_local(&self, model_id: PyCooldownId) -> PyResult<()> {
        self.0.delete_local(&model_id.0).map_err(kind_error)
    }

    fn flush_local_counters(&self) -> PyResult<()> {
        self.0.flush_local_counters().map_err(kind_error)
    }

    fn snapshot(&self) -> PyResult<HashMap<String, PyData<Cooldown>>> {
        Ok(self
            .0
            .snapshot()
            .map_err(kind_error)?
            .into_iter()
            .map(|(key, cooldown)| (key, PyData(cooldown)))
            .collect())
    }

    fn flush_local(&self) -> PyResult<()> {
        self.0.flush_local().map_err(kind_error)
    }
}

fn unwrap_ids(ids: Vec<PyCooldownId>) -> Vec<CooldownId> {
    ids.into_iter().map(|id| id.0).collect()
}
