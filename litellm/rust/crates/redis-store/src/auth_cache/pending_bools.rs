//! In-flight Redis reads are invalidated by explicit evictions, independently of local cache capacity.

use std::{sync::Arc, time::Duration};

use litellm_python_compat::Value;
use uuid::Uuid;

use super::{AuthCache, AuthObject};
use crate::{Error, IntoValue};

/// Keeps this batch registered until resolution or cancellation.
pub(super) struct PendingBoolRead {
    cache: Arc<AuthCache>,
    id: Uuid,
    objects: Vec<AuthObject>,
}

impl PendingBoolRead {
    pub(super) fn new(cache: Arc<AuthCache>, objects: &[AuthObject]) -> Self {
        let id = Uuid::new_v4();
        let keys = objects.iter().map(AuthObject::key).collect();
        cache.pending_bools.lock().insert(id, keys);
        Self {
            cache,
            id,
            objects: objects.to_vec(),
        }
    }

    pub(super) fn resolve(
        &self,
        values: Vec<Option<Value>>,
        ttl: Duration,
    ) -> Result<Vec<Option<Value>>, Error> {
        self.objects
            .iter()
            .zip(values)
            .map(|(object, value)| {
                let key = object.key();
                let memory = self.cache.partition(object).memory();
                let pending = self.cache.pending_bools.lock();
                if let Some(current @ Value::Bool(_)) = memory.get(&key)?.map(IntoValue::into_value)
                {
                    return Ok(Some(current));
                }
                let Some(decision @ Value::Bool(_)) = value else {
                    return Ok(None);
                };
                if pending
                    .get(&self.id)
                    .is_some_and(|keys| keys.contains(&key))
                {
                    memory.refresh(&key, decision.clone().into(), ttl)?;
                    return Ok(Some(decision));
                }
                Ok(None)
            })
            .collect()
    }
}

impl Drop for PendingBoolRead {
    fn drop(&mut self) {
        self.cache.pending_bools.lock().remove(&self.id);
    }
}
