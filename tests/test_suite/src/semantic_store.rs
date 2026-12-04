//! An in-memory `SemanticStore` for tests of the layers above it: it ranks with the production
//! cosine, keeps entries per namespace, and can be made unavailable or forced to answer a score
//! as a lax backend would. It stands in for a backend; the backends themselves are tested against
//! their wire fakes.

use std::sync::Mutex;
use std::sync::PoisonError;
use std::sync::atomic::{AtomicBool, Ordering};

use futures_util::future::BoxFuture;
use litellm_domain::ids::TeamId;
use litellm_domain::platform::similarity::cosine;
use litellm_ports::semantic_cache::{
    EntryId, Hit, Namespace, SemanticEntry, SemanticError, SemanticStore,
};

#[derive(Default)]
pub struct MemStore {
    pub entries: Mutex<Vec<(Namespace, SemanticEntry)>>,
    pub unavailable: AtomicBool,
    /// Every entry of the namespace is answered with this score, whatever `min_score` says.
    pub forced_score: Mutex<Option<f32>>,
    pub searched: Mutex<Vec<Namespace>>,
}

impl MemStore {
    pub fn count(&self) -> usize {
        self.entries
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    pub fn only(&self) -> Option<(Namespace, SemanticEntry)> {
        let entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        match entries.as_slice() {
            [one] => Some(one.clone()),
            _ => None,
        }
    }
}

impl SemanticStore for MemStore {
    fn search<'a>(
        &'a self,
        ns: &'a Namespace,
        query: &'a [f32],
        k: usize,
        min_score: f32,
    ) -> BoxFuture<'a, Result<Vec<Hit>, SemanticError>> {
        Box::pin(async move {
            self.searched
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(*ns);
            if self.unavailable.load(Ordering::SeqCst) {
                return Err(SemanticError::Unavailable);
            }
            let forced = *self
                .forced_score
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let mut hits: Vec<Hit> = self
                .entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .filter(|(entry_ns, _)| entry_ns == ns)
                .filter_map(|(_, entry)| {
                    let score = forced.or_else(|| cosine(query, &entry.vector))?;
                    (forced.is_some() || score >= min_score).then(|| Hit {
                        id: entry.id,
                        score,
                        payload: entry.payload.clone(),
                    })
                })
                .collect();
            hits.sort_by(|a, b| b.score.total_cmp(&a.score));
            hits.truncate(k);
            Ok(hits)
        })
    }

    fn put<'a>(
        &'a self,
        ns: &'a Namespace,
        entry: SemanticEntry,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            if self.unavailable.load(Ordering::SeqCst) {
                return Err(SemanticError::Unavailable);
            }
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            entries.retain(|(entry_ns, old)| !(entry_ns == ns && old.id == entry.id));
            entries.push((*ns, entry));
            Ok(())
        })
    }

    fn delete<'a>(
        &'a self,
        ns: &'a Namespace,
        id: EntryId,
    ) -> BoxFuture<'a, Result<(), SemanticError>> {
        Box::pin(async move {
            self.entries
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .retain(|(entry_ns, old)| !(entry_ns == ns && old.id == id));
            Ok(())
        })
    }

    fn flush_team<'a>(&'a self, team: TeamId) -> BoxFuture<'a, Result<u64, SemanticError>> {
        Box::pin(async move {
            let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
            let before = entries.len();
            entries.retain(|(entry_ns, _)| entry_ns.team != team);
            Ok(u64::try_from(before - entries.len()).unwrap_or(u64::MAX))
        })
    }
}
