use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::view::LoweredRow;
use crate::wire::Fields;

/// Lowerings kept at once. Past it the cache starts over, so rows no table holds any more are not kept forever
const LOWERED_ROWS: usize = 4096;

/// Lowerings by row key and billed provider. A lowering is reused only while the row reads exactly the fields it was
/// lowered from, so a row replaced or edited in place is lowered again. No lock is held while a row is lowered
#[derive(Default)]
pub struct LoweredRows(Mutex<HashMap<String, HashMap<String, Arc<LoweredRow>>>>);

impl LoweredRows {
    pub fn get_or_lower(&self, key: &str, provider: &str, fields: Arc<Fields>) -> Arc<LoweredRow> {
        if let Some(kept) = self
            .lock()
            .get(key)
            .and_then(|providers| providers.get(provider))
            .filter(|kept| Arc::ptr_eq(&kept.fields, &fields) || kept.fields == fields)
        {
            return Arc::clone(kept);
        }
        let lowered = Arc::new(LoweredRow::lower(fields, provider));
        let mut kept = self.lock();
        if kept.len() >= LOWERED_ROWS {
            kept.clear();
        }
        kept.entry(key.to_owned())
            .or_default()
            .insert(provider.to_owned(), Arc::clone(&lowered));
        lowered
    }

    fn lock(&self) -> MutexGuard<'_, HashMap<String, HashMap<String, Arc<LoweredRow>>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl fmt::Debug for LoweredRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoweredRows").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn priced(input: f64) -> Arc<Fields> {
        let row = json!({"litellm_provider": "openai", "input_cost_per_token": input});
        Arc::new(row.as_object().unwrap().clone())
    }

    #[rstest]
    #[case::an_equal_row_for_the_same_provider(1.0, "openai", true)]
    #[case::an_edited_row(2.0, "openai", false)]
    #[case::another_provider(1.0, "azure", false)]
    fn a_lowering_is_reused_only_for_the_row_and_provider_it_was_made_for(
        #[case] input: f64,
        #[case] provider: &str,
        #[case] reused: bool,
    ) {
        let rows = LoweredRows::default();
        let first = rows.get_or_lower("gpt", "openai", priced(1.0));

        let fields = priced(input);
        let second = rows.get_or_lower("gpt", provider, Arc::clone(&fields));

        assert_eq!(Arc::ptr_eq(&first, &second), reused);
        assert_eq!(second.fields, fields);
    }
}
