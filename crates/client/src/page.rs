use std::future::Future;

use futures_util::Stream;
use serde::Deserialize;

use crate::error::ClientError;

/// One page of a keyset list. The cursor is opaque: it goes back to the server unchanged.
#[derive(Debug, Clone, Deserialize)]
pub struct Page<T> {
    pub items: Vec<T>,
    #[serde(default)]
    pub next_cursor: Option<String>,
}

/// Every item of a list, page by page. `fetch` gets the cursor of the page to read (`None` for the
/// first). The stream ends when a page has no next cursor, and after the first error.
pub fn paginate<T, F, Fut>(fetch: F) -> impl Stream<Item = Result<T, ClientError>>
where
    F: FnMut(Option<String>) -> Fut,
    Fut: Future<Output = Result<Page<T>, ClientError>>,
{
    struct State<T, F> {
        fetch: F,
        cursor: Option<String>,
        started: bool,
        buffered: std::vec::IntoIter<T>,
        done: bool,
    }
    let state = State {
        fetch,
        cursor: None,
        started: false,
        buffered: Vec::new().into_iter(),
        done: false,
    };
    futures_util::stream::unfold(state, |mut state| async move {
        loop {
            if let Some(item) = state.buffered.next() {
                return Some((Ok(item), state));
            }
            if state.done || (state.started && state.cursor.is_none()) {
                return None;
            }
            state.started = true;
            match (state.fetch)(state.cursor.take()).await {
                Ok(page) => {
                    state.cursor = page.next_cursor;
                    state.buffered = page.items.into_iter();
                }
                Err(error) => {
                    state.done = true;
                    return Some((Err(error), state));
                }
            }
        }
    })
}
