//! Cursors of the management API's keyset pages (design §8.11; plan P10 Task 4, D5). A cursor is
//! opaque to the caller: URL-safe base64 of a JSON pair `[sort key, id]`. It only says where the
//! next page starts; what the caller may see is decided by the query's visibility predicate, so a
//! cursor edited by hand moves the start and never widens the rows.

use base64::Engine;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::error::AdminError;

/// The cursor after the item with sort key `key` and id `id`.
pub fn encode_cursor<K: Serialize>(key: &K, id: &str) -> String {
    let pair = serde_json::json!([key, id]);
    URL_SAFE_NO_PAD.encode(pair.to_string())
}

/// The sort key and id a cursor names; anything that is not a cursor this API issued is a
/// `400 invalid_request`.
pub fn decode_cursor<K: DeserializeOwned>(cursor: &str) -> Result<(K, String), AdminError> {
    let invalid = || AdminError::bad_request("`cursor` is not valid");
    let bytes = URL_SAFE_NO_PAD.decode(cursor).map_err(|_| invalid())?;
    serde_json::from_slice::<(K, String)>(&bytes).map_err(|_| invalid())
}

/// A page of `items` that asked for `limit`: the extra row the query fetched beyond the limit only
/// says that there is a next page; `cursor_of` makes the cursor from the last item kept.
pub fn paged<T>(
    mut rows: Vec<T>,
    limit: usize,
    cursor_of: impl Fn(&T) -> String,
) -> (Vec<T>, Option<String>) {
    let more = rows.len() > limit;
    rows.truncate(limit);
    let next = if more {
        rows.last().map(cursor_of)
    } else {
        None
    };
    (rows, next)
}
