//! Vault / OpenBao KV v2 write (`POST /v1/<mount>/data/<path>`) with a token.

use bytes::Bytes;
use http::Method;
use litellm_ports::secrets::SecretWriteError;
use litellm_util::secret::SecretValue;

use super::{transport_failure, write_status};
use crate::backends::vault::{BACKEND, Vault};
use crate::backends::{Transport, check_segment, url_with_segments};

/// Stores `value` as `field` of the KV v2 secret at `<mount>/<path>`, a new version of it when
/// the path exists.
pub async fn write(
    t: &Transport,
    vault: &Vault,
    mount: &str,
    field: &str,
    path: &str,
    value: &SecretValue,
) -> Result<(), SecretWriteError> {
    check_segment(BACKEND, mount).map_err(transport_failure)?;
    let mut segments = vec!["v1", mount, "data"];
    for segment in path.split('/') {
        check_segment(BACKEND, segment).map_err(transport_failure)?;
        segments.push(segment);
    }
    let url = url_with_segments(BACKEND, vault.addr(), segments).map_err(transport_failure)?;
    let body = serde_json::to_vec(&serde_json::json!({ "data": { field: value.expose() } }))
        .map_err(|_| SecretWriteError::InvalidTarget)?;
    let token = vault.session_token(t).await.map_err(transport_failure)?;
    let req = vault
        .request(Method::POST, &url, Some(&token), Bytes::from(body))
        .map_err(transport_failure)?;
    let (status, _) = t.send(BACKEND, req).await.map_err(transport_failure)?;
    write_status(status)
}
