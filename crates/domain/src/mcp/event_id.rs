//! Event ids that carry a session binding tag, so a replay can never cross sessions (design
//! §8.10.5, adr_008 S7).

use hmac::{Hmac, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;

const TAG_LEN: usize = 8;
const TAG_HEX_LEN: usize = TAG_LEN * 2;
const MAX_STREAM_SEQ_LEN: usize = 41;
const TAG_CONTEXT: &[u8] = b"litellm-mcp-event-tag-v1|";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SessionTag([u8; TAG_LEN]);

impl SessionTag {
    /// HMAC-SHA256 of the session id under `key`, truncated. Not derivable from the session id.
    pub fn of(sid: &str, key: &[u8; 32]) -> SessionTag {
        let mut block = [0u8; 64];
        for (dst, src) in block.iter_mut().zip(key) {
            *dst = *src;
        }
        let mut mac = <Hmac<Sha256> as Mac>::new(&block.into());
        mac.update(TAG_CONTEXT);
        mac.update(sid.as_bytes());
        let full = mac.finalize().into_bytes();
        SessionTag(full.first_chunk::<TAG_LEN>().copied().unwrap_or_default())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventId {
    pub epoch: u64,
    pub stream_seq: String,
    pub session_tag: SessionTag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum EventIdError {
    #[error("malformed event id")]
    Malformed,
}

fn valid_stream_seq(seq: &str) -> bool {
    !seq.is_empty()
        && seq.len() <= MAX_STREAM_SEQ_LEN
        && seq.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

/// `{epoch}-{stream_seq}.{tag_hex}`. `stream_seq` is the Redis stream id and may contain `-`.
pub fn encode(id: &EventId) -> String {
    format!(
        "{}-{}.{}",
        id.epoch,
        id.stream_seq,
        hex::encode(id.session_tag.0)
    )
}

pub fn decode(raw: &str) -> Result<EventId, EventIdError> {
    let (body, tag_hex) = raw.rsplit_once('.').ok_or(EventIdError::Malformed)?;
    let (epoch, stream_seq) = body.split_once('-').ok_or(EventIdError::Malformed)?;
    if tag_hex.len() != TAG_HEX_LEN || !valid_stream_seq(stream_seq) {
        return Err(EventIdError::Malformed);
    }
    let epoch = epoch
        .bytes()
        .all(|b| b.is_ascii_digit())
        .then(|| epoch.parse::<u64>().ok())
        .flatten()
        .ok_or(EventIdError::Malformed)?;
    let mut tag = [0u8; TAG_LEN];
    hex::decode_to_slice(tag_hex, &mut tag).map_err(|_| EventIdError::Malformed)?;
    Ok(EventId {
        epoch,
        stream_seq: stream_seq.to_owned(),
        session_tag: SessionTag(tag),
    })
}

/// True when the event id was issued for the session whose tag is `expected`.
pub fn belongs_to(id: &EventId, expected: SessionTag) -> bool {
    id.session_tag.0.ct_eq(&expected.0).into()
}
