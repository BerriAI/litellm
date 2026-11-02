use litellm_domain::ids::ApiKeyId;
use litellm_domain::router::affinity::*;
use sha2::{Digest, Sha256};
use ulid::Ulid;

const SYSTEM: &[u8] = br#"{"content":"be brief","role":"system"}"#;
const USER: &[u8] = br#"{"content":"hi","role":"user"}"#;
const TAIL: &[u8] = br#"{"content":"ok","role":"assistant"}"#;

fn prefix(messages: &[&[u8]], n: usize) -> Option<AffinityKey> {
    affinity_key(AffinityMode::PromptPrefix, None, None, messages, n)
}

#[test]
fn prompt_prefix_hash_is_stable() {
    let pinned: [u8; 32] = Sha256::digest(
        br#"[{"content":"be brief","role":"system"},{"content":"hi","role":"user"}]"#,
    )
    .into();
    assert_eq!(
        hex::encode(pinned),
        "50d02860da05f5677b47840686fd51ff2105516fe2397281f54a5ea95044d3a0"
    );
    assert_eq!(
        prefix(&[SYSTEM, USER], 2),
        Some(AffinityKey::PromptPrefix(pinned))
    );
    assert_eq!(
        prefix(&[SYSTEM, USER, TAIL], 2),
        Some(AffinityKey::PromptPrefix(pinned))
    );
    assert_eq!(
        prefix(&[SYSTEM, USER], 5),
        Some(AffinityKey::PromptPrefix(pinned))
    );
    assert_ne!(
        prefix(&[SYSTEM, TAIL], 2),
        Some(AffinityKey::PromptPrefix(pinned))
    );
    assert_ne!(
        prefix(&[SYSTEM, USER, TAIL], 3),
        Some(AffinityKey::PromptPrefix(pinned))
    );
    assert_ne!(
        prefix(&[b"\"ab\"", b"\"c\""], 2),
        prefix(&[b"\"a\"", b"\"bc\""], 2)
    );
    assert_eq!(prefix(&[SYSTEM, USER], 0), None);
    assert_eq!(prefix(&[], 3), None);
}

#[test]
fn key_and_session_modes() {
    let key = ApiKeyId::new(Ulid(7));
    assert_eq!(
        affinity_key(AffinityMode::Key, Some(key), Some("s1"), &[USER], 1),
        Some(AffinityKey::Key(key))
    );
    assert_eq!(
        affinity_key(AffinityMode::Key, None, Some("s1"), &[USER], 1),
        None
    );
    assert_eq!(
        affinity_key(AffinityMode::Session, Some(key), Some("s1"), &[USER], 1),
        Some(AffinityKey::Session("s1".to_owned()))
    );
    assert_eq!(
        affinity_key(AffinityMode::Session, Some(key), None, &[USER], 1),
        None
    );
    assert_eq!(
        affinity_key(AffinityMode::Session, Some(key), Some(""), &[USER], 1),
        None
    );
}
