use litellm_util::secret::SecretValue;

#[test]
fn secret_value_never_prints_plaintext() {
    let s = SecretValue::new("sk-live-0123456789abcdef");
    assert_eq!(format!("{s:?}"), "SecretValue([REDACTED])");
    assert_eq!(s.expose(), "sk-live-0123456789abcdef");
    assert_eq!(s, SecretValue::new("sk-live-0123456789abcdef"));
}

#[test]
fn debug_redacts_plaintext() {
    let debug = format!("{:?}", SecretValue::new("credential-value"));

    assert!(!debug.contains("credential-value"));
    assert!(debug.contains("REDACTED"));
}

#[test]
fn equality_compares_plaintext_values() {
    assert_eq!(SecretValue::new("same"), SecretValue::new("same"));
    assert_ne!(SecretValue::new("same"), SecretValue::new("different"));
}

#[test]
fn deserialize_reads_the_original_value() {
    let s: SecretValue = serde_json::from_str("\"plain\"").unwrap();
    assert_eq!(s.expose(), "plain");
}

/// Inherent methods win over trait methods only when their bounds hold, so `is_serialize`
/// reports whether `T: Serialize` without requiring it to compile.
struct Probe<T>(std::marker::PhantomData<T>);

trait NotSerialize {
    fn is_serialize(&self) -> bool {
        false
    }
}

impl<T> NotSerialize for Probe<T> {}

impl<T: serde::Serialize> Probe<T> {
    fn is_serialize(&self) -> bool {
        true
    }
}

#[test]
fn secret_value_cannot_be_serialized() {
    assert!(Probe::<String>(std::marker::PhantomData).is_serialize());
    assert!(!Probe::<SecretValue>(std::marker::PhantomData).is_serialize());
}

fn assert_zod<T: zeroize::ZeroizeOnDrop>() {}

#[test]
fn secret_value_zeroizes_on_drop() {
    assert_zod::<SecretValue>();
}
