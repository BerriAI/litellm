use redis::cluster_routing::Slot;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Namespace(Option<String>);

impl Namespace {
    pub fn new(namespace: impl Into<String>) -> Self {
        let namespace = namespace.into();
        Self((!namespace.is_empty()).then_some(namespace))
    }

    pub fn as_str(&self) -> Option<&str> {
        self.0.as_deref()
    }

    pub(crate) fn apply(&self, key: &str) -> String {
        match &self.0 {
            Some(namespace) if !is_prefixed(key, namespace) => {
                format!("{namespace}:{key}")
            }
            _ => key.to_owned(),
        }
    }

    /// A second key tagged with the hashed part of `key`, if that part can fit in a hash tag.
    pub fn sibling(&self, key: &str, label: &str) -> Option<String> {
        let stored = self.apply(key);
        let tag = hash_tag(&stored);
        (!tag.contains('}')).then(|| format!("{{{tag}}}:{label}:{key}"))
    }

    /// Preserve existing sibling keys and use a slot-matching suffix when the tag is unrepresentable.
    pub fn colocated_sibling(&self, key: &str, label: &str) -> Option<String> {
        let stored = self.apply(key);
        let slot = Slot::for_key(&stored);
        self.sibling(key, label)
            .filter(|sibling| Slot::for_key(self.apply(sibling)) == slot)
            .or_else(|| {
                let label = label
                    .replace('%', "%25")
                    .replace('{', "%7b")
                    .replace('}', "%7d");
                let mut sibling = format!("{stored}:{label}:").into_bytes();
                let suffix = sibling.len();
                sibling.extend_from_slice(b"AAA");
                // When Redis hashes the whole key, a brace-free suffix can match its slot.
                let letters = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
                let n = letters.len();
                for i in 0..n.pow(3) {
                    sibling[suffix..].copy_from_slice(&[
                        letters[i % n],
                        letters[i / n % n],
                        letters[i / n / n],
                    ]);
                    if Slot::for_key(&sibling) == slot {
                        return String::from_utf8(sibling).ok();
                    }
                }
                None
            })
    }
}

/// What Redis Cluster hashes: the text of the first non-empty `{...}`, else the whole key.
fn hash_tag(key: &str) -> &str {
    match key
        .split_once('{')
        .and_then(|(_, rest)| rest.split_once('}'))
    {
        Some((tag, _)) if !tag.is_empty() => tag,
        _ => key,
    }
}

fn is_prefixed(key: &str, namespace: &str) -> bool {
    key.strip_prefix(namespace)
        .is_some_and(|rest| rest.starts_with(':'))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{Namespace, Slot};

    #[rstest]
    #[case::plain(Namespace::new("litellm"), "spend:key:abc", "litellm:spend:key:abc")]
    #[case::no_namespace(Namespace::default(), "spend:key:abc", "spend:key:abc")]
    #[case::empty_namespace(Namespace::new(""), "spend:key:abc", "spend:key:abc")]
    #[case::already_prefixed(Namespace::new("litellm"), "litellm:abc", "litellm:abc")]
    #[case::shares_prefix_without_delimiter(
        Namespace::new("litellm"),
        "litellm_spend_update_buffer",
        "litellm:litellm_spend_update_buffer"
    )]
    #[case::hash_tagged_key(
        Namespace::new("litellm"),
        "{api_key:sk-1}:requests",
        "litellm:{api_key:sk-1}:requests"
    )]
    fn prefixes_keys_like_python_check_and_fix_namespace(
        #[case] namespace: Namespace,
        #[case] key: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(namespace.apply(key), expected);
    }

    #[rstest]
    #[case::whole_key(Namespace::default(), "team_id:t", Some("{team_id:t}:lease:team_id:t"))]
    #[case::namespaced_whole_key(
        Namespace::new("litellm"),
        "team_id:t",
        Some("{litellm:team_id:t}:lease:team_id:t")
    )]
    #[case::tagged_key(
        Namespace::new("litellm"),
        "{org}:alias",
        Some("{org}:lease:{org}:alias")
    )]
    #[case::unclosed_brace(Namespace::default(), "alias:a{b", Some("{alias:a{b}:lease:alias:a{b"))]
    #[case::empty_tag_with_closing_brace(Namespace::default(), "alias:a{}b", None)]
    #[case::closing_brace_first(Namespace::default(), "alias:a}b{", None)]
    fn a_sibling_key_names_the_slot_of_its_key(
        #[case] namespace: Namespace,
        #[case] key: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(namespace.sibling(key, "lease").as_deref(), expected);
    }

    #[rstest]
    #[case::closing_brace("billing}", "batch-1")]
    #[case::empty_tag("billing{}", "batch-2")]
    #[case::unclosed_tag_after_closing_brace("billing}{", "batch{3}")]
    #[case::opening_brace("billing{region", "batch-4")]
    fn a_receipt_stays_in_the_queue_slot_when_the_queue_cannot_be_used_as_a_hash_tag(
        #[case] namespace: &str,
        #[case] delivery: &str,
    ) {
        let namespace = Namespace::new(namespace);
        let queue = "spend";
        let receipt = namespace.colocated_sibling(queue, delivery).unwrap();
        assert_eq!(
            Slot::for_key(namespace.apply(&receipt)),
            Slot::for_key(namespace.apply(queue))
        );
        assert_ne!(
            receipt,
            namespace.colocated_sibling(queue, "another batch").unwrap()
        );
    }
}
