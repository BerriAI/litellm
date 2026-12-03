//! Unique canary strings for the secret-leak regressions: one fresh string per labelled secret,
//! and a scan of named output sinks that reports which canary appeared where, never the value.

use ulid::Ulid;

/// The canaries of one test run, one per label.
#[derive(Debug, Clone)]
pub struct CanarySet {
    entries: Vec<(&'static str, String)>,
}

impl CanarySet {
    /// One fresh canary per label. A canary has the shape `canary-<label>-<ulid>`, which no
    /// fixture, id or generated value of the gateway can collide with.
    pub fn new(labels: &[&'static str]) -> CanarySet {
        CanarySet {
            entries: labels
                .iter()
                .map(|label| {
                    let value =
                        format!("canary-{label}-{}", Ulid::new().to_string().to_lowercase());
                    (*label, value)
                })
                .collect(),
        }
    }

    /// The canary string of `label`. Panics on a label the set was not built with: that is a
    /// test bug, not a runtime condition.
    pub fn value(&self, label: &str) -> &str {
        let found = self
            .entries
            .iter()
            .find(|(candidate, _)| *candidate == label)
            .map(|(_, value)| value.as_str());
        assert!(found.is_some(), "no canary labelled `{label}`");
        found.unwrap_or_default()
    }

    /// Every canary value, in label order.
    pub fn values(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(_, value)| value.as_str())
    }

    /// The labels whose canary occurs in `text`.
    pub fn labels_in(&self, text: &str) -> Vec<&'static str> {
        self.entries
            .iter()
            .filter(|(_, value)| text.contains(value.as_str()))
            .map(|(label, _)| *label)
            .collect()
    }

    /// Panics when any canary occurs in `text`, naming the sink and the labels (the canary values
    /// themselves are never printed, so a failure log does not become a second leak).
    pub fn assert_absent(&self, sink: &str, text: &str) {
        let found = self.labels_in(text);
        assert!(
            found.is_empty(),
            "canary of {found:?} appears in the sink `{sink}`"
        );
    }
}
