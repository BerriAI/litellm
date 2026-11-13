//! What an organization consents to when a platform-level plugin, integration or guardrail
//! receives its data (§8.6, §8.20.9, plan OD-11).

/// The kind of platform-level resource a consent covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ConsentTarget {
    Plugin,
    Integration,
    Guardrail,
}

persisted_names!(ConsentTarget, as_str, {
    Plugin => "plugin",
    Integration => "integration",
    Guardrail => "guardrail",
});

/// A class of data a destination may receive; a consent names the classes it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DataCategory {
    Content,
    Images,
    Tools,
    Identity,
    Headers,
}

persisted_names!(DataCategory, as_str, {
    Content => "content",
    Images => "images",
    Tools => "tools",
    Identity => "identity",
    Headers => "headers",
});
