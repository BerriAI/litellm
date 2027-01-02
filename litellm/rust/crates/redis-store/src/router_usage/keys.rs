/// Who counts under a key. The Rust router core's counters carry a `global_router:` prefix, and
/// the counters usage-based-routing-v2 and the model rate limit check share carry none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::EnumString, strum::IntoStaticStr)]
pub enum Scope {
    #[strum(serialize = "global_router")]
    GlobalRouter,
    #[strum(serialize = "deployment")]
    Deployment,
}

/// A counter's key segment, which is also how the Python router names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, strum::EnumString, strum::IntoStaticStr)]
pub enum Kind {
    #[strum(serialize = "tpm")]
    Tpm,
    #[strum(serialize = "rpm")]
    Rpm,
    /// Input tokens per minute, which the io-token rate limit check reads.
    #[strum(serialize = "itpm")]
    Itpm,
    /// Output tokens per minute.
    #[strum(serialize = "otpm")]
    Otpm,
    /// Input, cache writes, and weighted output tokens per minute.
    #[strum(serialize = "wtpm")]
    Wtpm,
    /// Tokens per UTC day, whose window is `YYYY-MM-DD`.
    #[strum(serialize = "tpd")]
    Tpd,
    /// Requests per UTC day.
    #[strum(serialize = "rpd")]
    Rpd,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Counter {
    pub scope: Scope,
    pub deployment_id: String,
    pub model: Option<String>,
    /// `HH-MM` for a per-minute kind, `YYYY-MM-DD` for a per-day one.
    pub window: String,
    pub kind: Kind,
}

impl Counter {
    /// `global_router:{id}:{model}:{kind}:{window}` or `{id}:{model}:{kind}:{window}`, where Python
    /// formats a missing model as `None`. A `:` or `%` in the id is percent-encoded, so an id and
    /// model that join to the same text keep separate counters. Public only for the hosts that hand
    /// a counter's key back to their callers.
    pub fn key(&self) -> String {
        let kind: &str = self.kind.into();
        let model = self.model.as_deref().unwrap_or("None");
        let id = self.deployment_id.replace('%', "%25").replace(':', "%3A");
        let window = &self.window;
        match self.scope {
            Scope::GlobalRouter => format!("global_router:{id}:{model}:{kind}:{window}"),
            Scope::Deployment => format!("{id}:{model}:{kind}:{window}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::{Counter, Kind, Scope};

    fn key(scope: Scope, deployment_id: &str, model: &str) -> String {
        Counter {
            scope,
            deployment_id: deployment_id.to_owned(),
            model: Some(model.to_owned()),
            window: "12-34".to_owned(),
            kind: Kind::Rpm,
        }
        .key()
    }

    #[rstest]
    #[case::plain_id("dep", "openai/m:free", "dep:openai/m:free:rpm:12-34")]
    #[case::colon_in_the_id("azure:eu", "openai/m", "azure%3Aeu:openai/m:rpm:12-34")]
    #[case::percent_in_the_id("azure%3Aeu", "openai/m", "azure%253Aeu:openai/m:rpm:12-34")]
    fn only_the_deployment_id_is_encoded(
        #[case] deployment_id: &str,
        #[case] model: &str,
        #[case] expected: &str,
    ) {
        assert_eq!(key(Scope::Deployment, deployment_id, model), expected);
    }

    #[rstest]
    #[case::the_id_runs_into_the_model(("east", "openai/x:openai/y"), ("east:openai/x", "openai/y"))]
    #[case::the_id_spells_an_encoded_colon(("azure:eu", "openai/m"), ("azure%3Aeu", "openai/m"))]
    fn two_deployments_never_share_a_counter(
        #[values(Scope::GlobalRouter, Scope::Deployment)] scope: Scope,
        #[case] one: (&str, &str),
        #[case] other: (&str, &str),
    ) {
        assert_ne!(key(scope, one.0, one.1), key(scope, other.0, other.1));
    }
}
