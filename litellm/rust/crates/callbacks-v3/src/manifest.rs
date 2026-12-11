//! A callback's manifest: its subscriptions, named outputs, capabilities and selection, and the
//! load-time check that it only writes what its hooks allow and only uses granted capabilities.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::contract::{Activation, CapabilityKind, FailPolicy, Hook, Record};
use crate::key::Key;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Subscription {
    pub hook: Hook,
    pub handler: String,
    /// `None` reads every surface lazily and is planned as reading everything.
    pub reads: Option<Vec<Key>>,
    pub writes: Vec<Key>,
    pub may_abort: bool,
    pub parallel: bool,
    pub awaited: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputDecl {
    pub name: String,
    pub type_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CapabilityDecl {
    pub kind: CapabilityKind,
    pub name: String,
    /// Defaults to the callback's name for namespaced kinds.
    pub namespace: Option<String>,
    pub fail_policy: FailPolicy,
    pub deadline_ms: u32,
    pub hosts: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Selection {
    pub name: String,
    pub activation: Activation,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub selection: Selection,
    pub subscriptions: Vec<Subscription>,
    pub outputs: Vec<OutputDecl>,
    pub capabilities: Vec<CapabilityDecl>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grant {
    pub callback: String,
    pub kind: CapabilityKind,
    pub namespace: Option<String>,
}

/// The capabilities config grants, by callback.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grants {
    pub granted: Vec<Grant>,
}

/// Why a manifest cannot load. Every variant is a mistake in the callback or in config.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ManifestError {
    #[error("callback name {name:?} {fault}")]
    InvalidName { name: String, fault: NameFault },
    #[error("callback {callback} output name {name:?} must not contain '.' or ':'")]
    InvalidOutputName { callback: String, name: String },
    #[error("callback {callback} declares output {name} more than once")]
    DuplicateOutput { callback: String, name: String },
    #[error("callback {callback} subscribes to {hook} more than once")]
    DuplicateSubscription { callback: String, hook: Hook },
    #[error("callback {callback} cannot write {key} in {hook} because {fault}")]
    WriteNotAllowed {
        callback: String,
        hook: Hook,
        key: Key,
        fault: WriteFault,
    },
    #[error("callback {callback} cannot read {key} in {hook}")]
    ReadNotAvailable {
        callback: String,
        hook: Hook,
        key: Key,
    },
    #[error("callback {callback} may abort in {hook}, which cannot abort")]
    AbortNotAllowed { callback: String, hook: Hook },
    #[error("callback {callback} awaits {hook} but writes or aborts there")]
    AwaitedNotReader { callback: String, hook: Hook },
    #[error(
        "callback {callback} runs {hook} in parallel but is not a validator that may abort and writes nothing"
    )]
    ParallelNotValidator { callback: String, hook: Hook },
    #[error("callback {callback} declares capability {name} more than once")]
    DuplicateCapability { callback: String, name: String },
    #[error("callback {callback} gives capability {name} a namespace, which {kind} does not take")]
    NamespaceNotSupported {
        callback: String,
        name: String,
        kind: CapabilityKind,
    },
    #[error(
        "callback {callback} capability {name} ({kind} {namespace:?}) is not granted by config"
    )]
    CapabilityNotGranted {
        callback: String,
        name: String,
        kind: CapabilityKind,
        namespace: Option<String>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum NameFault {
    #[error("must be non-empty lowercase")]
    NotLowercase,
    #[error("must not contain '.' or ':'")]
    Separator,
    #[error("collides with a surface prefix")]
    Reserved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WriteFault {
    #[error("the surface is read-only")]
    ReadOnlySurface,
    #[error("the hook does not let handlers write that surface")]
    SurfaceNotInHook,
    #[error("the record is not writable in this hook")]
    Record,
    #[error("it is not this hook's writable value")]
    HookValue,
    #[error("only the declaring callback writes its outputs")]
    ForeignOutput,
    #[error("the output is not declared")]
    UndeclaredOutput,
    #[error("capability namespaces are declared as capabilities, not written")]
    Namespace,
}

const RESERVED_NAMES: [&str; 5] = ["request", "provider", "response", "route", "metadata"];

fn has_separator(name: &str) -> bool {
    name.contains(['.', ':'])
}

fn name_fault(name: &str) -> Option<NameFault> {
    if name.is_empty() || name != name.to_lowercase() {
        return Some(NameFault::NotLowercase);
    }
    if has_separator(name) {
        return Some(NameFault::Separator);
    }
    RESERVED_NAMES
        .contains(&name)
        .then_some(NameFault::Reserved)
}

fn first_duplicate<'a, T: Eq + std::hash::Hash + 'a>(
    items: impl IntoIterator<Item = &'a T>,
) -> Option<&'a T> {
    let mut seen = HashSet::new();
    items.into_iter().find(|item| !seen.insert(*item))
}

impl CapabilityDecl {
    /// The namespace this capability's state lives under. `None` for kinds without namespaces.
    pub fn effective_namespace<'a>(&'a self, callback: &'a str) -> Option<&'a str> {
        effective_namespace(self.kind, self.namespace.as_deref(), callback)
    }
}

fn effective_namespace<'a>(
    kind: CapabilityKind,
    namespace: Option<&'a str>,
    callback: &'a str,
) -> Option<&'a str> {
    kind.namespaced().then(|| namespace.unwrap_or(callback))
}

impl Grants {
    pub fn allows(&self, callback: &str, capability: &CapabilityDecl) -> bool {
        let wanted = capability.effective_namespace(callback);
        self.granted.iter().any(|grant| {
            grant.callback == callback
                && grant.kind == capability.kind
                && effective_namespace(grant.kind, grant.namespace.as_deref(), callback) == wanted
        })
    }
}

impl Manifest {
    pub fn callback(&self) -> &str {
        &self.selection.name
    }

    pub fn validate(&self, grants: &Grants) -> Result<(), ManifestError> {
        let callback = self.callback();
        if let Some(fault) = name_fault(callback) {
            return Err(ManifestError::InvalidName {
                name: callback.to_owned(),
                fault,
            });
        }
        self.validate_outputs()?;
        if let Some(hook) = first_duplicate(
            self.subscriptions
                .iter()
                .map(|subscription| &subscription.hook),
        ) {
            return Err(ManifestError::DuplicateSubscription {
                callback: callback.to_owned(),
                hook: *hook,
            });
        }
        self.subscriptions
            .iter()
            .try_for_each(|subscription| self.validate_subscription(subscription))?;
        self.validate_capabilities(grants)
    }

    fn validate_outputs(&self) -> Result<(), ManifestError> {
        let callback = self.callback().to_owned();
        if let Some(output) = self
            .outputs
            .iter()
            .find(|output| output.name.is_empty() || has_separator(&output.name))
        {
            return Err(ManifestError::InvalidOutputName {
                callback,
                name: output.name.clone(),
            });
        }
        match first_duplicate(self.outputs.iter().map(|output| &output.name)) {
            Some(name) => Err(ManifestError::DuplicateOutput {
                callback,
                name: name.clone(),
            }),
            None => Ok(()),
        }
    }

    fn validate_subscription(&self, subscription: &Subscription) -> Result<(), ManifestError> {
        let callback = self.callback().to_owned();
        let hook = subscription.hook;
        if let Some((key, fault)) = subscription
            .writes
            .iter()
            .find_map(|key| Some((key, self.write_fault(hook, key)?)))
        {
            return Err(ManifestError::WriteNotAllowed {
                callback,
                hook,
                key: key.clone(),
                fault,
            });
        }
        let reads = subscription.reads.iter().flatten();
        if let Some(key) = reads.into_iter().find(|key| !readable(hook, key)) {
            return Err(ManifestError::ReadNotAvailable {
                callback,
                hook,
                key: key.clone(),
            });
        }
        if subscription.may_abort && !hook.may_abort() {
            return Err(ManifestError::AbortNotAllowed { callback, hook });
        }
        let writes = !subscription.writes.is_empty();
        if subscription.awaited && (writes || subscription.may_abort) {
            return Err(ManifestError::AwaitedNotReader { callback, hook });
        }
        if subscription.parallel && (writes || !subscription.may_abort) {
            return Err(ManifestError::ParallelNotValidator { callback, hook });
        }
        Ok(())
    }

    fn write_fault(&self, hook: Hook, key: &Key) -> Option<WriteFault> {
        match key {
            Key::Surface { surface } if !surface.writable() => Some(WriteFault::ReadOnlySurface),
            Key::Surface { surface } => {
                (!hook.writes().contains(surface)).then_some(WriteFault::SurfaceNotInHook)
            }
            Key::Record { record } => {
                (*record != Record::Error || !hook.writes_error()).then_some(WriteFault::Record)
            }
            Key::HookValue { name } => {
                let writable = hook
                    .hook_value()
                    .is_some_and(|value| value.writable && value.name == name);
                (!writable).then_some(WriteFault::HookValue)
            }
            Key::Output { callback, .. } if callback != self.callback() => {
                Some(WriteFault::ForeignOutput)
            }
            Key::Output { name, .. } => {
                let declared = self.outputs.iter().any(|output| &output.name == name);
                (!declared).then_some(WriteFault::UndeclaredOutput)
            }
            Key::Namespace { .. } => Some(WriteFault::Namespace),
        }
    }

    fn validate_capabilities(&self, grants: &Grants) -> Result<(), ManifestError> {
        let callback = self.callback().to_owned();
        if let Some(name) =
            first_duplicate(self.capabilities.iter().map(|capability| &capability.name))
        {
            return Err(ManifestError::DuplicateCapability {
                callback,
                name: name.clone(),
            });
        }
        if let Some(capability) = self
            .capabilities
            .iter()
            .find(|capability| !capability.kind.namespaced() && capability.namespace.is_some())
        {
            return Err(ManifestError::NamespaceNotSupported {
                callback,
                name: capability.name.clone(),
                kind: capability.kind,
            });
        }
        match self
            .capabilities
            .iter()
            .find(|capability| !grants.allows(&callback, capability))
        {
            Some(capability) => Err(ManifestError::CapabilityNotGranted {
                name: capability.name.clone(),
                kind: capability.kind,
                namespace: capability.effective_namespace(&callback).map(str::to_owned),
                callback,
            }),
            None => Ok(()),
        }
    }
}

fn readable(hook: Hook, key: &Key) -> bool {
    match key {
        Key::Surface { .. } | Key::Record { .. } | Key::Output { .. } => true,
        Key::HookValue { name } => hook.hook_value().is_some_and(|value| value.name == name),
        Key::Namespace { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::contract::Surface;

    const CALLBACK: &str = "budgets";

    fn surface(surface: Surface) -> Key {
        Key::Surface { surface }
    }

    fn output(callback: &str, name: &str) -> Key {
        Key::Output {
            callback: callback.to_owned(),
            name: name.to_owned(),
        }
    }

    fn hook_value(name: &str) -> Key {
        Key::HookValue {
            name: name.to_owned(),
        }
    }

    fn namespace(namespace: &str) -> Key {
        Key::Namespace {
            capability: CapabilityKind::Counters,
            namespace: namespace.to_owned(),
        }
    }

    fn subscription(hook: Hook) -> Subscription {
        Subscription {
            hook,
            handler: "handle".to_owned(),
            reads: None,
            writes: Vec::new(),
            may_abort: false,
            parallel: false,
            awaited: false,
        }
    }

    fn writing(hook: Hook, key: Key) -> Subscription {
        Subscription {
            writes: vec![key],
            ..subscription(hook)
        }
    }

    fn reading(hook: Hook, key: Key) -> Subscription {
        Subscription {
            reads: Some(vec![key]),
            ..subscription(hook)
        }
    }

    fn validator(hook: Hook) -> Subscription {
        Subscription {
            may_abort: true,
            parallel: true,
            ..subscription(hook)
        }
    }

    fn capability(kind: CapabilityKind, name: &str, namespace: Option<&str>) -> CapabilityDecl {
        CapabilityDecl {
            kind,
            name: name.to_owned(),
            namespace: namespace.map(str::to_owned),
            fail_policy: FailPolicy::FailClosed,
            deadline_ms: 50,
            hosts: Vec::new(),
        }
    }

    fn grant(callback: &str, kind: CapabilityKind, namespace: Option<&str>) -> Grant {
        Grant {
            callback: callback.to_owned(),
            kind,
            namespace: namespace.map(str::to_owned),
        }
    }

    fn manifest(subscriptions: Vec<Subscription>) -> Manifest {
        Manifest {
            selection: Selection {
                name: CALLBACK.to_owned(),
                activation: Activation::DefaultOn,
            },
            subscriptions,
            outputs: vec![OutputDecl {
                name: "reservation".to_owned(),
                type_name: "Reservation".to_owned(),
            }],
            capabilities: Vec::new(),
        }
    }

    fn named(name: &str) -> Manifest {
        Manifest {
            selection: Selection {
                name: name.to_owned(),
                activation: Activation::DefaultOn,
            },
            ..manifest(vec![])
        }
    }

    fn with_capabilities(capabilities: Vec<CapabilityDecl>) -> Manifest {
        Manifest {
            capabilities,
            ..manifest(vec![])
        }
    }

    fn with_outputs(names: &[&str]) -> Manifest {
        let outputs = names
            .iter()
            .map(|name| OutputDecl {
                name: (*name).to_owned(),
                type_name: "T".to_owned(),
            })
            .collect();
        Manifest {
            outputs,
            ..manifest(vec![])
        }
    }

    fn write_error(hook: Hook, key: Key, fault: WriteFault) -> ManifestError {
        ManifestError::WriteNotAllowed {
            callback: CALLBACK.to_owned(),
            hook,
            key,
            fault,
        }
    }

    #[rstest]
    #[case::writable_surface(manifest(vec![writing(Hook::PreCall, surface(Surface::RequestMessages))]))]
    #[case::error_in_post_call(manifest(vec![writing(Hook::PostCall, Key::Record { record: Record::Error })]))]
    #[case::own_hook_value(manifest(vec![writing(Hook::StreamChunk, hook_value("stream_chunk"))]))]
    #[case::own_declared_output(manifest(vec![writing(Hook::PreCall, output(CALLBACK, "reservation"))]))]
    #[case::reads_another_callbacks_output(manifest(vec![reading(Hook::PreCall, output("auth", "tier"))]))]
    #[case::reads_read_only_surface(manifest(vec![reading(Hook::PostCall, surface(Surface::ProviderResponse))]))]
    #[case::reads_own_hook_value(manifest(vec![reading(Hook::PostCall, hook_value("call_result"))]))]
    #[case::validator(manifest(vec![validator(Hook::PreCall)]))]
    #[case::one_subscription_on_each_of_two_hooks(manifest(vec![subscription(Hook::PreCall), subscription(Hook::PostCall)]))]
    #[case::awaited_reader(manifest(vec![Subscription { awaited: true, ..subscription(Hook::PostCall) }]))]
    #[case::name_with_digits_and_underscore(named("team_budgets_2"))]
    fn a_valid_manifest_loads(#[case] manifest: Manifest) {
        assert_eq!(manifest.validate(&Grants::default()), Ok(()));
    }

    #[rstest]
    #[case::uppercase(named("Budgets"), NameFault::NotLowercase)]
    #[case::empty(named(""), NameFault::NotLowercase)]
    #[case::dot(named("my.budgets"), NameFault::Separator)]
    #[case::colon(named("counters:x"), NameFault::Separator)]
    #[case::request_prefix(named("request"), NameFault::Reserved)]
    #[case::provider_prefix(named("provider"), NameFault::Reserved)]
    #[case::response_prefix(named("response"), NameFault::Reserved)]
    #[case::route(named("route"), NameFault::Reserved)]
    #[case::metadata(named("metadata"), NameFault::Reserved)]
    fn a_callback_name_that_could_be_confused_with_a_key_is_rejected(
        #[case] manifest: Manifest,
        #[case] fault: NameFault,
    ) {
        assert_eq!(
            manifest.validate(&Grants::default()),
            Err(ManifestError::InvalidName {
                name: manifest.selection.name.clone(),
                fault
            }),
        );
    }

    #[rstest]
    #[case::dot(with_outputs(&["a.b"]), ManifestError::InvalidOutputName { callback: CALLBACK.to_owned(), name: "a.b".to_owned() })]
    #[case::colon(with_outputs(&["a:b"]), ManifestError::InvalidOutputName { callback: CALLBACK.to_owned(), name: "a:b".to_owned() })]
    #[case::duplicate(with_outputs(&["a", "b", "a"]), ManifestError::DuplicateOutput { callback: CALLBACK.to_owned(), name: "a".to_owned() })]
    fn a_bad_output_declaration_is_rejected(
        #[case] manifest: Manifest,
        #[case] expected: ManifestError,
    ) {
        assert_eq!(manifest.validate(&Grants::default()), Err(expected));
    }

    #[rstest]
    #[case::surface_the_hook_does_not_write(
        writing(Hook::PreRoute, surface(Surface::Metadata)),
        write_error(
            Hook::PreRoute,
            surface(Surface::Metadata),
            WriteFault::SurfaceNotInHook
        )
    )]
    #[case::read_only_surface(
        writing(Hook::PostCall, surface(Surface::ProviderResponse)),
        write_error(
            Hook::PostCall,
            surface(Surface::ProviderResponse),
            WriteFault::ReadOnlySurface
        )
    )]
    #[case::record_other_than_error(
        writing(Hook::PostCall, Key::Record { record: Record::Usage }),
        write_error(Hook::PostCall, Key::Record { record: Record::Usage }, WriteFault::Record),
    )]
    #[case::error_outside_post_hooks(
        writing(Hook::PreCall, Key::Record { record: Record::Error }),
        write_error(Hook::PreCall, Key::Record { record: Record::Error }, WriteFault::Record),
    )]
    #[case::hook_value_of_another_hook(
        writing(Hook::LogPrepare, hook_value("stream_chunk")),
        write_error(Hook::LogPrepare, hook_value("stream_chunk"), WriteFault::HookValue)
    )]
    #[case::read_only_hook_value(
        writing(Hook::PostCall, hook_value("call_result")),
        write_error(Hook::PostCall, hook_value("call_result"), WriteFault::HookValue)
    )]
    #[case::another_callbacks_output(
        writing(Hook::PreCall, output("auth", "reservation")),
        write_error(
            Hook::PreCall,
            output("auth", "reservation"),
            WriteFault::ForeignOutput
        )
    )]
    #[case::undeclared_own_output(
        writing(Hook::PreCall, output(CALLBACK, "tier")),
        write_error(Hook::PreCall, output(CALLBACK, "tier"), WriteFault::UndeclaredOutput)
    )]
    #[case::namespace(
        writing(Hook::PreCall, namespace("team_daily")),
        write_error(Hook::PreCall, namespace("team_daily"), WriteFault::Namespace)
    )]
    #[case::hook_value_of_another_hook_in_reads(
        reading(Hook::PreCall, hook_value("call_result")),
        ManifestError::ReadNotAvailable { callback: CALLBACK.to_owned(), hook: Hook::PreCall, key: hook_value("call_result") },
    )]
    #[case::namespace_in_reads(
        reading(Hook::PreCall, namespace("team_daily")),
        ManifestError::ReadNotAvailable { callback: CALLBACK.to_owned(), hook: Hook::PreCall, key: namespace("team_daily") },
    )]
    #[case::abort_on_a_hook_without_outcomes(
        Subscription { may_abort: true, ..subscription(Hook::LogPrepare) },
        ManifestError::AbortNotAllowed { callback: CALLBACK.to_owned(), hook: Hook::LogPrepare },
    )]
    #[case::awaited_writer(
        Subscription { awaited: true, ..writing(Hook::PostCall, surface(Surface::Metadata)) },
        ManifestError::AwaitedNotReader { callback: CALLBACK.to_owned(), hook: Hook::PostCall },
    )]
    #[case::awaited_aborter(
        Subscription { awaited: true, may_abort: true, ..subscription(Hook::PostCall) },
        ManifestError::AwaitedNotReader { callback: CALLBACK.to_owned(), hook: Hook::PostCall },
    )]
    #[case::parallel_without_abort(
        Subscription { parallel: true, ..subscription(Hook::PreCall) },
        ManifestError::ParallelNotValidator { callback: CALLBACK.to_owned(), hook: Hook::PreCall },
    )]
    #[case::parallel_writer(
        Subscription { parallel: true, may_abort: true, ..writing(Hook::PreCall, surface(Surface::Metadata)) },
        ManifestError::ParallelNotValidator { callback: CALLBACK.to_owned(), hook: Hook::PreCall },
    )]
    fn a_subscription_breaking_its_hooks_contract_is_rejected(
        #[case] subscription: Subscription,
        #[case] expected: ManifestError,
    ) {
        assert_eq!(
            manifest(vec![subscription]).validate(&Grants::default()),
            Err(expected)
        );
    }

    #[rstest]
    fn a_second_subscription_to_the_same_hook_is_rejected() {
        let manifest = manifest(vec![
            subscription(Hook::PreCall),
            subscription(Hook::PostCall),
            validator(Hook::PreCall),
        ]);
        assert_eq!(
            manifest.validate(&Grants::default()),
            Err(ManifestError::DuplicateSubscription {
                callback: CALLBACK.to_owned(),
                hook: Hook::PreCall
            }),
        );
    }

    #[rstest]
    #[case::namespace_defaults_to_the_callback_on_both_sides(
        capability(CapabilityKind::Counters, "counters", None),
        grant(CALLBACK, CapabilityKind::Counters, None)
    )]
    #[case::explicit_callback_namespace_matches_the_default(
        capability(CapabilityKind::Kv, "kv", Some(CALLBACK)),
        grant(CALLBACK, CapabilityKind::Kv, None)
    )]
    #[case::shared_namespace(
        capability(CapabilityKind::Counters, "counters", Some("team_daily")),
        grant(CALLBACK, CapabilityKind::Counters, Some("team_daily"))
    )]
    #[case::unnamespaced_kind(
        capability(CapabilityKind::Http, "billing", None),
        grant(CALLBACK, CapabilityKind::Http, None)
    )]
    fn a_granted_capability_loads(#[case] capability: CapabilityDecl, #[case] grant: Grant) {
        let grants = Grants {
            granted: vec![grant],
        };
        assert_eq!(
            with_capabilities(vec![capability]).validate(&grants),
            Ok(())
        );
    }

    #[rstest]
    #[case::no_grant(
        capability(CapabilityKind::Counters, "counters", None),
        None,
        Some(CALLBACK)
    )]
    #[case::granted_to_another_callback(
        capability(CapabilityKind::Counters, "counters", None),
        Some(grant("auth", CapabilityKind::Counters, None)),
        Some(CALLBACK)
    )]
    #[case::granted_another_kind(
        capability(CapabilityKind::Counters, "counters", None),
        Some(grant(CALLBACK, CapabilityKind::Kv, None)),
        Some(CALLBACK)
    )]
    #[case::granted_another_namespace(
        capability(CapabilityKind::Counters, "counters", Some("team_daily")),
        Some(grant(CALLBACK, CapabilityKind::Counters, None)),
        Some("team_daily")
    )]
    #[case::unnamespaced_kind_without_grant(
        capability(CapabilityKind::Http, "billing", None),
        None,
        None
    )]
    fn an_ungranted_capability_is_rejected(
        #[case] capability: CapabilityDecl,
        #[case] grant: Option<Grant>,
        #[case] namespace: Option<&str>,
    ) {
        let grants = Grants {
            granted: grant.into_iter().collect(),
        };
        assert_eq!(
            with_capabilities(vec![capability.clone()]).validate(&grants),
            Err(ManifestError::CapabilityNotGranted {
                callback: CALLBACK.to_owned(),
                name: capability.name,
                kind: capability.kind,
                namespace: namespace.map(str::to_owned),
            }),
        );
    }

    #[rstest]
    fn a_capability_name_declared_twice_is_rejected() {
        let grants = Grants {
            granted: vec![
                grant(CALLBACK, CapabilityKind::Counters, None),
                grant(CALLBACK, CapabilityKind::Kv, None),
            ],
        };
        let manifest = with_capabilities(vec![
            capability(CapabilityKind::Counters, "store", None),
            capability(CapabilityKind::Kv, "store", None),
        ]);
        assert_eq!(
            manifest.validate(&grants),
            Err(ManifestError::DuplicateCapability {
                callback: CALLBACK.to_owned(),
                name: "store".to_owned()
            }),
        );
    }

    #[rstest]
    fn a_namespace_on_an_unnamespaced_kind_is_rejected() {
        let grants = Grants {
            granted: vec![grant(CALLBACK, CapabilityKind::Http, Some("x"))],
        };
        assert_eq!(
            with_capabilities(vec![capability(CapabilityKind::Http, "billing", Some("x"))])
                .validate(&grants),
            Err(ManifestError::NamespaceNotSupported {
                callback: CALLBACK.to_owned(),
                name: "billing".to_owned(),
                kind: CapabilityKind::Http,
            }),
        );
    }

    #[derive(Deserialize)]
    struct Wire {
        manifest: Manifest,
        grants: Grants,
    }

    #[rstest]
    fn the_python_wire_fixture_deserializes_to_the_manifest_it_describes() {
        let wire: Wire =
            serde_json::from_str(include_str!("../tests/fixtures/manifest_wire.json")).unwrap();
        let expected = Manifest {
            selection: Selection {
                name: CALLBACK.to_owned(),
                activation: Activation::Required,
            },
            subscriptions: vec![
                Subscription {
                    hook: Hook::PreCall,
                    handler: "reserve".to_owned(),
                    reads: Some(vec![
                        surface(Surface::RequestParams),
                        Key::Record {
                            record: Record::KeyLimits,
                        },
                        output("auth", "tier"),
                    ]),
                    writes: vec![surface(Surface::Metadata), output(CALLBACK, "reservation")],
                    may_abort: true,
                    parallel: false,
                    awaited: false,
                },
                Subscription {
                    handler: "redact".to_owned(),
                    ..writing(Hook::StreamChunk, hook_value("stream_chunk"))
                },
                Subscription {
                    handler: "settle".to_owned(),
                    awaited: true,
                    ..reading(Hook::PostCall, hook_value("call_result"))
                },
            ],
            outputs: vec![OutputDecl {
                name: "reservation".to_owned(),
                type_name: "BudgetReservation".to_owned(),
            }],
            capabilities: vec![
                capability(CapabilityKind::Counters, "counters", Some("team_daily")),
                CapabilityDecl {
                    fail_policy: FailPolicy::FailOpen,
                    deadline_ms: 200,
                    hosts: vec!["billing.internal".to_owned()],
                    ..capability(CapabilityKind::Http, "billing", None)
                },
            ],
        };
        assert_eq!(wire.manifest, expected);
        assert_eq!(wire.manifest.validate(&wire.grants), Ok(()));
    }
}
