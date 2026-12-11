//! Turns the loaded manifests into one [`HookPlan`] per hook.
//!
//! Each manifest is validated against the config's grants, every key the manifests mention is
//! numbered, and a counters or kv namespace becomes a planner key once two or more callbacks
//! declare it (validation already proved each declaration granted). The draft does not know
//! which hook touches which capability, so a callback's shared namespaces apply to all of its
//! subscriptions. Records are readable without declaring them, so a declared read set always
//! includes them and a writer of `error` orders before every later reader.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use strum::VariantArray;

use crate::contract::{Hook, Record};
use crate::key::{Key, KeySet, KeySpace};
use crate::manifest::{Grants, Manifest, ManifestError};
use crate::planner::{HookPlan, PlanEntry, plan_hook};

#[derive(Debug, thiserror::Error)]
pub enum ResolveError {
    #[error(transparent)]
    Invalid(#[from] ManifestError),
    #[error("more than one callback is named {callback}")]
    DuplicateCallback { callback: String },
}

/// Every hook's plan over the numbered keys of the loaded config. Positions in a plan are
/// indexes into the manifests in config order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plans {
    pub keys: KeySpace,
    pub hooks: BTreeMap<Hook, HookPlan>,
}

fn namespace_keys(manifest: &Manifest) -> BTreeSet<Key> {
    manifest
        .capabilities
        .iter()
        .filter_map(|capability| {
            let namespace = capability.effective_namespace(manifest.callback())?;
            Some(Key::Namespace {
                capability: capability.kind,
                namespace: namespace.to_owned(),
            })
        })
        .collect()
}

fn shared_namespaces(manifests: &[Manifest]) -> HashSet<Key> {
    let (_, shared) = manifests.iter().flat_map(namespace_keys).fold(
        (HashSet::new(), HashSet::new()),
        |(mut seen, mut shared), key| {
            if !seen.insert(key.clone()) {
                shared.insert(key);
            }
            (seen, shared)
        },
    );
    shared
}

fn mentioned(manifest: &Manifest) -> impl Iterator<Item = Key> + '_ {
    let outputs = manifest.outputs.iter().map(|output| Key::Output {
        callback: manifest.callback().to_owned(),
        name: output.name.clone(),
    });
    let subscribed = manifest.subscriptions.iter().flat_map(|subscription| {
        subscription
            .reads
            .iter()
            .flatten()
            .chain(&subscription.writes)
            .cloned()
    });
    outputs.chain(subscribed)
}

fn check_unique_names(manifests: &[Manifest]) -> Result<(), ResolveError> {
    let mut seen = HashSet::new();
    match manifests
        .iter()
        .map(Manifest::callback)
        .find(|callback| !seen.insert(*callback))
    {
        Some(callback) => Err(ResolveError::DuplicateCallback {
            callback: callback.to_owned(),
        }),
        None => Ok(()),
    }
}

/// Validates every manifest and plans every hook. A hook nobody subscribes to gets an empty plan.
pub fn resolve(manifests: &[Manifest], grants: &Grants) -> Result<Plans, ResolveError> {
    manifests
        .iter()
        .try_for_each(|manifest| manifest.validate(grants))?;
    check_unique_names(manifests)?;
    let shared = shared_namespaces(manifests);
    let keys = KeySpace::new(
        manifests
            .iter()
            .flat_map(mentioned)
            .chain(shared.iter().cloned()),
    );
    let records = keys.set(
        Record::VARIANTS
            .iter()
            .map(|record| Key::Record { record: *record }),
    );
    let namespaces: Vec<KeySet> = manifests
        .iter()
        .map(|manifest| {
            keys.set(
                namespace_keys(manifest)
                    .into_iter()
                    .filter(|key| shared.contains(key)),
            )
        })
        .collect();
    let entries = |hook: Hook| -> Vec<PlanEntry> {
        manifests
            .iter()
            .enumerate()
            .flat_map(|(position, manifest)| {
                manifest
                    .subscriptions
                    .iter()
                    .filter(move |subscription| subscription.hook == hook)
                    .map(move |subscription| (position, subscription))
            })
            .map(|(position, subscription)| PlanEntry {
                position,
                reads: subscription
                    .reads
                    .as_ref()
                    .map(|reads| keys.set(reads).union(&records)),
                writes: keys.set(&subscription.writes),
                namespaces: namespaces[position].clone(),
                may_abort: subscription.may_abort,
                parallel: subscription.parallel,
                awaited: subscription.awaited,
            })
            .collect()
    };
    let hooks = Hook::VARIANTS
        .iter()
        .map(|hook| (*hook, plan_hook(&entries(*hook))))
        .collect();
    Ok(Plans { keys, hooks })
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;
    use crate::contract::{Activation, CapabilityKind, FailPolicy, Surface};
    use crate::manifest::{CapabilityDecl, Grant, OutputDecl, Selection, Subscription};

    fn surface(surface: Surface) -> Key {
        Key::Surface { surface }
    }

    fn subscription(hook: Hook, reads: Option<Vec<Key>>, writes: Vec<Key>) -> Subscription {
        Subscription {
            hook,
            handler: "handle".to_owned(),
            reads,
            writes,
            may_abort: false,
            parallel: false,
            awaited: false,
        }
    }

    fn manifest(name: &str, subscriptions: Vec<Subscription>) -> Manifest {
        Manifest {
            selection: Selection {
                name: name.to_owned(),
                activation: Activation::DefaultOn,
            },
            subscriptions,
            outputs: Vec::new(),
            capabilities: Vec::new(),
        }
    }

    fn counters(namespace: Option<&str>) -> CapabilityDecl {
        CapabilityDecl {
            kind: CapabilityKind::Counters,
            name: "counters".to_owned(),
            namespace: namespace.map(str::to_owned),
            fail_policy: FailPolicy::FailOpen,
            deadline_ms: 50,
            hosts: Vec::new(),
        }
    }

    fn counting(name: &str, namespace: Option<&str>) -> Manifest {
        Manifest {
            capabilities: vec![counters(namespace)],
            ..manifest(
                name,
                vec![subscription(Hook::PreCall, Some(Vec::new()), Vec::new())],
            )
        }
    }

    fn grant(callback: &str, namespace: Option<&str>) -> Grant {
        Grant {
            callback: callback.to_owned(),
            kind: CapabilityKind::Counters,
            namespace: namespace.map(str::to_owned),
        }
    }

    fn pre_call(plans: &Plans) -> &HookPlan {
        &plans.hooks[&Hook::PreCall]
    }

    #[rstest]
    #[case::same_namespace_orders(Some("team_daily"), Some("team_daily"), vec![vec![0], vec![1]], vec![])]
    #[case::default_namespaces_do_not_share(None, None, vec![], vec![0, 1])]
    #[case::different_namespaces_do_not_share(Some("a"), Some("b"), vec![], vec![0, 1])]
    fn namespaces_declared_by_two_callbacks_order_them(
        #[case] first: Option<&str>,
        #[case] second: Option<&str>,
        #[case] stages: Vec<Vec<usize>>,
        #[case] off_path: Vec<usize>,
    ) {
        let grants = Grants {
            granted: vec![grant("first", first), grant("second", second)],
        };
        let plans = resolve(
            &[counting("first", first), counting("second", second)],
            &grants,
        )
        .unwrap();
        assert_eq!(pre_call(&plans).writer_stages, stages);
        assert_eq!(pre_call(&plans).off_path, off_path);
    }

    #[rstest]
    fn a_reader_of_another_callbacks_output_follows_its_writer() {
        let reservation = Key::Output {
            callback: "budgets".to_owned(),
            name: "reservation".to_owned(),
        };
        let budgets = Manifest {
            outputs: vec![OutputDecl {
                name: "reservation".to_owned(),
                type_name: "Reservation".to_owned(),
            }],
            ..manifest(
                "budgets",
                vec![subscription(
                    Hook::PreCall,
                    Some(Vec::new()),
                    vec![reservation.clone()],
                )],
            )
        };
        let reader = manifest(
            "reader",
            vec![subscription(
                Hook::PreCall,
                Some(vec![reservation]),
                vec![surface(Surface::Metadata)],
            )],
        );
        let unrelated = manifest(
            "unrelated",
            vec![subscription(
                Hook::PreCall,
                Some(Vec::new()),
                vec![surface(Surface::RequestHeaders)],
            )],
        );
        let plans = resolve(&[budgets, reader, unrelated], &Grants::default()).unwrap();
        assert_eq!(pre_call(&plans).writer_stages, vec![vec![0, 2], vec![1]]);
    }

    #[rstest]
    fn an_error_writer_orders_before_a_later_handler_that_never_declared_reading_it() {
        let error = Key::Record {
            record: Record::Error,
        };
        let plans = resolve(
            &[
                manifest(
                    "fixer",
                    vec![subscription(Hook::PostCall, Some(Vec::new()), vec![error])],
                ),
                manifest(
                    "tagger",
                    vec![subscription(
                        Hook::PostCall,
                        Some(Vec::new()),
                        vec![surface(Surface::Metadata)],
                    )],
                ),
            ],
            &Grants::default(),
        )
        .unwrap();
        assert_eq!(
            plans.hooks[&Hook::PostCall].writer_stages,
            vec![vec![0], vec![1]]
        );
    }

    #[rstest]
    fn every_hook_gets_a_plan_and_each_subscription_lands_in_its_own_hook() {
        let plans = resolve(
            &[manifest(
                "logger",
                vec![subscription(Hook::LogPrepare, None, Vec::new())],
            )],
            &Grants::default(),
        )
        .unwrap();
        assert_eq!(plans.hooks.len(), Hook::VARIANTS.len());
        assert_eq!(plans.hooks[&Hook::LogPrepare].off_path, vec![0]);
        assert_eq!(pre_call(&plans), &HookPlan::default());
    }

    #[rstest]
    fn an_ungranted_capability_fails_resolution() {
        let result = resolve(&[counting("first", None)], &Grants::default());
        assert!(matches!(
            result,
            Err(ResolveError::Invalid(
                ManifestError::CapabilityNotGranted { .. }
            ))
        ));
    }

    #[rstest]
    fn two_callbacks_with_one_name_fail_resolution() {
        let result = resolve(
            &[manifest("same", Vec::new()), manifest("same", Vec::new())],
            &Grants::default(),
        );
        assert!(matches!(
            result,
            Err(ResolveError::DuplicateCallback { .. })
        ));
    }
}
