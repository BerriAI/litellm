//! Orders one hook's handlers into stages.
//!
//! Blocking writers go into dependency levels over keys, with config order breaking ties so a
//! plan behaves like running the handlers in list order. Patches apply when a stage ends, so a
//! handler that only reads a key may share a stage with a later writer of it. Validators (abort
//! only, parallel, no writes, no shared namespace) then run together in one stage, then awaited
//! readers, and off-path readers run after the response.

use serde::{Deserialize, Serialize};

use crate::key::KeySet;

/// One subscription resolved against the loaded [`crate::KeySpace`]. `position` is the
/// callback's place in config order, which breaks ties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    pub position: usize,
    pub reads: Option<KeySet>,
    pub writes: KeySet,
    pub namespaces: KeySet,
    pub may_abort: bool,
    pub parallel: bool,
    pub awaited: bool,
}

/// Entry positions by stage. `writer_stages` run first in order, then `validators` together,
/// then `awaited`, and `off_path` runs after the response.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookPlan {
    pub writer_stages: Vec<Vec<usize>>,
    pub validators: Vec<usize>,
    pub awaited: Vec<usize>,
    pub off_path: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Writer,
    Validator,
    Awaited,
    OffPath,
}

impl PlanEntry {
    fn role(&self) -> Role {
        let writes = !self.writes.is_empty();
        let shares = !self.namespaces.is_empty();
        match (writes, shares, self.may_abort) {
            (false, false, true) if self.parallel => Role::Validator,
            (false, false, false) if self.awaited => Role::Awaited,
            (false, false, false) => Role::OffPath,
            _ => Role::Writer,
        }
    }

    fn reads_any(&self, keys: &KeySet) -> bool {
        match &self.reads {
            None => !keys.is_empty(),
            Some(reads) => reads.intersects(keys),
        }
    }

    fn must_follow(&self, prior: &Self) -> bool {
        self.reads_any(&prior.writes)
            || self.writes.intersects(&prior.writes)
            || self.namespaces.intersects(&prior.namespaces)
    }
}

fn level(placed: &[(&PlanEntry, usize)], entry: &PlanEntry) -> usize {
    placed
        .iter()
        .filter_map(|(prior, level)| {
            if entry.must_follow(prior) {
                Some(level + 1)
            } else if prior.reads_any(&entry.writes) {
                Some(*level)
            } else {
                None
            }
        })
        .max()
        .unwrap_or(0)
}

fn writer_stages(writers: &[&PlanEntry]) -> Vec<Vec<usize>> {
    let placed = writers.iter().fold(Vec::new(), |mut placed, writer| {
        let at = level(&placed, writer);
        placed.push((*writer, at));
        placed
    });
    let depth = placed.iter().map(|(_, at)| at + 1).max().unwrap_or(0);
    (0..depth)
        .map(|stage| {
            placed
                .iter()
                .filter(|(_, at)| *at == stage)
                .map(|(entry, _)| entry.position)
                .collect()
        })
        .collect()
}

/// Plans one hook. Entries may come in any order, `position` decides config order.
pub fn plan_hook(entries: &[PlanEntry]) -> HookPlan {
    let mut ordered: Vec<&PlanEntry> = entries.iter().collect();
    ordered.sort_by_key(|entry| entry.position);
    let positions = |role: Role| -> Vec<usize> {
        ordered
            .iter()
            .filter(|entry| entry.role() == role)
            .map(|entry| entry.position)
            .collect()
    };
    let writers: Vec<&PlanEntry> = ordered
        .iter()
        .copied()
        .filter(|entry| entry.role() == Role::Writer)
        .collect();
    HookPlan {
        writer_stages: writer_stages(&writers),
        validators: positions(Role::Validator),
        awaited: positions(Role::Awaited),
        off_path: positions(Role::OffPath),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    const X: usize = 0;
    const Y: usize = 1;
    const Z: usize = 2;
    const SHARED: usize = 3;
    const OTHER_NAMESPACE: usize = 4;

    fn set(keys: &[usize]) -> KeySet {
        keys.iter().copied().collect()
    }

    fn entry(position: usize) -> PlanEntry {
        PlanEntry {
            position,
            reads: Some(KeySet::default()),
            writes: KeySet::default(),
            namespaces: KeySet::default(),
            may_abort: false,
            parallel: false,
            awaited: false,
        }
    }

    fn writer(position: usize, reads: &[usize], writes: &[usize]) -> PlanEntry {
        PlanEntry {
            reads: Some(set(reads)),
            writes: set(writes),
            ..entry(position)
        }
    }

    fn validator(position: usize) -> PlanEntry {
        PlanEntry {
            may_abort: true,
            parallel: true,
            ..entry(position)
        }
    }

    fn sharing(position: usize, namespace: usize) -> PlanEntry {
        PlanEntry {
            namespaces: set(&[namespace]),
            ..entry(position)
        }
    }

    fn stages(plan: &HookPlan) -> Vec<Vec<usize>> {
        plan.writer_stages.clone()
    }

    #[rstest]
    #[case::conflicting_writers_order_by_position(
        vec![writer(0, &[], &[X]), writer(1, &[], &[X])],
        vec![vec![0], vec![1]],
    )]
    #[case::non_conflicting_writers_share_a_stage(
        vec![writer(0, &[], &[X]), writer(1, &[], &[Y])],
        vec![vec![0, 1]],
    )]
    #[case::reader_before_writer_shares_its_stage(
        vec![writer(0, &[X], &[Y]), writer(1, &[], &[X])],
        vec![vec![0, 1]],
    )]
    #[case::reader_after_writer_goes_to_the_next_level(
        vec![writer(0, &[], &[X]), writer(1, &[X], &[Y])],
        vec![vec![0], vec![1]],
    )]
    #[case::may_abort_writer_gets_no_level_of_its_own(
        vec![PlanEntry { may_abort: true, ..writer(0, &[], &[X]) }, writer(1, &[], &[Y])],
        vec![vec![0, 1]],
    )]
    #[case::serial_abort_without_writes_is_a_writer_level_entry(
        vec![PlanEntry { parallel: false, ..validator(0) }, writer(1, &[], &[X])],
        vec![vec![0, 1]],
    )]
    #[case::shared_namespace_orders_its_users(
        vec![sharing(0, SHARED), sharing(1, SHARED)],
        vec![vec![0], vec![1]],
    )]
    #[case::different_namespaces_do_not_order(
        vec![sharing(0, SHARED), sharing(1, OTHER_NAMESPACE)],
        vec![vec![0, 1]],
    )]
    #[case::reader_of_a_named_output_follows_its_writer(
        vec![writer(0, &[Z], &[X]), writer(1, &[], &[Z]), writer(2, &[Z], &[Y])],
        vec![vec![0, 1], vec![2]],
    )]
    #[case::positions_not_input_order_decide(
        vec![writer(1, &[], &[X]), writer(0, &[], &[X])],
        vec![vec![0], vec![1]],
    )]
    fn writer_levels(#[case] entries: Vec<PlanEntry>, #[case] expected: Vec<Vec<usize>>) {
        assert_eq!(stages(&plan_hook(&entries)), expected);
    }

    #[rstest]
    fn validators_share_one_stage_after_every_writer_whatever_their_position() {
        let plan = plan_hook(&[
            validator(0),
            writer(1, &[], &[X]),
            validator(2),
            writer(3, &[X], &[Y]),
        ]);
        assert_eq!(plan.writer_stages, vec![vec![1], vec![3]]);
        assert_eq!(plan.validators, vec![0, 2]);
        assert!(plan.awaited.is_empty());
        assert!(plan.off_path.is_empty());
    }

    #[rstest]
    fn a_validator_using_a_shared_namespace_is_planned_as_a_writer() {
        let plan = plan_hook(&[
            PlanEntry {
                namespaces: set(&[SHARED]),
                ..validator(0)
            },
            sharing(1, SHARED),
        ]);
        assert_eq!(plan.writer_stages, vec![vec![0], vec![1]]);
        assert!(plan.validators.is_empty());
    }

    #[rstest]
    fn reading_everything_orders_against_every_earlier_and_later_writer() {
        let plan = plan_hook(&[
            writer(0, &[], &[X]),
            PlanEntry {
                reads: None,
                ..writer(1, &[], &[Y])
            },
            writer(2, &[], &[Z]),
            writer(3, &[Z], &[OTHER_NAMESPACE]),
        ]);
        assert_eq!(plan.writer_stages, vec![vec![0], vec![1, 2], vec![3]]);
    }

    #[rstest]
    fn passive_entries_split_into_awaited_and_off_path_in_config_order() {
        let plan = plan_hook(&[
            PlanEntry {
                awaited: true,
                ..entry(0)
            },
            PlanEntry {
                reads: None,
                ..entry(1)
            },
            writer(2, &[], &[X]),
            PlanEntry {
                awaited: true,
                parallel: true,
                ..entry(3)
            },
        ]);
        assert_eq!(plan.writer_stages, vec![vec![2]]);
        assert_eq!(plan.awaited, vec![0, 3]);
        assert_eq!(plan.off_path, vec![1]);
        assert!(plan.validators.is_empty());
    }

    /// Each stage runs its handlers against the state at stage start and applies their patches
    /// when it ends. A handler's output records the values it saw, so equal outputs mean the
    /// plan behaves as running the handlers one by one in list order.
    fn run_staged(stages: &[Vec<usize>], chain: &[(Option<usize>, usize)]) -> Vec<String> {
        let initial: Vec<String> = vec!["x0".into(), "y0".into(), "z0".into()];
        let seen = |state: &[String], position: usize| -> String {
            let (read, write) = chain[position];
            let input = read.map_or_else(String::new, |key| state[key].clone());
            format!("{write}<-{input}+{position}")
        };
        stages.iter().fold(initial, |state, stage| {
            let patches: Vec<(usize, String)> = stage
                .iter()
                .map(|position| (chain[*position].1, seen(&state, *position)))
                .collect();
            patches.into_iter().fold(state, |mut next, (key, value)| {
                next[key] = value;
                next
            })
        })
    }

    #[rstest]
    fn staged_chain_equals_running_in_list_order() {
        let chain = [(None, X), (Some(X), Y), (Some(Y), Z)];
        let plan = plan_hook(&[
            writer(0, &[], &[X]),
            writer(1, &[X], &[Y]),
            writer(2, &[Y], &[Z]),
        ]);
        let serial: Vec<Vec<usize>> = vec![vec![0], vec![1], vec![2]];
        assert_eq!(
            run_staged(&plan.writer_stages, &chain),
            run_staged(&serial, &chain)
        );
        assert_eq!(plan.writer_stages, serial);
    }

    #[rstest]
    fn staged_reader_before_writer_equals_running_in_list_order() {
        let chain = [(Some(X), Y), (None, X)];
        let plan = plan_hook(&[writer(0, &[X], &[Y]), writer(1, &[], &[X])]);
        let serial: Vec<Vec<usize>> = vec![vec![0], vec![1]];
        assert_eq!(plan.writer_stages.len(), 1);
        assert_eq!(
            run_staged(&plan.writer_stages, &chain),
            run_staged(&serial, &chain)
        );
    }
}
