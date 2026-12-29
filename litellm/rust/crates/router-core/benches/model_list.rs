//! Cost of listing a team's whole model list by how many aliases point at names that are not
//! model groups.
//!
//! Run with `cargo bench -p litellm-router-core -- team_model_list`, and compare against a stored
//! run with `--save-baseline <name>` / `--baseline <name>`.
//!
//! `team_model_list/aliases` guards against reading every deployment once per alias: with 2001
//! deployments that took 29 ms at 2000 aliases against 0.2 ms now, so cost must grow with the aliases plus the
//! deployments, not with their product.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use litellm_router_core::{
    lookup::{AliasItem, ListScope, Lookup},
    registry::{DeploymentSpec, Registry},
};
use serde_json::{Value, json};

const DEPLOYMENTS: usize = 2000;
const TEAM: &str = "T";

fn deployment(name: &str, id: &str, model_info: Value) -> DeploymentSpec {
    let mut info = model_info;
    info["id"] = json!(id);
    serde_json::from_value(json!({
        "model_name": name,
        "litellm_params": {"model": "openai/gpt-4o"},
        "model_info": info,
    }))
    .expect("a deployment spec")
}

/// Shared deployments plus one the team owns under a public name the first alias targets.
fn registry() -> Registry {
    let mut registry = Registry::default();
    let owned = deployment(
        "team-gpt",
        "own",
        json!({"team_id": TEAM, "team_public_model_name": "unindexed0"}),
    );
    (0..DEPLOYMENTS)
        .map(|index| deployment(&format!("m{index}"), &format!("id{index}"), json!({})))
        .chain([owned])
        .for_each(|spec| {
            registry
                .push_built(spec, false)
                .expect("a built deployment")
        });
    registry
}

fn scope(aliases: usize) -> ListScope {
    ListScope {
        aliases: (0..aliases)
            .map(|index| AliasItem {
                alias: format!("alias{index}"),
                target: format!("unindexed{index}"),
            })
            .collect(),
        ..Default::default()
    }
}

fn team_model_list(c: &mut Criterion) {
    let registry = registry();
    let lookup = Lookup::new(&registry);
    let mut group = c.benchmark_group("team_model_list/aliases");
    for aliases in [2, 200, 2000] {
        let scope = scope(aliases);
        group.bench_with_input(BenchmarkId::from_parameter(aliases), &scope, |b, scope| {
            b.iter(|| lookup.model_list(None, Some(TEAM), black_box(scope)));
        });
    }
    group.finish();
}

criterion_group!(benches, team_model_list);
criterion_main!(benches);
