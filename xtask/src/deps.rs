//! Crate dependency whitelist check (design §5.2) driven by `cargo metadata`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::XtaskError;

const INFRA_SHARED: [&str; 3] = ["http", "cloud-auth", "secrets"];
const PROVIDER_FAMILY: [&str; 11] = [
    "openai",
    "compat",
    "anthropic",
    "aws",
    "google",
    "azure-ai",
    "native",
    "media",
    "search",
    "vector",
    "agents",
];
const INTEGRATION_FAMILY: [&str; 5] = ["tracing", "logs", "sinks", "metrics", "finops"];
const GUARDRAIL_FAMILY: [&str; 3] = ["saas", "cloud", "local"];

/// Architectural layer of a workspace crate (design §5.1).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Layer {
    /// `litellm-util`.
    Util,
    /// `litellm-protocol`.
    Protocol,
    /// `litellm-domain`.
    Domain,
    /// `litellm-ports`.
    Ports,
    /// `litellm-app`.
    App,
    /// `litellm-infra-<name>`, carrying `<name>`.
    Infra(String),
    /// `litellm-api-http`.
    ApiHttp,
    /// `litellm-server`.
    Server,
    /// `litellm-sandbox-runner`.
    SandboxRunner,
    /// `litellm-client`.
    Client,
    /// `litellm-cli`.
    Cli,
    /// `litellm-license-signer`.
    LicenseSigner,
    /// `litellm-test-support` (dev-only).
    TestSupport,
    /// `litellm-test-suite` (dev-only).
    TestSuite,
    /// `xtask`.
    Tool,
}

/// Classifies a workspace package name; `None` when it is not part of §5.1.
pub fn layer_of(package: &str) -> Option<Layer> {
    if package == "xtask" {
        return Some(Layer::Tool);
    }
    let short = package.strip_prefix("litellm-")?;
    if let Some(name) = short.strip_prefix("infra-") {
        return (!name.is_empty()).then(|| Layer::Infra(name.to_owned()));
    }
    match short {
        "util" => Some(Layer::Util),
        "protocol" => Some(Layer::Protocol),
        "domain" => Some(Layer::Domain),
        "ports" => Some(Layer::Ports),
        "app" => Some(Layer::App),
        "api-http" => Some(Layer::ApiHttp),
        "server" => Some(Layer::Server),
        "sandbox-runner" => Some(Layer::SandboxRunner),
        "client" => Some(Layer::Client),
        "cli" => Some(Layer::Cli),
        "license-signer" => Some(Layer::LicenseSigner),
        "test-support" => Some(Layer::TestSupport),
        "test-suite" => Some(Layer::TestSuite),
        _ => None,
    }
}

/// Directed dependency graph between workspace packages.
#[derive(Debug, Clone, Default)]
pub struct CrateGraph {
    edges: BTreeMap<String, BTreeSet<String>>,
}

impl CrateGraph {
    /// Builds a graph from explicit nodes and `(from, to)` edges; edge endpoints are added as nodes.
    pub fn from_edges<'a>(nodes: &[&'a str], edges: &[(&'a str, &'a str)]) -> CrateGraph {
        let mut graph = CrateGraph::default();
        for node in nodes {
            graph.edges.entry((*node).to_owned()).or_default();
        }
        for (from, to) in edges {
            graph.edges.entry((*to).to_owned()).or_default();
            graph
                .edges
                .entry((*from).to_owned())
                .or_default()
                .insert((*to).to_owned());
        }
        graph
    }

    /// Builds the graph from `cargo metadata` JSON, keeping only edges between workspace members
    /// (normal, dev and build dependencies all count).
    pub fn from_metadata(json: &serde_json::Value) -> Result<CrateGraph, XtaskError> {
        CrateGraph::from_metadata_where(json, |_| true)
    }

    /// Like [`CrateGraph::from_metadata`], but only the edges whose crates are compiled into a
    /// package's own artifacts: normal and build dependencies. A dev dependency only builds the
    /// package's tests, examples and benches.
    pub fn from_metadata_linked(json: &serde_json::Value) -> Result<CrateGraph, XtaskError> {
        CrateGraph::from_metadata_where(json, |dep| {
            dep.get("kind").and_then(serde_json::Value::as_str) != Some("dev")
        })
    }

    fn from_metadata_where(
        json: &serde_json::Value,
        keep: impl Fn(&serde_json::Value) -> bool,
    ) -> Result<CrateGraph, XtaskError> {
        let packages = json
            .get("packages")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| XtaskError::Metadata("missing `packages` array".to_owned()))?;
        let members: BTreeSet<&str> = packages
            .iter()
            .map(package_name)
            .collect::<Result<_, _>>()?;
        let mut graph = CrateGraph::default();
        for package in packages {
            let name = package_name(package)?;
            let deps = graph.edges.entry(name.to_owned()).or_default();
            let declared = package
                .get("dependencies")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    XtaskError::Metadata(format!("package `{name}` lacks `dependencies`"))
                })?;
            for dep in declared {
                let dep_name = dep
                    .get("name")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| {
                        XtaskError::Metadata(format!("dependency of `{name}` lacks `name`"))
                    })?;
                if members.contains(dep_name) && keep(dep) {
                    deps.insert(dep_name.to_owned());
                }
            }
        }
        Ok(graph)
    }

    /// Every package reachable from `root` through dependency edges.
    pub fn closure(&self, root: &str) -> BTreeSet<String> {
        let mut seen = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(node) = pending.pop() {
            for next in self.edges.get(node).into_iter().flatten() {
                if seen.insert(next.clone()) {
                    pending.push(next);
                }
            }
        }
        seen
    }
}

/// The manifest directory of `package` and of every workspace member compiled into its own
/// artifacts ([`CrateGraph::from_metadata_linked`]), from `cargo metadata` JSON. A source under
/// any other directory cannot change what `package` builds.
pub fn linked_source_dirs(
    json: &serde_json::Value,
    package: &str,
) -> Result<BTreeSet<PathBuf>, XtaskError> {
    let packages = json
        .get("packages")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| XtaskError::Metadata("missing `packages` array".to_owned()))?;
    let mut wanted = CrateGraph::from_metadata_linked(json)?.closure(package);
    wanted.insert(package.to_owned());
    let mut dirs = BTreeSet::new();
    for member in packages {
        let name = package_name(member)?;
        if !wanted.remove(name) {
            continue;
        }
        let dir = member
            .get("manifest_path")
            .and_then(serde_json::Value::as_str)
            .map(Path::new)
            .and_then(Path::parent)
            .ok_or_else(|| {
                XtaskError::Metadata(format!(
                    "package `{name}` lacks a `manifest_path` directory"
                ))
            })?;
        dirs.insert(dir.to_owned());
    }
    match wanted.into_iter().next() {
        Some(missing) => Err(XtaskError::Metadata(format!(
            "package `{missing}` is not a workspace member"
        ))),
        None => Ok(dirs),
    }
}

fn package_name(package: &serde_json::Value) -> Result<&str, XtaskError> {
    package
        .get("name")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| XtaskError::Metadata("package lacks `name`".to_owned()))
}

/// A dependency rule violation.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Violation {
    /// `from` depends on `to`, which the whitelist does not allow.
    Forbidden {
        /// Depending package.
        from: String,
        /// Depended-upon package.
        to: String,
    },
    /// A workspace member that matches no layer of design §5.1.
    UnknownWorkspaceCrate {
        /// Package name.
        name: String,
    },
    /// A package depending on itself.
    SelfDependency {
        /// Package name.
        name: String,
    },
    /// A dependency cycle; starts and ends at the lexicographically smallest node.
    Cycle {
        /// Packages along the cycle.
        path: Vec<String>,
    },
}

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Violation::Forbidden { from, to } => write!(f, "forbidden dependency: {from} -> {to}"),
            Violation::UnknownWorkspaceCrate { name } => {
                write!(f, "unknown workspace crate: {name}")
            }
            Violation::SelfDependency { name } => write!(f, "self dependency: {name}"),
            Violation::Cycle { path } => write!(f, "dependency cycle: {}", path.join(" -> ")),
        }
    }
}

fn infra_edge_allowed(from: &str, to: &str) -> bool {
    if from == to {
        return false;
    }
    if INFRA_SHARED.contains(&to) {
        return true;
    }
    let family_core = |prefix: &str, family: &[&str], core: &str| {
        to == core
            && from
                .strip_prefix(prefix)
                .is_some_and(|member| family.contains(&member))
    };
    family_core("providers-", &PROVIDER_FAMILY, "providers-core")
        || family_core("integrations-", &INTEGRATION_FAMILY, "integrations-core")
        || family_core("guardrails-", &GUARDRAIL_FAMILY, "guardrails-core")
        || (from == "alerting" && to == "integrations-core")
        || (from == "cache-semantic" && to == "redis")
        || (matches!(from, "integrations-core" | "guardrails-core") && to == "plugins")
}

fn allowed(from: &Layer, to: &Layer) -> bool {
    use Layer::{
        ApiHttp, App, Cli, Client, Domain, Infra, LicenseSigner, Ports, Protocol, SandboxRunner,
        Server, TestSuite, TestSupport, Tool, Util,
    };
    match from {
        Util => false,
        Protocol | Domain => matches!(to, Util),
        Ports => matches!(to, Util | Protocol | Domain),
        App | TestSupport => matches!(to, Util | Protocol | Domain | Ports | App),
        Infra(x) => match to {
            Util | Protocol | Domain | Ports => true,
            Infra(y) => infra_edge_allowed(x, y),
            _ => false,
        },
        ApiHttp => matches!(to, Util | Protocol | Domain | App),
        Server => matches!(
            to,
            Util | Protocol | Domain | Ports | App | Infra(_) | ApiHttp
        ),
        SandboxRunner => match to {
            Util | Domain | Ports => true,
            Infra(y) => matches!(y.as_str(), "http" | "secrets"),
            _ => false,
        },
        Client => matches!(to, Util | Protocol),
        Cli => matches!(to, Util | Client),
        LicenseSigner => match to {
            Util | Domain => true,
            Infra(y) => y == "license",
            _ => false,
        },
        TestSuite => !matches!(to, Server),
        Tool => !matches!(to, TestSupport | TestSuite | Tool),
    }
}

/// Checks the graph against the §5.2 whitelist; result is sorted and deduplicated.
pub fn check(graph: &CrateGraph) -> Vec<Violation> {
    let mut found: BTreeSet<Violation> = BTreeSet::new();
    let layers: BTreeMap<&str, Option<Layer>> = graph
        .edges
        .keys()
        .map(|name| (name.as_str(), layer_of(name)))
        .collect();
    for (name, layer) in &layers {
        if layer.is_none() {
            found.insert(Violation::UnknownWorkspaceCrate {
                name: (*name).to_owned(),
            });
        }
    }
    for (from, targets) in &graph.edges {
        for to in targets {
            if from == to {
                found.insert(Violation::SelfDependency { name: from.clone() });
                continue;
            }
            let pair = (
                layers.get(from.as_str()).and_then(Option::as_ref),
                layers.get(to.as_str()).and_then(Option::as_ref),
            );
            if let (Some(from_layer), Some(to_layer)) = pair
                && !allowed(from_layer, to_layer)
            {
                found.insert(Violation::Forbidden {
                    from: from.clone(),
                    to: to.clone(),
                });
            }
        }
    }
    for path in find_cycles(graph) {
        found.insert(Violation::Cycle { path });
    }
    found.into_iter().collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    InStack,
    Done,
}

fn find_cycles(graph: &CrateGraph) -> BTreeSet<Vec<String>> {
    let mut marks: BTreeMap<&str, Mark> = BTreeMap::new();
    let mut cycles = BTreeSet::new();
    for start in graph.edges.keys() {
        if !marks.contains_key(start.as_str()) {
            let mut stack = Vec::new();
            visit(graph, start, &mut marks, &mut stack, &mut cycles);
        }
    }
    cycles
}

fn visit<'a>(
    graph: &'a CrateGraph,
    node: &'a str,
    marks: &mut BTreeMap<&'a str, Mark>,
    stack: &mut Vec<&'a str>,
    cycles: &mut BTreeSet<Vec<String>>,
) {
    marks.insert(node, Mark::InStack);
    stack.push(node);
    if let Some(targets) = graph.edges.get(node) {
        for next in targets.iter().filter(|next| next.as_str() != node) {
            match marks.get(next.as_str()) {
                None => visit(graph, next, marks, stack, cycles),
                Some(Mark::InStack) => {
                    if let Some(pos) = stack.iter().position(|n| *n == next.as_str()) {
                        cycles.insert(normalize_cycle(stack.iter().skip(pos).copied()));
                    }
                }
                Some(Mark::Done) => {}
            }
        }
    }
    stack.pop();
    marks.insert(node, Mark::Done);
}

fn normalize_cycle<'a>(members: impl Iterator<Item = &'a str>) -> Vec<String> {
    let mut path: Vec<String> = members.map(str::to_owned).collect();
    let start = path
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.cmp(b.1))
        .map_or(0, |(idx, _)| idx);
    path.rotate_left(start);
    if let Some(first) = path.first().cloned() {
        path.push(first);
    }
    path
}

/// Runs `cargo metadata --format-version 1 --no-deps --offline` in `root`.
pub fn cargo_metadata(root: &Path) -> Result<serde_json::Value, XtaskError> {
    let out = Command::new("cargo")
        .args([
            "metadata",
            "--format-version",
            "1",
            "--no-deps",
            "--offline",
        ])
        .current_dir(root)
        .output()?;
    if !out.status.success() {
        return Err(XtaskError::Metadata(
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    Ok(serde_json::from_slice(&out.stdout)?)
}
