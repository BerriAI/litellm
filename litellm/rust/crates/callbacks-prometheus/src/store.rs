//! The metric families and their series, as `prometheus_client`'s metric objects hold them:
//! registration with its checks, `.labels()` with the logger's series caps, the ops, and
//! snapshots for the exposition. A forwarding store hands its ops on instead of applying them,
//! for a host whose own registry keeps the series.

use std::{
    collections::HashMap,
    sync::Mutex,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use indexmap::IndexMap;

use crate::{
    exposition::float_to_go_string,
    multiproc::{Files, Key, prefix},
    tracker::{SeriesLimits, Tracker},
};

/// The label value the series past a metric's cap are counted under.
pub const OVERFLOW_LABEL_VALUE: &str = "other";

/// A metric family's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString, strum::IntoStaticStr)]
pub enum Kind {
    /// `Counter`.
    #[strum(serialize = "counter")]
    Counter,
    /// `Gauge`.
    #[strum(serialize = "gauge")]
    Gauge,
    /// `Histogram`.
    #[strum(serialize = "histogram")]
    Histogram,
}

/// How `MultiProcessCollector` merges a gauge's per-process values, which also names its file.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    serde::Deserialize,
    strum::EnumString,
    strum::IntoStaticStr,
    strum::VariantArray,
)]
pub enum GaugeMode {
    /// `all`: every process's value, labelled by its pid.
    #[default]
    #[strum(serialize = "all")]
    #[serde(rename = "all")]
    All,
    /// `liveall`: as `all`, for live processes only.
    #[strum(serialize = "liveall")]
    #[serde(rename = "liveall")]
    LiveAll,
    /// `min`: the smallest value across processes.
    #[strum(serialize = "min")]
    #[serde(rename = "min")]
    Min,
    /// `livemin`: as `min`, for live processes only.
    #[strum(serialize = "livemin")]
    #[serde(rename = "livemin")]
    LiveMin,
    /// `max`: the largest value across processes.
    #[strum(serialize = "max")]
    #[serde(rename = "max")]
    Max,
    /// `livemax`: as `max`, for live processes only.
    #[strum(serialize = "livemax")]
    #[serde(rename = "livemax")]
    LiveMax,
    /// `sum`: the values summed across processes.
    #[strum(serialize = "sum")]
    #[serde(rename = "sum")]
    Sum,
    /// `livesum`: as `sum`, for live processes only.
    #[strum(serialize = "livesum")]
    #[serde(rename = "livesum")]
    LiveSum,
    /// `mostrecent`: the value written last across processes.
    #[strum(serialize = "mostrecent")]
    #[serde(rename = "mostrecent")]
    MostRecent,
    /// `livemostrecent`: as `mostrecent`, for live processes only.
    #[strum(serialize = "livemostrecent")]
    #[serde(rename = "livemostrecent")]
    LiveMostRecent,
}

impl GaugeMode {
    /// Whether the mode is `mostrecent` or `livemostrecent`, which refuse `inc` and `dec`.
    pub fn is_most_recent(self) -> bool {
        matches!(self, Self::MostRecent | Self::LiveMostRecent)
    }
}

/// A family as the logger declares it.
#[derive(Clone, Debug)]
pub struct FamilySpec {
    /// The name it is declared with, which a counter writes without its `_total`.
    pub declared: String,
    /// Its help text.
    pub documentation: String,
    /// Its type.
    pub kind: Kind,
    /// Its label names, in order.
    pub labelnames: Vec<String>,
    /// The label names the logger's settings drop from its series.
    pub excluded: Vec<String>,
    /// A histogram's bucket bounds.
    pub buckets: Vec<f64>,
    /// How `MultiProcessCollector` merges the gauge's per-process values.
    pub mode: GaugeMode,
    /// Whether the logger wraps the family to cap its series and drop excluded labels.
    pub is_wrapped: bool,
    /// Whether the series past the cap are counted under [`OVERFLOW_LABEL_VALUE`], else dropped.
    pub is_overflow_shared: bool,
}

/// Why the store refused an op, with `prometheus_client`'s message.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum StoreError {
    /// Histogram buckets out of order.
    #[error("Buckets not in sorted order")]
    BucketsUnsorted,
    /// A histogram with fewer than two buckets.
    #[error("Must have at least two buckets")]
    TooFewBuckets,
    /// A family registered twice.
    #[error("Duplicated timeseries in CollectorRegistry: {0}")]
    Duplicate(String),
    /// Label values that do not match the family's label names.
    #[error("Incorrect label count")]
    LabelCount,
    /// A counter decremented.
    #[error("Counters can only be incremented by non-negative amounts.")]
    NegativeCounter,
    /// `inc` or `dec` on a `mostrecent` gauge.
    #[error("{0} must not be used with the mostrecent mode")]
    MostRecent(&'static str),
    /// A labelled family used without label values.
    #[error("{0} metric is missing label values")]
    MissingLabels(&'static str),
    /// A series removed that the family does not hold.
    #[error("no such series")]
    Missing,
    /// A multiprocess file that could not be opened, grown or written.
    #[error("could not write the multiprocess file: {0}")]
    File(std::io::ErrorKind),
}

impl From<std::io::Error> for StoreError {
    fn from(error: std::io::Error) -> Self {
        Self::File(error.kind())
    }
}

/// One series' readings.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// A counter's or gauge's value.
    pub value: f64,
    /// A histogram's sum.
    pub sum: f64,
    /// A histogram's count in each bucket, not cumulative.
    pub buckets: Vec<f64>,
    /// The wall clock time the series was created at.
    pub created: f64,
}

/// A registered family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FamilyId(usize);

/// The series `.labels()` gives an op.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// The family itself, unlabelled.
    Parent,
    /// The series of these label values.
    Child(Vec<String>),
    /// No series, for a value past a cap that drops its overflow.
    NoOp,
}

/// An op on a series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// `inc(amount)`.
    Inc(f64),
    /// `dec(amount)`.
    Dec(f64),
    /// `set(value)`.
    Set(f64),
    /// `observe(amount)`.
    Observe(f64),
}

/// What a forwarding store hands on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    /// An op on a series.
    Apply(Op),
    /// `remove(*values)`.
    Remove,
    /// `clear()`.
    Clear,
}

/// One action a forwarding store handed on.
#[derive(Clone, Debug, PartialEq)]
pub struct Forwarded {
    /// The family's declared name.
    pub family: String,
    /// The series' label values, `None` for the family itself.
    pub values: Option<Vec<String>>,
    /// The action.
    pub action: Action,
}

struct Family {
    spec: FamilySpec,
    name: String,
    kept_names: Vec<String>,
    unlabeled: Option<Series>,
    series: IndexMap<Vec<String>, Series>,
    keys: HashMap<Vec<String>, Vec<Key>>,
}

impl Family {
    fn prefix(&self) -> String {
        prefix(self.spec.kind, self.spec.mode)
    }

    /// The keys of the samples `prometheus_client` stores for one series: the value, or a
    /// histogram's sum and then each bucket.
    fn sample_keys(&self, values: &[String]) -> Vec<Key> {
        let labels: Vec<(&str, &str)> = self
            .kept_names
            .iter()
            .map(String::as_str)
            .zip(values.iter().map(String::as_str))
            .collect();
        let help = self.spec.documentation.as_str();
        let name = self.name.as_str();
        match self.spec.kind {
            Kind::Counter => vec![Key::new(name, &format!("{name}_total"), &labels, help)],
            Kind::Gauge => vec![Key::new(name, name, &labels, help)],
            Kind::Histogram => {
                let bucket = format!("{name}_bucket");
                std::iter::once(Key::new(name, &format!("{name}_sum"), &labels, help))
                    .chain(self.spec.buckets.iter().map(|bound| {
                        let le = float_to_go_string(*bound);
                        let mut labels = labels.clone();
                        labels.push(("le", &le));
                        Key::new(name, &bucket, &labels, help)
                    }))
                    .collect()
            }
        }
    }

    /// A new series, carrying on from what this process's file already holds for it, as a
    /// `prometheus_client` child does when it is made again after a `remove`.
    fn load_from_files(
        &mut self,
        files: &mut Files,
        values: &[String],
        created: f64,
    ) -> Result<Series, StoreError> {
        let mut series = self.fresh(created);
        let keys = self.sample_keys(values);
        let prefix = self.prefix();
        let mut read = keys
            .iter()
            .map(|key| files.read(&prefix, key).map(|(value, _)| value));
        match self.spec.kind {
            Kind::Counter | Kind::Gauge => series.value = read.next().transpose()?.unwrap_or(0.0),
            Kind::Histogram => {
                series.sum = read.next().transpose()?.unwrap_or(0.0);
                for (bucket, value) in series.buckets.iter_mut().zip(read) {
                    *bucket = value?;
                }
            }
        }
        self.keys.insert(values.to_vec(), keys);
        Ok(series)
    }

    /// Writes the samples `op` changed in the series under `values` to this process's file.
    fn write(
        &self,
        files: &mut Files,
        values: &[String],
        series: &Series,
        op: Op,
        wall: f64,
    ) -> Result<(), StoreError> {
        let Some(keys) = self.keys.get(values) else {
            return Ok(());
        };
        let prefix = self.prefix();
        match (self.spec.kind, op) {
            (Kind::Histogram, Op::Observe(amount)) => {
                files.write(&prefix, &keys[0], series.sum, 0.0)?;
                if let Some(index) = self.spec.buckets.iter().position(|bound| amount <= *bound) {
                    files.write(&prefix, &keys[index + 1], series.buckets[index], 0.0)?;
                }
            }
            (Kind::Histogram, _) | (_, Op::Observe(_)) => {}
            (_, Op::Set(_)) if self.spec.mode.is_most_recent() => {
                files.write(&prefix, &keys[0], series.value, wall)?;
            }
            _ => files.write(&prefix, &keys[0], series.value, 0.0)?,
        }
        Ok(())
    }

    fn fresh(&self, created: f64) -> Series {
        Series {
            value: 0.0,
            sum: 0.0,
            buckets: vec![0.0; self.spec.buckets.len()],
            created,
        }
    }
}

/// A family and its series at one moment.
#[derive(Clone, Debug, PartialEq)]
pub struct FamilySnapshot {
    /// Its name, a counter's without `_total`.
    pub name: String,
    /// Its help text.
    pub documentation: String,
    /// Its type.
    pub kind: Kind,
    /// The label names its series are written with.
    pub labelnames: Vec<String>,
    /// A histogram's bucket bounds.
    pub buckets: Vec<f64>,
    /// Its series by label values, in the order they were created.
    pub series: Vec<(Vec<String>, Series)>,
}

/// The store's clock.
pub trait Clock: Send + Sync {
    /// Seconds on a clock that never goes back, which series ages are measured on.
    fn monotonic(&self) -> f64;
    /// Seconds since the Unix epoch, which series are created at.
    fn wall(&self) -> f64;
}

/// The system's clocks.
pub struct SystemClock(Instant);

impl Default for SystemClock {
    fn default() -> Self {
        Self(Instant::now())
    }
}

impl Clock for SystemClock {
    fn monotonic(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }

    fn wall(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |elapsed| elapsed.as_secs_f64())
    }
}

/// A clock a test sets.
#[cfg(any(test, feature = "test-support"))]
#[derive(Default)]
pub struct ManualClock(Mutex<(f64, f64)>);

#[cfg(any(test, feature = "test-support"))]
impl ManualClock {
    /// Sets the monotonic and wall clock readings.
    pub fn set(&self, monotonic: f64, wall: f64) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = (monotonic, wall);
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Clock for ManualClock {
    fn monotonic(&self) -> f64 {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).0
    }

    fn wall(&self) -> f64 {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).1
    }
}

struct Inner {
    families: Vec<Family>,
    by_name: HashMap<String, FamilyId>,
    declared: HashMap<String, Vec<String>>,
    caps: Tracker<String>,
    end_users: Tracker<Option<String>>,
    is_forwarding: bool,
    pending: Vec<Forwarded>,
    files: Option<Files>,
}

/// The registry: every family, its series, and the series caps.
pub struct Store {
    inner: Mutex<Inner>,
    limits: SeriesLimits,
    clock: Box<dyn Clock>,
}

fn counter_name(declared: &str) -> &str {
    declared.strip_suffix("_total").unwrap_or(declared)
}

fn prepared_buckets(buckets: &[f64]) -> Result<Vec<f64>, StoreError> {
    if buckets.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(StoreError::BucketsUnsorted);
    }
    let mut prepared = buckets.to_vec();
    if prepared.last().is_some_and(|last| *last != f64::INFINITY) {
        prepared.push(f64::INFINITY);
    }
    if prepared.len() < 2 {
        return Err(StoreError::TooFewBuckets);
    }
    Ok(prepared)
}

fn apply(kind: Kind, bounds: &[f64], series: &mut Series, op: Op) {
    match (kind, op) {
        (Kind::Histogram, Op::Observe(amount)) => {
            series.sum += amount;
            if let Some(index) = bounds.iter().position(|bound| amount <= *bound) {
                series.buckets[index] += 1.0;
            }
        }
        (_, Op::Inc(amount)) => series.value += amount,
        (_, Op::Dec(amount)) => series.value -= amount,
        (_, Op::Set(value)) => series.value = value,
        (_, Op::Observe(_)) => {}
    }
}

impl Store {
    /// An empty store whose wrapped families keep their series under `limits`.
    pub fn new(limits: SeriesLimits, clock: Box<dyn Clock>) -> Self {
        Self {
            inner: Mutex::new(Inner {
                families: Vec::new(),
                by_name: HashMap::new(),
                declared: HashMap::new(),
                caps: Tracker::default(),
                end_users: Tracker::default(),
                is_forwarding: false,
                pending: Vec::new(),
                files: None,
            }),
            limits,
            clock,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The series limits of the wrapped families.
    pub fn limits(&self) -> &SeriesLimits {
        &self.limits
    }

    /// Writes every series to this process's files in `PROMETHEUS_MULTIPROC_DIR` as well, for
    /// `MultiProcessCollector` to merge with the other processes'. Set before any family is
    /// registered.
    pub fn share(&self, files: Files) {
        self.lock().files = Some(files);
    }

    /// Hands every later op on through [`Self::drain`] instead of applying it.
    pub fn forward(&self) {
        self.lock().is_forwarding = true;
    }

    /// The ops handed on since the last drain.
    pub fn drain(&self) -> Vec<Forwarded> {
        std::mem::take(&mut self.lock().pending)
    }

    /// Registers a family, failing as `prometheus_client` does on bad buckets or a name taken.
    pub fn register(&self, spec: FamilySpec) -> Result<FamilyId, StoreError> {
        let buckets = match spec.kind {
            Kind::Histogram => prepared_buckets(&spec.buckets)?,
            Kind::Counter | Kind::Gauge => Vec::new(),
        };
        let name = match spec.kind {
            Kind::Counter => counter_name(&spec.declared).to_owned(),
            Kind::Gauge | Kind::Histogram => spec.declared.clone(),
        };
        let kept_names: Vec<String> = spec
            .labelnames
            .iter()
            .filter(|label| !spec.excluded.contains(label))
            .cloned()
            .collect();
        let mut inner = self.lock();
        if inner.families.iter().any(|family| family.name == name) {
            return Err(StoreError::Duplicate(name));
        }
        let id = FamilyId(inner.families.len());
        let mut family = Family {
            spec: FamilySpec { buckets, ..spec },
            name,
            kept_names,
            unlabeled: None,
            series: IndexMap::new(),
            keys: HashMap::new(),
        };
        if family.kept_names.is_empty() {
            let created = self.clock.wall();
            family.unlabeled = Some(match inner.files.as_mut() {
                Some(files) => family.load_from_files(files, &[], created)?,
                None => family.fresh(created),
            });
        }
        inner.by_name.insert(family.spec.declared.clone(), id);
        inner.families.push(family);
        Ok(id)
    }

    /// Sets the label names `get_labels_for_metric` gives `metric`.
    pub fn declare_labels(&self, metric: &str, labels: Vec<String>) {
        self.lock().declared.insert(metric.to_owned(), labels);
    }

    /// The label names `metric` is called with: the declared ones, else its family's.
    pub fn metric_labels(&self, metric: &str) -> Vec<String> {
        let inner = self.lock();
        inner.declared.get(metric).cloned().unwrap_or_else(|| {
            inner
                .by_name
                .get(metric)
                .map(|id| inner.families[id.0].spec.labelnames.clone())
                .unwrap_or_default()
        })
    }

    /// The family declared as `declared`.
    pub fn family(&self, declared: &str) -> Option<FamilyId> {
        self.lock().by_name.get(declared).copied()
    }

    /// The family's label names.
    pub fn labelnames(&self, id: FamilyId) -> Vec<String> {
        self.lock().families[id.0].spec.labelnames.clone()
    }

    /// The family's label names without the excluded ones.
    pub fn kept_labelnames(&self, id: FamilyId) -> Vec<String> {
        self.lock().families[id.0].kept_names.clone()
    }

    /// The family as `prometheus_client` names it in an error, `kind:name`.
    pub fn display_name(&self, id: FamilyId) -> String {
        let inner = self.lock();
        let family = &inner.families[id.0];
        let kind: &'static str = family.spec.kind.into();
        format!("{kind}:{}", family.name)
    }

    /// Whether the logger wraps the family.
    pub fn is_wrapped(&self, id: FamilyId) -> bool {
        self.lock().families[id.0].spec.is_wrapped
    }

    /// `.labels(*values)`: the series an op on these values goes to, created when new.
    pub fn labels(&self, id: FamilyId, values: &[String]) -> Result<Target, StoreError> {
        let mut inner = self.lock();
        self.target(&mut inner, id, values)
    }

    fn kept_values(family: &Family, values: &[String]) -> Vec<String> {
        family
            .spec
            .labelnames
            .iter()
            .zip(values)
            .filter(|(name, _)| !family.spec.excluded.contains(name))
            .map(|(_, value)| value.clone())
            .collect()
    }

    fn target(
        &self,
        inner: &mut Inner,
        id: FamilyId,
        values: &[String],
    ) -> Result<Target, StoreError> {
        let family = &inner.families[id.0];
        if family.unlabeled.is_some() && !family.spec.is_wrapped {
            return Ok(Target::Parent);
        }
        if !family.spec.is_wrapped {
            return self.child(inner, id, values.to_vec());
        }
        let kept = Self::kept_values(family, values);
        if kept.is_empty() {
            return Ok(Target::Parent);
        }
        if !self.limits.is_enabled() || inner.is_forwarding {
            return self.child(inner, id, kept);
        }
        let now = self.clock.monotonic();
        let name = family.spec.declared.clone();
        let is_shared = family.spec.is_overflow_shared;
        let kept_len = kept.len();
        let expired = inner.caps.admit(&name, &kept, now, &self.limits);
        for gone in expired.removed {
            let _ = Self::remove_child(&mut inner.families[id.0], &gone);
        }
        if expired.is_admitted {
            return self.child(inner, id, kept);
        }
        if is_shared {
            return self.child(inner, id, vec![OVERFLOW_LABEL_VALUE.to_owned(); kept_len]);
        }
        Ok(Target::NoOp)
    }

    fn child(
        &self,
        inner: &mut Inner,
        id: FamilyId,
        values: Vec<String>,
    ) -> Result<Target, StoreError> {
        let is_forwarding = inner.is_forwarding;
        let family = &mut inner.families[id.0];
        if values.len() != family.kept_names.len() {
            return Err(StoreError::LabelCount);
        }
        if !(is_forwarding && family.spec.is_wrapped) && !family.series.contains_key(&values) {
            let created = self.clock.wall();
            let fresh = match inner.files.as_mut() {
                Some(files) => family.load_from_files(files, &values, created)?,
                None => family.fresh(created),
            };
            family.series.insert(values.clone(), fresh);
        }
        Ok(Target::Child(values))
    }

    /// Applies `op` to `target`.
    pub fn apply(&self, id: FamilyId, target: &Target, op: Op) -> Result<(), StoreError> {
        let mut inner = self.lock();
        self.apply_locked(&mut inner, id, target, op)
    }

    fn apply_locked(
        &self,
        inner: &mut Inner,
        id: FamilyId,
        target: &Target,
        op: Op,
    ) -> Result<(), StoreError> {
        let family = &mut inner.families[id.0];
        let kind = family.spec.kind;
        match (kind, op) {
            (Kind::Counter, Op::Inc(amount)) if amount < 0.0 => {
                return Err(StoreError::NegativeCounter);
            }
            (Kind::Gauge, Op::Inc(_)) if family.spec.mode.is_most_recent() => {
                return Err(StoreError::MostRecent("inc"));
            }
            (Kind::Gauge, Op::Dec(_)) if family.spec.mode.is_most_recent() => {
                return Err(StoreError::MostRecent("dec"));
            }
            _ => {}
        }
        if inner.is_forwarding {
            let values = match target {
                Target::NoOp => return Ok(()),
                Target::Parent if family.unlabeled.is_none() => {
                    return Err(StoreError::MissingLabels(kind.into()));
                }
                Target::Parent => None,
                Target::Child(values) => Some(values.clone()),
            };
            let forwarded = Forwarded {
                family: family.spec.declared.clone(),
                values,
                action: Action::Apply(op),
            };
            inner.pending.push(forwarded);
            return Ok(());
        }
        let bounds = family.spec.buckets.clone();
        let (values, series) = match target {
            Target::NoOp => return Ok(()),
            Target::Parent => match family.unlabeled.as_mut() {
                Some(series) => (&[][..], series),
                None => return Err(StoreError::MissingLabels(kind.into())),
            },
            Target::Child(values) => match family.series.get_mut(values) {
                Some(series) => (values.as_slice(), series),
                None => return Ok(()),
            },
        };
        apply(kind, &bounds, series, op);
        let Some(files) = inner.files.as_mut() else {
            return Ok(());
        };
        let family = &inner.families[id.0];
        let series = match target {
            Target::Child(_) => family.series.get(values),
            Target::Parent | Target::NoOp => family.unlabeled.as_ref(),
        };
        match series {
            Some(series) => family.write(files, values, series, op, self.clock.wall()),
            None => Ok(()),
        }
    }

    /// `.labels(*values)` and `op` in one step.
    pub fn record(&self, id: FamilyId, values: &[String], op: Op) -> Result<(), StoreError> {
        let mut inner = self.lock();
        let target = self.target(&mut inner, id, values)?;
        self.apply_locked(&mut inner, id, &target, op)
    }

    fn remove_child(family: &mut Family, kept: &[String]) -> Result<(), StoreError> {
        if kept.len() != family.kept_names.len() {
            return Err(StoreError::LabelCount);
        }
        family.keys.remove(kept);
        family
            .series
            .shift_remove(kept)
            .map(|_| ())
            .ok_or(StoreError::Missing)
    }

    /// `.remove(*values)`.
    pub fn remove(&self, id: FamilyId, values: &[String]) -> Result<(), StoreError> {
        let mut inner = self.lock();
        Self::remove_locked(&mut inner, id, values)
    }

    fn remove_locked(inner: &mut Inner, id: FamilyId, values: &[String]) -> Result<(), StoreError> {
        let family = &inner.families[id.0];
        if inner.is_forwarding {
            if family.spec.is_wrapped {
                let forwarded = Forwarded {
                    family: family.spec.declared.clone(),
                    values: Some(Self::kept_values(family, values)),
                    action: Action::Remove,
                };
                inner.pending.push(forwarded);
                return Ok(());
            }
            let forwarded = Forwarded {
                family: family.spec.declared.clone(),
                values: Some(values.to_vec()),
                action: Action::Remove,
            };
            Self::remove_child(&mut inner.families[id.0], values)?;
            inner.pending.push(forwarded);
            return Ok(());
        }
        if !family.spec.is_wrapped {
            return Self::remove_child(&mut inner.families[id.0], values);
        }
        let kept = Self::kept_values(family, values);
        let name = family.spec.declared.clone();
        inner.caps.forget(&name, &kept);
        Self::remove_child(&mut inner.families[id.0], &kept)
    }

    /// `.clear()`: drops every series of the family.
    pub fn clear(&self, id: FamilyId) {
        let mut inner = self.lock();
        inner.families[id.0].series.clear();
        inner.families[id.0].keys.clear();
        if inner.is_forwarding {
            let family = inner.families[id.0].spec.declared.clone();
            inner.pending.push(Forwarded {
                family,
                values: None,
                action: Action::Clear,
            });
        }
    }

    /// Marks an end user's series seen, and removes the end user series past their time to live
    /// or over the cap.
    pub fn track_end_user(&self, id: FamilyId, values: &[Option<String>], limits: &SeriesLimits) {
        if !limits.is_enabled() {
            return;
        }
        let now = self.clock.monotonic();
        let mut inner = self.lock();
        let name = inner.families[id.0].spec.declared.clone();
        let evict = |inner: &mut Inner, gone: &[Option<String>]| {
            let values: Vec<String> = gone
                .iter()
                .map(|value| value.clone().unwrap_or_else(|| "None".into()))
                .collect();
            !matches!(
                Self::remove_locked(inner, id, &values),
                Err(StoreError::LabelCount)
            )
        };
        let expired = inner.end_users.track_due(&name, values, now, limits);
        for gone in expired {
            if evict(&mut inner, &gone) {
                inner.end_users.forget(&name, &gone);
            }
        }
        while let Some(oldest) = inner.end_users.over_cap(&name, limits) {
            if !evict(&mut inner, &oldest) {
                break;
            }
            inner.end_users.forget(&name, &oldest);
        }
    }

    /// Removes an end user's series, if the family holds it.
    pub fn remove_end_user_series(&self, id: FamilyId, values: &[Option<String>]) {
        let mut inner = self.lock();
        let values: Vec<String> = values
            .iter()
            .map(|value| value.clone().unwrap_or_else(|| "None".into()))
            .collect();
        let _ = Self::remove_locked(&mut inner, id, &values);
    }

    /// Every family, in the order it was registered.
    pub fn snapshots(&self) -> Vec<FamilySnapshot> {
        let count = self.lock().families.len();
        (0..count)
            .map(|index| self.snapshot(FamilyId(index)))
            .collect()
    }

    /// The family and its series now.
    pub fn snapshot(&self, id: FamilyId) -> FamilySnapshot {
        let inner = self.lock();
        let family = &inner.families[id.0];
        FamilySnapshot {
            name: family.name.clone(),
            documentation: family.spec.documentation.clone(),
            kind: family.spec.kind,
            labelnames: family.kept_names.clone(),
            buckets: family.spec.buckets.clone(),
            series: match &family.unlabeled {
                Some(series) => vec![(Vec::new(), series.clone())],
                None => family
                    .series
                    .iter()
                    .map(|(values, series)| (values.clone(), series.clone()))
                    .collect(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;

    fn spec(kind: Kind, declared: &str, labelnames: &[&str], buckets: &[f64]) -> FamilySpec {
        FamilySpec {
            declared: declared.to_owned(),
            documentation: "doc".to_owned(),
            kind,
            labelnames: labelnames.iter().map(|name| (*name).to_owned()).collect(),
            excluded: Vec::new(),
            buckets: buckets.to_vec(),
            mode: GaugeMode::All,
            is_wrapped: true,
            is_overflow_shared: kind != Kind::Gauge,
        }
    }

    fn values(family: &FamilySnapshot) -> Vec<(Vec<String>, f64)> {
        family
            .series
            .iter()
            .map(|(labels, series)| (labels.clone(), series.value))
            .collect()
    }

    fn label(value: &str) -> Vec<String> {
        vec![value.to_owned()]
    }

    #[fixture]
    fn capped() -> Store {
        Store::new(
            SeriesLimits {
                max_series: Some(1),
                ttl_seconds: None,
                cleanup_interval_seconds: None,
            },
            Box::new(ManualClock::default()),
        )
    }

    #[rstest]
    #[case::unsorted(&[2.0, 1.0], Err(StoreError::BucketsUnsorted))]
    #[case::empty(&[], Err(StoreError::TooFewBuckets))]
    #[case::only_infinity(&[f64::INFINITY], Err(StoreError::TooFewBuckets))]
    #[case::infinity_appended(&[1.0], Ok(vec![1.0, f64::INFINITY]))]
    fn histogram_buckets_follow_the_python_client(
        #[case] buckets: &[f64],
        #[case] expected: Result<Vec<f64>, StoreError>,
    ) {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        let registered = store
            .register(spec(Kind::Histogram, "h", &["a"], buckets))
            .map(|id| store.snapshot(id).buckets);
        assert_eq!(registered, expected);
    }

    #[rstest]
    fn a_counter_refuses_a_negative_increment() {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        let id = store
            .register(spec(Kind::Counter, "c_total", &["a"], &[]))
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            store.record(id, &label("x"), Op::Inc(-1.0)),
            Err(StoreError::NegativeCounter)
        );
        assert_eq!(values(&store.snapshot(id)), vec![(label("x"), 0.0)]);
    }

    #[rstest]
    #[case::counter_folds_into_other(Kind::Counter, vec![(label("first"), 1.0), (label(OVERFLOW_LABEL_VALUE), 1.0)])]
    #[case::gauge_drops_the_new_series(Kind::Gauge, vec![(label("first"), 1.0)])]
    fn a_series_past_the_cap_follows_the_python_overflow_rule(
        capped: Store,
        #[case] kind: Kind,
        #[case] expected: Vec<(Vec<String>, f64)>,
    ) {
        let id = capped
            .register(spec(kind, "m", &["a"], &[]))
            .unwrap_or_else(|error| panic!("{error}"));
        for value in ["first", "second"] {
            capped
                .record(id, &label(value), Op::Inc(1.0))
                .unwrap_or_else(|error| panic!("{error}"));
        }
        assert_eq!(values(&capped.snapshot(id)), expected);
    }

    #[rstest]
    fn a_forwarding_store_hands_every_op_on_and_leaves_the_cap_to_the_host(capped: Store) {
        capped.forward();
        let id = capped
            .register(spec(Kind::Counter, "m_total", &["a"], &[]))
            .unwrap_or_else(|error| panic!("{error}"));
        for value in ["first", "second"] {
            capped
                .record(id, &label(value), Op::Inc(2.0))
                .unwrap_or_else(|error| panic!("{error}"));
        }
        assert_eq!(capped.remove(id, &label("first")), Ok(()));
        capped.clear(id);
        let forwarded = |values: Option<Vec<String>>, action: Action| Forwarded {
            family: "m_total".to_owned(),
            values,
            action,
        };
        assert_eq!(
            capped.drain(),
            vec![
                forwarded(Some(label("first")), Action::Apply(Op::Inc(2.0))),
                forwarded(Some(label("second")), Action::Apply(Op::Inc(2.0))),
                forwarded(Some(label("first")), Action::Remove),
                forwarded(None, Action::Clear),
            ]
        );
        assert!(capped.drain().is_empty());
        assert!(capped.snapshot(id).series.is_empty());
    }

    #[rstest]
    fn a_forwarding_store_removes_a_plain_series_it_has_seen_and_refuses_an_unknown_one() {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        store.forward();
        let id = store
            .register(FamilySpec {
                is_wrapped: false,
                ..spec(Kind::Gauge, "g", &["a"], &[])
            })
            .unwrap_or_else(|error| panic!("{error}"));
        store
            .record(id, &label("x"), Op::Set(3.0))
            .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(store.remove(id, &label("x")), Ok(()));
        assert_eq!(store.remove(id, &label("x")), Err(StoreError::Missing));
        assert_eq!(
            store.drain(),
            vec![
                Forwarded {
                    family: "g".to_owned(),
                    values: Some(label("x")),
                    action: Action::Apply(Op::Set(3.0)),
                },
                Forwarded {
                    family: "g".to_owned(),
                    values: Some(label("x")),
                    action: Action::Remove,
                },
            ]
        );
    }

    #[rstest]
    fn a_family_snapshot_holds_only_that_family() {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        let first = store
            .register(spec(Kind::Counter, "first_total", &["a"], &[]))
            .unwrap_or_else(|error| panic!("{error}"));
        let second = store
            .register(spec(Kind::Counter, "second_total", &["a"], &[]))
            .unwrap_or_else(|error| panic!("{error}"));
        store
            .record(second, &label("x"), Op::Inc(2.0))
            .unwrap_or_else(|error| panic!("{error}"));
        let snapshot = store.snapshot(first);
        assert_eq!(snapshot.name, "first");
        assert!(snapshot.series.is_empty());
        assert_eq!(values(&store.snapshot(second)), vec![(label("x"), 2.0)]);
    }
}
