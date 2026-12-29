//! Recording one metric as the logger's `prometheus_client` calls do: `.labels(**kwargs)` checked
//! against the family's label names, the op applied to the series, and the end user's series
//! tracked under its limits. Also the Python errors and number readings the steps raise and use.

use litellm_callbacks::CallbackError;
use litellm_python_compat::repr;
use serde_json::Value;

use crate::{
    labels::{LabelContext, Settings, label_strings},
    store::{FamilyId, Op, Store, Target},
    wire::{is_py_int, is_py_number, py_big_int, py_float_text, py_number, py_type_name},
};

/// A step error with `message`, which may start with its Python exception class.
pub(crate) fn callback_error(message: impl Into<String>) -> CallbackError {
    CallbackError::Failed(message.into())
}

/// A step error raised as `error_type` with `text`.
pub(crate) fn raised(error_type: &str, text: &str) -> CallbackError {
    callback_error(format!("{error_type}: {text}"))
}

/// The exception class and text of `message` when it starts with a class name.
pub(crate) fn named_error(message: &str) -> Option<(&str, &str)> {
    let (name, text) = message.split_once(": ")?;
    let mut chars = name.chars();
    let is_named = chars.next().is_some_and(|first| first.is_ascii_uppercase())
        && chars.all(|ch| ch.is_ascii_alphanumeric() || ch == '_');
    is_named.then_some((name, text))
}

/// The `TypeError` of comparing `value` with an `int` by `operator`.
pub(crate) fn not_comparable(operator: &str, value: &Value) -> CallbackError {
    callback_error(format!(
        "TypeError: '{operator}' not supported between instances of '{}' and 'int'",
        py_type_name(value)
    ))
}

/// The `TypeError` of subtracting two times, either of which may be `None`.
pub(crate) fn not_subtractable(has_end: bool, has_start: bool) -> CallbackError {
    let name = |is_present: bool| {
        if is_present {
            "datetime.datetime"
        } else {
            "NoneType"
        }
    };
    callback_error(format!(
        "TypeError: unsupported operand type(s) for -: '{}' and '{}'",
        name(has_end),
        name(has_start)
    ))
}

/// `float(value)`, failing as Python does.
pub(crate) fn py_float(value: &Value) -> Result<f64, CallbackError> {
    match value {
        _ if is_py_number(value) => {
            py_number(value).ok_or_else(|| callback_error("float() of a number failed"))
        }
        Value::Bool(flag) => Ok(if *flag { 1.0 } else { 0.0 }),
        Value::String(text) => py_float_text(text).ok_or_else(|| {
            callback_error(format!(
                "could not convert string to float: {}",
                repr::str_repr(text)
            ))
        }),
        other => Err(callback_error(format!(
            "TypeError: float() argument must be a string or a real number, not '{}'",
            py_type_name(other)
        ))),
    }
}

/// `float(value)` of an `int` or `bool`, `None` for any other value.
pub(crate) fn py_int_or_bool(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(flag) => Some(if *flag { 1.0 } else { 0.0 }),
        _ if is_py_int(value) => py_number(value),
        _ => None,
    }
}

/// The value of an `int`, `None` for any other value.
pub(crate) fn py_int(value: &Value) -> Option<i128> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .map(i128::from)
            .or_else(|| number.as_u64().map(i128::from)),
        other => py_big_int(other),
    }
}

/// `float(value)` of a number above zero, `None` for any other value.
pub(crate) fn py_positive_number(value: &Value) -> Option<f64> {
    match value {
        _ if is_py_number(value) => py_number(value).filter(|number| *number > 0.0),
        _ => None,
    }
}

/// The label names a metric is called with, and each one's value, `None` for Python's `None`.
pub(crate) struct Labels {
    pub(crate) names: Vec<String>,
    pub(crate) values: Vec<Option<String>>,
}

impl Labels {
    /// Sets label `name`, when the metric has it, to `value`.
    pub(crate) fn set(&mut self, name: &str, value: Option<String>) {
        if let Some(position) = self.names.iter().position(|label| label == name) {
            self.values[position] = value;
        }
    }
}

/// Records metrics into a store with the logger's settings.
pub(crate) struct Emitter<'a> {
    pub(crate) store: &'a Store,
    pub(crate) settings: &'a Settings,
}

impl Emitter<'_> {
    /// The labels metric `name` is called with, valued from `context`.
    pub(crate) fn labels(&self, name: &str, context: &LabelContext) -> Labels {
        let names = self.store.metric_labels(name);
        let values = context.labels(&names);
        Labels { names, values }
    }

    fn kwargs_values(&self, id: FamilyId, labels: &Labels) -> Result<Vec<String>, CallbackError> {
        let family = self.store.labelnames(id);
        let lookup = |name: &String| {
            labels
                .names
                .iter()
                .position(|label| label == name)
                .map(|position| labels.values[position].clone())
        };
        if self.store.is_wrapped(id) {
            return family
                .iter()
                .map(|name| {
                    lookup(name).ok_or_else(|| callback_error(format!("KeyError: '{name}'")))
                })
                .collect::<Result<Vec<_>, _>>()
                .map(|values| label_strings(&values));
        }
        if family.is_empty() {
            return Err(callback_error(format!(
                "ValueError: No label names were set when constructing {}",
                self.store.display_name(id)
            )));
        }
        let mut wanted = family.clone();
        let mut given = labels.names.clone();
        wanted.sort();
        given.sort();
        if wanted != given {
            return Err(callback_error("Incorrect label names"));
        }
        Ok(label_strings(
            &family
                .iter()
                .map(|name| lookup(name).flatten())
                .collect::<Vec<_>>(),
        ))
    }

    /// Applies `op` to the series of `metric` that `labels` name, tracking it as an end user's
    /// series when `track_end_user` is set. A metric the store lacks records nothing.
    pub(crate) fn record(
        &self,
        metric: &str,
        labels: &Labels,
        op: Op,
        track_end_user: bool,
    ) -> Result<(), CallbackError> {
        self.record_with(metric, labels, || Ok(op), track_end_user)
    }

    /// [`Self::record`] with an op that is built, and may fail, only once the labels are checked.
    pub(crate) fn record_with<E: From<CallbackError>>(
        &self,
        metric: &str,
        labels: &Labels,
        op: impl FnOnce() -> Result<Op, E>,
        track_end_user: bool,
    ) -> Result<(), E> {
        let Some(id) = self.store.family(metric) else {
            return Ok(());
        };
        let values = self.kwargs_values(id, labels)?;
        let target = self
            .store
            .labels(id, &values)
            .map_err(|error| callback_error(error.to_string()))?;
        self.store
            .apply(id, &target, op()?)
            .map_err(|error| callback_error(error.to_string()))?;
        if track_end_user {
            self.track_end_user(id, labels);
        }
        Ok(())
    }

    /// Applies `op` to `metric` itself, which has no labels. A metric the store lacks records
    /// nothing.
    pub(crate) fn record_unlabelled(&self, metric: &str, op: Op) -> Result<(), CallbackError> {
        self.store
            .family(metric)
            .map_or(Ok(()), |id| self.store.apply(id, &Target::Parent, op))
            .map_err(|error| callback_error(error.to_string()))
    }

    fn track_end_user(&self, id: FamilyId, labels: &Labels) {
        let Some(position) = labels.names.iter().position(|name| name == "end_user") else {
            return;
        };
        if labels.values[position].is_none() {
            return;
        }
        self.store
            .track_end_user(id, &labels.values, &self.settings.end_user_limits());
    }

    /// Increments metric `name` by `amount`.
    pub(crate) fn inc(
        &self,
        name: &str,
        context: &LabelContext,
        amount: f64,
    ) -> Result<(), CallbackError> {
        self.record(name, &self.labels(name, context), Op::Inc(amount), true)
    }

    /// Observes `amount` in metric `name`.
    pub(crate) fn observe(
        &self,
        name: &str,
        context: &LabelContext,
        amount: f64,
    ) -> Result<(), CallbackError> {
        self.record(name, &self.labels(name, context), Op::Observe(amount), true)
    }

    /// Removes the end user's series of metric `name` that `labels` name.
    pub(crate) fn remove(&self, name: &str, labels: &Labels) {
        if let Some(id) = self.store.family(name) {
            self.store.remove_end_user_series(id, &labels.values);
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;
    use crate::{
        store::{FamilySpec, GaugeMode, Kind, ManualClock},
        success::exception_text,
        tracker::SeriesLimits,
    };

    #[rstest]
    #[case::int(json!(3), Ok(3.0))]
    #[case::bool(json!(true), Ok(1.0))]
    #[case::padded_text(json!(" 2.5 "), Ok(2.5))]
    #[case::bad_text(json!("ten"), Err("could not convert string to float: 'ten'"))]
    #[case::list(json!([1]), Err("float() argument must be a string or a real number, not 'list'"))]
    #[case::none(json!(null), Err("float() argument must be a string or a real number, not 'NoneType'"))]
    fn float_follows_the_python_builtin(#[case] value: Value, #[case] expected: Result<f64, &str>) {
        assert_eq!(
            py_float(&value).map_err(|error| exception_text(&error)),
            expected.map_err(str::to_owned)
        );
    }

    #[rstest]
    #[case::comparison(not_comparable(">=", &json!("slow")), "'>=' not supported between instances of 'str' and 'int'")]
    #[case::missing_end(
        not_subtractable(false, true),
        "unsupported operand type(s) for -: 'NoneType' and 'datetime.datetime'"
    )]
    #[case::missing_start(
        not_subtractable(true, false),
        "unsupported operand type(s) for -: 'datetime.datetime' and 'NoneType'"
    )]
    fn type_errors_carry_the_python_text(#[case] error: CallbackError, #[case] expected: &str) {
        assert_eq!(exception_text(&error), expected);
    }

    #[rstest]
    #[case::gauge(
        Kind::Gauge,
        "litellm_deployment_state",
        "gauge:litellm_deployment_state"
    )]
    #[case::counter(Kind::Counter, "litellm_requests_total", "counter:litellm_requests")]
    fn labels_on_an_unlabelled_family_raise_the_prometheus_client_value_error(
        #[case] kind: Kind,
        #[case] declared: &str,
        #[case] shown: &str,
    ) {
        let store = Store::new(SeriesLimits::default(), Box::new(ManualClock::default()));
        store
            .register(FamilySpec {
                declared: declared.to_owned(),
                documentation: "doc".to_owned(),
                kind,
                labelnames: Vec::new(),
                excluded: Vec::new(),
                buckets: Vec::new(),
                mode: GaugeMode::All,
                is_wrapped: false,
                is_overflow_shared: true,
            })
            .unwrap_or_else(|error| panic!("{error}"));
        let settings = Settings::default();
        let emit = Emitter {
            store: &store,
            settings: &settings,
        };
        let labels = Labels {
            names: vec!["model_id".to_owned()],
            values: vec![Some("m".to_owned())],
        };
        let error = emit
            .record(declared, &labels, Op::Set(1.0), false)
            .err()
            .unwrap_or_else(|| panic!("an unlabelled family refuses labels"));
        let CallbackError::Failed(message) = error else {
            panic!("expected a failed callback, got {error:?}");
        };
        assert_eq!(
            named_error(&message),
            Some((
                "ValueError",
                format!("No label names were set when constructing {shown}").as_str()
            ))
        );
    }
}
