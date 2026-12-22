use std::{
    collections::{BTreeMap, HashMap},
    time::{Duration, Instant},
};

use litellm_auth::InputSource;
use litellm_host_python::{from_py, from_py_argument, json_to_py, to_py};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};

const TIMEOUTS_MODULE: &str = "litellm.rust_bridge.host.timeouts";

/// The keyword arguments every value route shares, validated at the Python boundary.
pub(crate) struct RouteOptions {
    pub(crate) model: String,
    pub(crate) api_key: Option<String>,
    pub(crate) api_base: Option<String>,
    pub(crate) custom_llm_provider: Option<String>,
    pub(crate) extra_headers: Option<Map<String, Value>>,
    pub(crate) timeout: Option<Duration>,
}

/// A caller argument the bridge cannot use, raised as a `ValueError`.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ArgumentError {
    #[error("{0} is required")]
    Required(&'static str),
    #[error("{0} must be a dict")]
    NotADict(&'static str),
    #[error("header values must be strings")]
    HeaderValue,
}

impl From<ArgumentError> for PyErr {
    fn from(error: ArgumentError) -> Self {
        PyValueError::new_err(litellm_error::Report::new(&error).to_string())
    }
}

fn required_object(name: &'static str, value: Value) -> Result<Map<String, Value>, ArgumentError> {
    match value {
        Value::Object(values) => Ok(values),
        _ => Err(ArgumentError::NotADict(name)),
    }
}

fn optional_object(
    name: &'static str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Map<String, Value>>> {
    if value.is_none() {
        return Ok(None);
    }
    Ok(Some(required_object(name, from_py_argument(value)?)?))
}

pub(crate) fn optional_timeout(timeout_seconds: Option<f64>) -> Option<Duration> {
    timeout_seconds
        .filter(|secs| *secs > 0.0)
        .and_then(|secs| Duration::try_from_secs_f64(secs).ok())
        .filter(|timeout| Instant::now().checked_add(*timeout).is_some())
}

pub(crate) fn python_timeout_seconds(py: Python<'_>, timeout: Py<PyAny>) -> PyResult<Option<f64>> {
    py.import(TIMEOUTS_MODULE)?
        .getattr("timeout_to_seconds")?
        .call1((timeout,))?
        .extract()
}

pub(crate) fn required_field<'py>(
    fields: &Bound<'py, PyDict>,
    name: &'static str,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(fields
        .get_item(name)?
        .ok_or(ArgumentError::Required(name))?)
}

pub(crate) fn optional_field<T: DeserializeOwned>(
    fields: &Bound<'_, PyDict>,
    name: &str,
) -> PyResult<Option<T>> {
    fields
        .get_item(name)?
        .map(|value| from_py_argument(&value))
        .transpose()
        .map(Option::flatten)
}

pub(crate) fn optional_object_field(
    fields: &Bound<'_, PyDict>,
    name: &'static str,
) -> PyResult<Option<Map<String, Value>>> {
    fields
        .get_item(name)?
        .map(|value| optional_object(name, &value))
        .transpose()
        .map(Option::flatten)
}

pub(crate) fn value_route_options(fields: &Bound<'_, PyDict>) -> PyResult<RouteOptions> {
    Ok(RouteOptions {
        model: from_py_argument(&required_field(fields, "model")?)?,
        api_key: optional_field(fields, "api_key")?,
        api_base: optional_field(fields, "api_base")?,
        custom_llm_provider: optional_field(fields, "custom_llm_provider")?,
        extra_headers: optional_object_field(fields, "extra_headers")?,
        timeout: optional_timeout(optional_field(fields, "timeout_seconds")?),
    })
}

/// Builds a route's optional body fields from the caller's Python arguments, in `names` order.
/// `lookup` decides what counts as unset: a name it returns `None` for is left out of the map.
pub(crate) fn project_optional_fields<'a, 'py>(
    names: impl IntoIterator<Item = &'a str>,
    lookup: impl Fn(&str) -> PyResult<Option<Bound<'py, PyAny>>>,
) -> PyResult<Map<String, Value>> {
    names
        .into_iter()
        .filter_map(|name| match lookup(name) {
            Ok(Some(value)) => Some(from_py(&value).map(|value| (name.to_string(), value))),
            Ok(None) => None,
            Err(error) => Some(Err(error)),
        })
        .collect()
}

/// Converts a Rust route response to Python and returns `module.response(...)` called on it,
/// so each route's Python factory builds the public LiteLLM response object.
pub(crate) fn public_response(
    py: Python<'_>,
    module: &str,
    response: &(impl Serialize + ?Sized),
) -> PyResult<Py<PyAny>> {
    py.import(module)?
        .getattr("response")?
        .call1((to_py(py, response)?,))
        .map(Bound::unbind)
}

pub(crate) fn public_json_response(
    py: Python<'_>,
    module: &str,
    response: &(impl Serialize + ?Sized),
) -> PyResult<Py<PyAny>> {
    let factory = py.import(module)?.getattr("response")?;
    let document =
        serde_json::to_value(response).map_err(|error| PyValueError::new_err(error.to_string()))?;
    factory
        .call1((json_to_py(py, &document)?,))
        .map(Bound::unbind)
}

struct RequestFieldSources<'py> {
    body: Option<Bound<'py, PyAny>>,
    credentials: Option<Bound<'py, PyAny>>,
}

impl<'py> RequestFieldSources<'py> {
    fn extract(proxy_request: &Bound<'py, PyAny>) -> PyResult<Self> {
        let proxy_request = proxy_request.cast::<PyDict>()?;

        let body = proxy_request
            .get_item("body_fields")?
            .or(proxy_request.get_item("body")?);

        let credentials = proxy_request.get_item("credential_fields")?;

        Ok(Self { body, credentials })
    }

    fn contains(&self, name: &str) -> bool {
        self.body
            .as_ref()
            .is_some_and(|fields| fields.contains(name).unwrap_or(false))
            || self
                .credentials
                .as_ref()
                .is_some_and(|fields| fields.contains(name).unwrap_or(false))
    }
}

pub(crate) fn request_input_sources<'a>(
    kwargs: &Bound<'_, PyDict>,
    names: impl Iterator<Item = &'a str>,
) -> PyResult<BTreeMap<String, InputSource>> {
    let Some(proxy_request) = kwargs.get_item("proxy_server_request")? else {
        return Ok(BTreeMap::new());
    };

    let sources = RequestFieldSources::extract(&proxy_request)?;

    Ok(names
        .filter(|name| sources.contains(name))
        .map(|name| (name.to_string(), InputSource::Request))
        .collect())
}

pub(crate) fn marshal_headers(
    headers: Option<Value>,
) -> Result<HashMap<String, String>, ArgumentError> {
    let headers = match headers {
        Some(headers) => required_object("headers", headers)?,
        None => Map::new(),
    };
    headers
        .into_iter()
        .map(|(name, value)| match value {
            Value::String(value) => Ok((name, value)),
            _ => Err(ArgumentError::HeaderValue),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use pyo3::exceptions::PyTypeError;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn eval<'py>(py: Python<'py>, source: &std::ffi::CStr) -> Bound<'py, PyDict> {
        let locals = PyDict::new(py);
        py.run(source, Some(&locals), Some(&locals)).unwrap();
        locals
    }

    #[rstest]
    #[case::seconds(Some(1.5), Some(Duration::from_millis(1500)))]
    #[case::unset(None, None)]
    #[case::zero(Some(0.0), None)]
    #[case::infinite(Some(f64::INFINITY), None)]
    #[case::past_what_a_duration_holds(Some(1e30), None)]
    #[case::past_what_the_clock_holds(Some(1e19), None)]
    fn a_timeout_too_long_to_wait_out_is_no_timeout(
        #[case] seconds: Option<f64>,
        #[case] expected: Option<Duration>,
    ) {
        assert_eq!(optional_timeout(seconds), expected);
    }

    #[rstest]
    #[case::keep_none(false)]
    #[case::skip_none(true)]
    fn selected_fields_preserve_lookup_order_and_caller_none_policy(#[case] skip_none: bool) {
        Python::initialize();
        Python::attach(|py| {
            let locals = eval(
                py,
                c"
reads = []
fields = {'first': {'future': [None, True, 2]}, 'second': None, 'unused': object()}
def lookup(name):
    reads.append(name)
    if name == 'first':
        fields['last'] = 'observed after first'
    return fields.get(name)
",
            );
            let lookup = locals.get_item("lookup").unwrap().unwrap();
            let result = project_optional_fields(["first", "second", "last"], |name| {
                let value = lookup.call1((name,))?;
                Ok((!skip_none || !value.is_none()).then_some(value))
            })
            .unwrap();
            let expected = if skip_none {
                json!({"first": {"future": [null, true, 2]}, "last": "observed after first"})
            } else {
                json!({"first": {"future": [null, true, 2]}, "second": null, "last": "observed after first"})
            };
            assert_eq!(Value::Object(result), expected);
            assert_eq!(
                locals
                    .get_item("reads")
                    .unwrap()
                    .unwrap()
                    .extract::<Vec<String>>()
                    .unwrap(),
                ["first", "second", "last"]
            );
        });
    }

    #[rstest]
    fn selected_field_failure_stops_lookup_and_keeps_python_provenance() {
        Python::initialize();
        Python::attach(|py| {
            let locals = eval(
                py,
                c"
reads = []
failure = LookupError('selected field failed')
cause = ValueError('cause')
def lookup(name):
    reads.append(name)
    raise failure from cause
",
            );
            let lookup = locals.get_item("lookup").unwrap().unwrap();
            let error =
                project_optional_fields(["first", "later"], |name| lookup.call1((name,)).map(Some))
                    .unwrap_err();
            assert!(
                error
                    .value(py)
                    .is(locals.get_item("failure").unwrap().unwrap())
            );
            assert!(
                error
                    .cause(py)
                    .unwrap()
                    .value(py)
                    .is(locals.get_item("cause").unwrap().unwrap())
            );
            assert!(error.traceback(py).is_some());
            assert_eq!(
                locals
                    .get_item("reads")
                    .unwrap()
                    .unwrap()
                    .extract::<Vec<String>>()
                    .unwrap(),
                ["first"]
            );
        });
    }

    #[rstest]
    #[case::lookup_failure(false)]
    #[case::factory_failure(true)]
    fn public_response_resolves_factory_before_serializing_and_keeps_its_errors(
        #[case] factory: bool,
    ) {
        struct Observed<'a>(&'a std::cell::Cell<bool>);

        impl Serialize for Observed<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                self.0.set(true);
                json!({"future": [null, true]}).serialize(serializer)
            }
        }

        Python::initialize();
        Python::attach(|py| {
            let module_name = if factory {
                "bridge_response_conversion_test_factory"
            } else {
                "bridge_response_conversion_test_lookup"
            };
            let locals = eval(
                py,
                c"
import types
failure = LookupError('response failed')
cause = ValueError('cause')
received = []
def fail(name):
    raise failure from cause
def response(value):
    received.append(value)
    return fail('response')
module = types.ModuleType('bridge_response_conversion_test')
module.__getattr__ = fail
",
            );
            py.import("sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .set_item(module_name, locals.get_item("module").unwrap().unwrap())
                .unwrap();
            if factory {
                locals
                    .get_item("module")
                    .unwrap()
                    .unwrap()
                    .setattr("response", locals.get_item("response").unwrap().unwrap())
                    .unwrap();
            }
            let serialized = std::cell::Cell::new(false);
            let error = public_response(py, module_name, &Observed(&serialized)).unwrap_err();
            assert_eq!(serialized.get(), factory);
            assert!(
                error
                    .value(py)
                    .is(locals.get_item("failure").unwrap().unwrap())
            );
            assert!(
                error
                    .cause(py)
                    .unwrap()
                    .value(py)
                    .is(locals.get_item("cause").unwrap().unwrap())
            );
            assert!(error.traceback(py).is_some());
            let received: Value = from_py(&locals.get_item("received").unwrap().unwrap()).unwrap();
            assert_eq!(
                received,
                if factory {
                    json!([{"future": [null, true]}])
                } else {
                    json!([])
                }
            );
            py.import("sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .del_item(module_name)
                .unwrap();
        });
    }

    fn sources(
        py: Python<'_>,
        proxy: &Bound<'_, PyAny>,
        names: &[&str],
    ) -> PyResult<BTreeMap<String, InputSource>> {
        let kwargs = PyDict::new(py);
        kwargs.set_item("proxy_server_request", proxy)?;
        request_input_sources(&kwargs, names.iter().copied())
    }

    #[serde_with::serde_as]
    #[derive(Debug, serde::Deserialize, serde::Serialize, PartialEq)]
    struct Numbers {
        #[serde_as(deserialize_as = "Option<Vec<litellm_python_compat::pydantic::ValidatedI64>>")]
        integers: Option<Vec<i64>>,
        #[serde_as(deserialize_as = "Option<litellm_llms_types::serde_compat::FiniteF64>")]
        float: Option<f64>,
    }

    #[rstest::rstest]
    #[case::empty(json!({}))]
    #[case::explicit_nulls(json!({"integers": null, "float": null}))]
    #[case::lax_values(json!({
        "integers": [i64::MIN, i64::MAX, "9007199254740993.0", " +1_000.00 ", true, 3.0],
        "float": " 1.25 ",
    }))]
    #[case::integer_overflow(json!({"integers": [u64::MAX]}))]
    #[case::imprecise_integer_string(json!({"integers": ["1.0000000000000001"]}))]
    #[case::fractional_integer(json!({"integers": [2.5]}))]
    #[case::nan_string(json!({"float": "NaN"}))]
    #[case::infinity_string(json!({"float": "inf"}))]
    #[case::overflowing_float_string(json!({"float": "1e999"}))]
    #[case::boolean_float(json!({"float": true}))]
    #[case::large_integer_float(json!({"float": u64::MAX}))]
    fn numeric_adapters_agree_across_json_and_python_boundaries(#[case] input: Value) {
        Python::initialize();
        Python::attach(|py| {
            let expected = serde_json::from_value::<Numbers>(input.clone());
            let python = litellm_host_python::to_py(py, &input).unwrap();
            let actual = from_py::<Numbers>(python.bind(py));
            match (expected, actual) {
                (Ok(expected), Ok(actual)) => {
                    assert_eq!(actual, expected);
                    let serialized = litellm_host_python::to_py(py, &actual).unwrap();
                    assert_eq!(
                        from_py::<Value>(serialized.bind(py)).unwrap(),
                        serde_json::to_value(expected).unwrap()
                    );
                }
                (Err(_), Err(_)) => {}
                mismatch => panic!("boundary mismatch for {input}: {mismatch:?}"),
            }
        });
    }

    #[rstest::rstest]
    #[case::nan(c"{'float': float('nan')}")]
    #[case::infinity(c"{'float': float('inf')}")]
    #[case::infinite_integer(c"{'integers': [float('inf')]}")]
    #[case::integer_overflow(c"{'integers': [2 ** 100]}")]
    fn non_finite_and_overflowing_python_numbers_are_rejected(#[case] source: &std::ffi::CStr) {
        Python::initialize();
        Python::attach(|py| {
            let value = py.eval(source, None, None).unwrap();
            assert!(from_py::<Numbers>(&value).is_err());
        });
    }

    #[test]
    fn argument_converters_keep_nested_values_and_accept_explicit_none() {
        Python::initialize();
        Python::attach(|py| {
            let params = py.eval(c"{'temperature': 0.2}", None, None).unwrap();
            assert_eq!(
                optional_object("optional_params", &params).unwrap(),
                Some(required_object("optional_params", json!({"temperature": 0.2})).unwrap())
            );
            assert_eq!(
                optional_object("optional_params", &py.None().into_bound(py)).unwrap(),
                None
            );
            assert_eq!(
                optional_object("extra_headers", &py.None().into_bound(py)).unwrap(),
                None
            );
        });
    }

    #[test]
    fn missing_none_and_empty_proxy_metadata_are_distinct() {
        Python::initialize();
        Python::attach(|py| {
            let kwargs = PyDict::new(py);
            assert!(
                request_input_sources(&kwargs, ["api_key"].into_iter())
                    .unwrap()
                    .is_empty()
            );

            kwargs.set_item("proxy_server_request", py.None()).unwrap();
            assert!(
                request_input_sources(&kwargs, ["api_key"].into_iter())
                    .unwrap_err()
                    .is_instance_of::<PyTypeError>(py)
            );

            kwargs
                .set_item("proxy_server_request", PyDict::new(py))
                .unwrap();
            assert!(
                request_input_sources(&kwargs, ["api_key"].into_iter())
                    .unwrap()
                    .is_empty()
            );
        });
    }

    #[test]
    fn body_fields_win_over_body_and_explicit_none_does_not_fall_back() {
        Python::initialize();
        Python::attach(|py| {
            let locals = eval(
                py,
                c"
proxy = {'body_fields': ['api_key'], 'body': ['api_base']}
none_fields = {'body_fields': None, 'body': ['api_key']}
body_only = {'body': ['api_base']}
",
            );
            let named = sources(
                py,
                &locals.get_item("proxy").unwrap().unwrap(),
                &["api_key", "api_base"],
            )
            .unwrap();
            assert_eq!(named.get("api_key").copied(), Some(InputSource::Request));
            assert!(!named.contains_key("api_base"));

            assert!(
                sources(
                    py,
                    &locals.get_item("none_fields").unwrap().unwrap(),
                    &["api_key"],
                )
                .unwrap()
                .is_empty()
            );

            let body_only = sources(
                py,
                &locals.get_item("body_only").unwrap().unwrap(),
                &["api_base"],
            )
            .unwrap();
            assert_eq!(
                body_only.get("api_base").copied(),
                Some(InputSource::Request)
            );
        });
    }

    #[test]
    fn body_and_credential_membership_can_mark_request_fields() {
        Python::initialize();
        Python::attach(|py| {
            let locals = eval(
                py,
                c"
class Raising:
    def __contains__(self, item):
        raise RuntimeError('credential membership')
proxy = {
    'body_fields': ['api_key'],
    'credential_fields': Raising(),
}
credentials_only = {'credential_fields': ['extra_headers']}
erroring = {'body_fields': Raising()}
extra = {'body_fields': ['api_key', 'unused']}
",
            );
            let skipped = sources(
                py,
                &locals.get_item("proxy").unwrap().unwrap(),
                &["api_key"],
            )
            .unwrap();
            assert_eq!(skipped.get("api_key").copied(), Some(InputSource::Request));

            let credentials = sources(
                py,
                &locals.get_item("credentials_only").unwrap().unwrap(),
                &["extra_headers"],
            )
            .unwrap();
            assert_eq!(
                credentials.get("extra_headers").copied(),
                Some(InputSource::Request)
            );

            assert!(
                sources(
                    py,
                    &locals.get_item("erroring").unwrap().unwrap(),
                    &["api_key"],
                )
                .unwrap()
                .is_empty()
            );

            let requested = sources(
                py,
                &locals.get_item("extra").unwrap().unwrap(),
                &["api_key"],
            )
            .unwrap();
            assert_eq!(requested.len(), 1);
            assert_eq!(
                requested.get("api_key").copied(),
                Some(InputSource::Request)
            );
        });
    }
}
