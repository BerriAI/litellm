//! Python values as this crate carries them in JSON. What JSON can hold is plain JSON, and two
//! markers stand for the rest: `{"$num": text}` is an `int` too wide for JSON or a `float` that
//! is not finite, and `{"$py": text}` is any other object, held as its `str()`, with its type
//! name under `$type` and `"$truthy": false` when `bool()` of it is false. The Python behavior
//! read off these values (`repr`, `str`, `bool`, `float`) comes from `litellm-python-compat`.

use litellm_python_compat::{json, number, repr, truthy, unicode};
use serde_json::Value;

/// The key holding an object's `str()`.
pub(crate) const OPAQUE_KEY: &str = "$py";
/// The key holding a number's Python text.
pub(crate) const NUMBER_KEY: &str = "$num";
/// The key set to `false` when `bool()` of an object is false.
const TRUTHY_KEY: &str = "$truthy";
/// The key holding an object's type name.
const TYPE_KEY: &str = "$type";

/// The `str()` an object marker holds, `None` for any other value.
fn opaque(value: &Value) -> Option<&str> {
    let Value::Object(map) = value else {
        return None;
    };
    let text = map.get(OPAQUE_KEY)?.as_str()?;
    map.iter()
        .all(|(key, item)| match key.as_str() {
            OPAQUE_KEY => true,
            TRUTHY_KEY => item.is_boolean(),
            TYPE_KEY => item.is_string(),
            _ => false,
        })
        .then_some(text)
}

/// The Python text a number marker holds, `None` for any other value.
fn tagged_number(value: &Value) -> Option<&str> {
    match value {
        Value::Object(map) if map.len() == 1 => map.get(NUMBER_KEY).and_then(Value::as_str),
        _ => None,
    }
}

fn is_int_text(text: &str) -> bool {
    let digits = text.strip_prefix('-').unwrap_or(text);
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether `value` is a marker rather than a JSON object of its own.
pub(crate) fn is_opaque(value: &Value) -> bool {
    opaque(value).is_some() || tagged_number(value).is_some()
}

/// The object marker for an object whose `str()` is `text`.
pub(crate) fn opaque_marker(text: &str, is_truthy: bool, type_name: &str) -> Value {
    let mut members = serde_json::Map::from_iter([
        (OPAQUE_KEY.to_owned(), Value::from(text)),
        (TYPE_KEY.to_owned(), Value::from(type_name)),
    ]);
    if !is_truthy {
        members.insert(TRUTHY_KEY.to_owned(), Value::Bool(false));
    }
    Value::Object(members)
}

/// `repr(value)`.
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::String(text) => repr::str_repr(text),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(py_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => match opaque(value).or_else(|| tagged_number(value)) {
            Some(text) => text.to_owned(),
            None => format!(
                "{{{}}}",
                map.iter()
                    .map(|(key, item)| format!("{}: {}", repr::str_repr(key), py_repr(item)))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        },
        scalar => json::loaded_str(scalar),
    }
}

/// `str(value)`.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::Array(_) | Value::Object(_) => py_repr(value),
        scalar => json::loaded_str(scalar),
    }
}

/// Whether `value` is a Python `int`.
pub(crate) fn is_py_int(value: &Value) -> bool {
    match value {
        Value::Number(number) => number.is_i64() || number.is_u64(),
        other => tagged_number(other).is_some_and(is_int_text),
    }
}

/// Whether `value` is a Python `int` or `float`, not counting `bool`.
pub(crate) fn is_py_number(value: &Value) -> bool {
    matches!(value, Value::Number(_)) || tagged_number(value).is_some()
}

/// `float(value)` of an `int` or `float`, `None` for any other value.
pub(crate) fn py_number(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        other => tagged_number(other).and_then(|text| text.parse().ok()),
    }
}

/// `float(value)` of an `int` or `float`, `None` for an `int` too large for a float, where
/// Python raises `OverflowError`.
pub(crate) fn py_float_int(value: &Value) -> Option<f64> {
    let number = py_number(value)?;
    (number.is_finite() || !is_py_int(value)).then_some(number)
}

/// `float(text)` for a `str`, `None` where Python raises `ValueError`.
pub(crate) fn py_float_text(text: &str) -> Option<f64> {
    number::float(&unicode::ascii_digits(text))
}

/// The value of an `int` marker, `None` for any other value.
pub(crate) fn py_big_int(value: &Value) -> Option<i128> {
    tagged_number(value)
        .filter(|text| is_int_text(text))
        .and_then(|text| text.parse().ok())
}

/// `type(value).__name__`.
pub(crate) fn py_type_name(value: &Value) -> &str {
    match value {
        Value::Object(map) if opaque(value).is_some() => map
            .get(TYPE_KEY)
            .and_then(Value::as_str)
            .unwrap_or("object"),
        Value::Object(_) if is_py_int(value) => "int",
        Value::Object(_) if tagged_number(value).is_some() => "float",
        other => json::type_name(other),
    }
}

/// `bool(value)`.
pub(crate) fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Object(map) if opaque(value).is_some() => {
            map.get(TRUTHY_KEY) != Some(&Value::Bool(false))
        }
        other => truthy::json_truthy(other),
    }
}

/// `value or ""`.
pub(crate) fn or_empty(value: &Value) -> Value {
    if is_truthy(value) {
        value.clone()
    } else {
        Value::from("")
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    #[rstest]
    #[case(json!({"$num": "1".to_owned() + &"0".repeat(400)}), None)]
    #[case(json!({"$num": "inf"}), Some(f64::INFINITY))]
    #[case(json!(7), Some(7.0))]
    fn an_int_too_large_for_a_float_has_no_float_reading(
        #[case] value: Value,
        #[case] expected: Option<f64>,
    ) {
        assert_eq!(py_float_int(&value), expected);
    }

    #[rstest]
    #[case::ascii("12.5", Some(12.5))]
    #[case::unicode_digits("\u{0661}\u{0662}.\u{0665}", Some(12.5))]
    #[case::padded(" 2.5 ", Some(2.5))]
    #[case::underscores("1_000", Some(1000.0))]
    #[case::infinity("-Infinity", Some(f64::NEG_INFINITY))]
    #[case::stray_underscore("1__0", None)]
    #[case::text("ten", None)]
    fn text_reads_as_python_float(#[case] text: &str, #[case] expected: Option<f64>) {
        assert_eq!(py_float_text(text), expected);
    }

    #[rstest]
    #[case(json!(null), "None")]
    #[case(json!(true), "True")]
    #[case(json!(42), "42")]
    #[case(json!(2.5), "2.5")]
    #[case(json!(3.0), "3.0")]
    #[case(json!(1e16), "1e+16")]
    #[case(json!("x"), "x")]
    #[case(json!(["a", 1, null]), "['a', 1, None]")]
    #[case(json!({"k": "it's"}), "{'k': \"it's\"}")]
    #[case(json!(["\u{85}\u{a0}"]), "['\\x85\\xa0']")]
    #[case(json!({"$py": "<obj>"}), "<obj>")]
    #[case(json!({"$num": "nan"}), "nan")]
    #[case(json!({"$num": "-inf"}), "-inf")]
    #[case(json!({"$num": "100000000000000000000"}), "100000000000000000000")]
    #[case(json!([{"$num": "inf"}]), "[inf]")]
    fn json_values_print_as_python_str(#[case] value: Value, #[case] expected: &str) {
        assert_eq!(py_str(&value), expected);
    }

    #[rstest]
    #[case::finite(json!(2.5), Some(2.5), "float")]
    #[case::positive_infinity(json!({"$num": "inf"}), Some(f64::INFINITY), "float")]
    #[case::negative_infinity(json!({"$num": "-inf"}), Some(f64::NEG_INFINITY), "float")]
    #[case::big_int(json!({"$num": "100000000000000000000"}), Some(1e20), "int")]
    #[case::opaque(json!({"$py": "inf"}), None, "object")]
    #[case::typed_opaque(json!({"$py": "[1]", "$type": "list"}), None, "list")]
    #[case::falsy_typed_opaque(json!({"$py": "[]", "$type": "list", "$truthy": false}), None, "list")]
    #[case::text(json!("inf"), None, "str")]
    fn tagged_numbers_read_as_python_numbers(
        #[case] value: Value,
        #[case] expected: Option<f64>,
        #[case] type_name: &str,
    ) {
        assert_eq!(py_number(&value), expected);
        assert_eq!(py_type_name(&value), type_name);
    }

    #[rstest]
    fn a_tagged_nan_reads_as_nan() {
        assert!(py_number(&json!({"$num": "nan"})).is_some_and(f64::is_nan));
    }

    #[rstest]
    #[case::falsy_object(json!({"$py": "[]", "$truthy": false}), false)]
    #[case::object(json!({"$py": "<obj>"}), true)]
    #[case::empty_text(json!(""), false)]
    #[case::zero(json!(0), false)]
    #[case::big_int(json!({"$num": "100000000000000000000"}), true)]
    fn values_are_truthy_as_python_reads_them(#[case] value: Value, #[case] expected: bool) {
        assert_eq!(is_truthy(&value), expected);
    }
}
