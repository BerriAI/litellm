//! Pydantic's lax `bool`, `int`, `float` and `datetime` validation: `TypeAdapter(bool)` and the
//! like.

use num_bigint::BigInt;
use serde::{Deserialize, Deserializer, de::Error};
use serde_with::DeserializeAs;

use crate::{
    Value,
    datetime::{IsoDateTime, fromisoformat},
};

const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
/// pydantic refuses an integer longer than this once cleaned, a `-` included. Checking first also
/// keeps decimal parsing, quadratic in the digit count, from running on a huge string.
const MAX_INT_TEXT_LEN: usize = 4300;

/// `TypeAdapter(bool).validate_python(value)`, or `None` where pydantic raises `ValidationError`.
pub fn validate_bool(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::Int(number) => match i8::try_from(number) {
            Ok(0) => Some(false),
            Ok(1) => Some(true),
            _ => None,
        },
        Value::Float(number) if *number == 0.0 => Some(false),
        Value::Float(number) if *number == 1.0 => Some(true),
        Value::Str(text) => match text.to_ascii_lowercase().as_str() {
            "0" | "off" | "f" | "false" | "n" | "no" => Some(false),
            "1" | "on" | "t" | "true" | "y" | "yes" => Some(true),
            _ => None,
        },
        _ => None,
    }
}

/// `TypeAdapter(float).validate_python(value)`, or `None` where pydantic raises `ValidationError`.
/// A text value is read as `float(text)` reads it, which pydantic matches for the forms LiteLLM
/// stores.
pub fn validate_float(value: &Value) -> Option<f64> {
    use num_traits::ToPrimitive;
    match value {
        Value::Float(number) => Some(*number),
        Value::Int(number) => number.to_f64().filter(|number| number.is_finite()),
        Value::Bool(flag) => Some(f64::from(u8::from(*flag))),
        Value::Str(text) => crate::number::float(text),
        Value::Bytes(bytes) => std::str::from_utf8(bytes)
            .ok()
            .and_then(crate::number::float),
        _ => None,
    }
}

/// pydantic reads a number above this as milliseconds since 1970-01-01, and seconds otherwise.
const MILLISECONDS_ABOVE: f64 = 2e10;

/// `TypeAdapter(datetime).validate_python(value)`, or `None` where pydantic raises
/// `ValidationError`. A number, or text that is one, is a UTC time since 1970-01-01. Other text is
/// read as `datetime.fromisoformat` reads it, which pydantic matches for the forms LiteLLM stores.
pub fn validate_datetime(value: &Value) -> Option<IsoDateTime> {
    let number = match value {
        Value::Bool(_) => return None,
        Value::Str(text) => match crate::number::float(text) {
            Some(number) => number,
            None => return fromisoformat(text),
        },
        value => validate_float(value)?,
    };
    if number.abs() > MILLISECONDS_ABOVE {
        IsoDateTime::from_milliseconds(number)
    } else {
        IsoDateTime::from_timestamp(number)
    }
}

/// `TypeAdapter(int).validate_python(value)`, or `None` where pydantic raises `ValidationError`.
pub fn validate_int(value: &Value) -> Option<BigInt> {
    match value {
        Value::Bool(flag) => Some(BigInt::from(u8::from(*flag))),
        Value::Int(number) => Some(number.clone()),
        Value::Float(number)
            if number.fract() == 0.0 && (-TWO_POW_63 < *number && *number < TWO_POW_63) =>
        {
            Some(BigInt::from(*number as i64))
        }
        Value::Str(text) => int_text(text.trim()),
        _ => None,
    }
}

fn int_text(text: &str) -> Option<BigInt> {
    let whole = match text.split_once('.') {
        Some((whole, fraction))
            if !fraction.is_empty() && fraction.bytes().all(|byte| byte == b'0') =>
        {
            whole
        }
        Some(_) => return None,
        None => text,
    };
    let (negative, digits) = match whole.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, whole.strip_prefix('+').unwrap_or(whole)),
    };
    let well_formed = !digits.is_empty()
        && !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'_');
    if !well_formed {
        return None;
    }
    let digits = digits.replace('_', "");
    let significant = digits.trim_start_matches('0').len();
    if usize::from(negative) + significant > MAX_INT_TEXT_LEN {
        return None;
    }
    let magnitude = BigInt::parse_bytes(digits.as_bytes(), 10)?;
    Some(if negative { -magnitude } else { magnitude })
}

/// [`validate_int`] as a `serde_with` adapter on an `i64`, failing where pydantic raises or the integer
/// does not fit.
pub struct ValidatedI64;

impl<'de> DeserializeAs<'de, i64> for ValidatedI64 {
    fn deserialize_as<D: Deserializer<'de>>(deserializer: D) -> Result<i64, D::Error> {
        validate_int(&Value::deserialize(deserializer)?)
            .and_then(|number| i64::try_from(number).ok())
            .ok_or_else(|| D::Error::custom("expected an integer in the i64 range"))
    }
}

/// [`validate_int`] as a `serde_with` adapter on a count, failing where pydantic raises or the
/// integer is negative or does not fit a `u64`.
pub struct ValidatedU64;

impl<'de> DeserializeAs<'de, u64> for ValidatedU64 {
    fn deserialize_as<D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        validate_int(&Value::deserialize(deserializer)?)
            .and_then(|number| u64::try_from(number).ok())
            .ok_or_else(|| D::Error::custom("expected an integer in the u64 range"))
    }
}
