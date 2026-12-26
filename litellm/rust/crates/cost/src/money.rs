use std::iter::Sum;
use std::ops::{Add, Mul};

use crate::priced::Quantity;

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct UnitPrice(f64);

#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct Usd(f64);

/// A factor on a call's token costs. `new` reads an uplift, never below 1, and a `DiscountMultiplier` is the only
/// way to one below it
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct Multiplier(f64);

/// A factor that lowers a call's token costs, above 0 and never above 1
#[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
pub struct DiscountMultiplier(f64);

impl UnitPrice {
    pub const FREE: Self = Self(0.0);

    pub fn new(usd_per_unit: f64) -> Option<Self> {
        (usd_per_unit.is_finite() && usd_per_unit >= 0.0).then_some(Self(usd_per_unit))
    }
    pub fn get(self) -> f64 {
        self.0
    }
    pub fn halved(self) -> Self {
        Self(self.0 * 0.5)
    }
    pub fn doubled(self) -> Self {
        Self(self.0 * 2.0)
    }
}

impl Usd {
    /// This amount billed `count` times over
    pub(crate) fn times(self, count: u64) -> Self {
        Self(self.0 * count as f64)
    }

    pub const ZERO: Self = Self(0.0);

    pub fn new(amount: f64) -> Option<Self> {
        (amount.is_finite() && amount >= 0.0).then_some(Self(amount))
    }
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Multiplier {
    pub fn new(factor: f64) -> Option<Self> {
        (factor.is_finite() && factor >= 1.0).then_some(Self(factor))
    }
    pub fn get(self) -> f64 {
        self.0
    }
}

/// A discount is applied the way an uplift is, as one more factor on the call's token costs
impl From<DiscountMultiplier> for Multiplier {
    fn from(discount: DiscountMultiplier) -> Self {
        Self(discount.0)
    }
}

impl DiscountMultiplier {
    pub fn new(factor: f64) -> Option<Self> {
        (factor > 0.0 && factor <= 1.0).then_some(Self(factor))
    }
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Mul<Quantity> for UnitPrice {
    type Output = Usd;

    fn mul(self, quantity: Quantity) -> Usd {
        match quantity {
            Quantity::Count(units) => Usd(self.0 * units as f64),
            Quantity::Duration(duration) => Usd(self.0 * duration.as_secs_f64()),
            Quantity::Fraction(units) => Usd(self.0 * units),
        }
    }
}

impl Mul<Multiplier> for UnitPrice {
    type Output = UnitPrice;

    fn mul(self, factor: Multiplier) -> UnitPrice {
        UnitPrice(self.0 * factor.0)
    }
}

impl Mul<Multiplier> for Usd {
    type Output = Usd;

    fn mul(self, factor: Multiplier) -> Usd {
        Usd(self.0 * factor.0)
    }
}

impl Add for Usd {
    type Output = Usd;

    fn add(self, other: Usd) -> Usd {
        Usd(self.0 + other.0)
    }
}

impl Usd {
    /// Python's `sum()` over floats, which CPython 3.12 and later adds with Neumaier compensation, so the last bit
    /// can differ from adding left to right. python-compat has the same sum and depends on this crate through
    /// litellm-host, so it cannot be called from here
    pub(crate) fn python_sum(amounts: impl Iterator<Item = Usd>) -> Usd {
        let (total, compensation) =
            amounts.fold((0.0_f64, 0.0_f64), |(total, compensation), Usd(amount)| {
                let next = total + amount;
                let lost = if total.abs() >= amount.abs() {
                    (total - next) + amount
                } else {
                    (amount - next) + total
                };
                (next, compensation + lost)
            });
        if compensation != 0.0 && compensation.is_finite() {
            Usd(total + compensation)
        } else {
            Usd(total)
        }
    }
}

impl Sum for Usd {
    fn sum<I: Iterator<Item = Usd>>(amounts: I) -> Usd {
        amounts.fold(Usd::ZERO, Add::add)
    }
}

#[cfg(feature = "serde")]
mod serde_impls {
    use std::fmt;

    use serde::de::{self, Deserialize, Deserializer, Visitor};
    use serde::ser::{Serialize, Serializer};

    use super::{DiscountMultiplier, Multiplier, UnitPrice};

    #[derive(Clone, Copy)]
    struct Number(&'static str);

    impl Visitor<'_> for Number {
        type Value = f64;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str(self.0)
        }

        fn visit_i64<E: de::Error>(self, value: i64) -> Result<f64, E> {
            Ok(value as f64)
        }

        fn visit_u64<E: de::Error>(self, value: u64) -> Result<f64, E> {
            Ok(value as f64)
        }

        fn visit_f64<E: de::Error>(self, value: f64) -> Result<f64, E> {
            Ok(value)
        }

        fn visit_str<E: de::Error>(self, value: &str) -> Result<f64, E> {
            value
                .trim()
                .parse()
                .map_err(|_| E::invalid_value(de::Unexpected::Str(value), &self))
        }
    }

    fn deserialize_checked<'de, D: Deserializer<'de>, T>(
        deserializer: D,
        expected: Number,
        new: fn(f64) -> Option<T>,
    ) -> Result<T, D::Error> {
        let number = deserializer.deserialize_any(expected)?;
        new(number)
            .ok_or_else(|| de::Error::invalid_value(de::Unexpected::Float(number), &expected))
    }

    impl Serialize for UnitPrice {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_f64(self.0)
        }
    }

    impl Serialize for Multiplier {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_f64(self.0)
        }
    }

    impl<'de> Deserialize<'de> for UnitPrice {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserialize_checked(deserializer, Number("a non-negative USD amount"), Self::new)
        }
    }

    impl Serialize for DiscountMultiplier {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.serialize_f64(self.0)
        }
    }

    impl<'de> Deserialize<'de> for DiscountMultiplier {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserialize_checked(
                deserializer,
                Number("a discount multiplier above 0 and at most 1"),
                Self::new,
            )
        }
    }

    impl<'de> Deserialize<'de> for Multiplier {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
            deserialize_checked(
                deserializer,
                Number("a multiplier of at least 1"),
                Self::new,
            )
        }
    }
}

#[cfg(feature = "schema")]
mod schema {
    use std::borrow::Cow;

    use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};

    use super::{DiscountMultiplier, Multiplier, UnitPrice};

    impl JsonSchema for DiscountMultiplier {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "DiscountMultiplier".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({"type": "number", "exclusiveMinimum": 0, "maximum": 1})
        }
    }

    impl JsonSchema for UnitPrice {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "UnitPrice".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({"type": "number", "minimum": 0})
        }
    }

    impl JsonSchema for Multiplier {
        fn inline_schema() -> bool {
            true
        }
        fn schema_name() -> Cow<'static, str> {
            "Multiplier".into()
        }
        fn json_schema(_: &mut SchemaGenerator) -> Schema {
            json_schema!({"type": "number", "minimum": 1})
        }
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::price(0.5)]
    #[case::free(0.0)]
    fn unit_price_keeps_finite_non_negative_values(#[case] value: f64) {
        assert_eq!(UnitPrice::new(value).map(UnitPrice::get), Some(value));
    }

    #[rstest]
    #[case::negative(-1e-9)]
    #[case::nan(f64::NAN)]
    #[case::infinite(f64::INFINITY)]
    fn unit_price_rejects_what_no_price_can_be(#[case] value: f64) {
        assert_eq!(UnitPrice::new(value), None);
    }

    #[rstest]
    #[case::uplift(1.1, true)]
    #[case::neutral(1.0, true)]
    #[case::discount(0.5, false)]
    #[case::nan(f64::NAN, false)]
    fn multiplier_is_never_a_discount(#[case] value: f64, #[case] accepted: bool) {
        assert_eq!(Multiplier::new(value).is_some(), accepted);
    }

    #[rstest]
    #[case::discount(0.7, true)]
    #[case::neutral(1.0, true)]
    #[case::uplift(1.1, false)]
    #[case::free(0.0, false)]
    #[case::negative(-0.5, false)]
    #[case::nan(f64::NAN, false)]
    fn discount_multiplier_only_lowers_a_cost(#[case] value: f64, #[case] accepted: bool) {
        assert_eq!(DiscountMultiplier::new(value).is_some(), accepted);
    }

    #[rstest]
    fn amounts_follow_units_times_price_then_uplift() {
        let price = UnitPrice::new(0.25).unwrap();
        let uplift = Multiplier::new(2.0).unwrap();

        let total: Usd = [
            price * Quantity::Count(4),
            (price * uplift) * Quantity::Count(2),
        ]
        .into_iter()
        .sum();

        assert_eq!(total.get(), 2.0);
        assert_eq!((total * uplift).get(), 4.0);
    }

    #[rstest]
    fn a_duration_is_billed_in_fractional_seconds() {
        let per_second = UnitPrice::new(0.01).unwrap();

        let amount = per_second * Quantity::Duration(std::time::Duration::from_millis(2_500));

        assert!((amount.get() - 0.025).abs() < 1e-12);
    }

    #[cfg(feature = "serde")]
    #[rstest]
    #[case::number(serde_json::json!(1.5e-6), Some(1.5e-6))]
    #[case::integer(serde_json::json!(2), Some(2.0))]
    #[case::numeric_string(serde_json::json!(" 0.000002 "), Some(2e-6))]
    #[case::negative(serde_json::json!(-1), None)]
    #[case::word(serde_json::json!("free"), None)]
    #[case::boolean(serde_json::json!(true), None)]
    fn unit_price_reads_numbers_and_numeric_strings(
        #[case] written: serde_json::Value,
        #[case] expected: Option<f64>,
    ) {
        use serde::Deserialize;

        assert_eq!(
            UnitPrice::deserialize(&written).ok().map(UnitPrice::get),
            expected
        );
    }
}
