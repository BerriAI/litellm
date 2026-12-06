//! Exact decimal money arithmetic; never uses floating point (spec §6.4).

use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum MoneyError {
    #[error("negative value")]
    Negative,
    #[error("decimal overflow")]
    Overflow,
}

/// A monetary amount; may be negative (e.g. credits, refunds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Money(Decimal);

impl Money {
    pub const ZERO: Money = Money(Decimal::ZERO);

    pub fn new(amount: Decimal) -> Money {
        Money(amount)
    }

    pub fn amount(&self) -> Decimal {
        self.0
    }

    pub fn checked_add(self, other: Money) -> Result<Money, MoneyError> {
        self.0
            .checked_add(other.0)
            .map(Money)
            .ok_or(MoneyError::Overflow)
    }

    pub fn checked_sub(self, other: Money) -> Result<Money, MoneyError> {
        self.0
            .checked_sub(other.0)
            .map(Money)
            .ok_or(MoneyError::Overflow)
    }

    pub fn is_negative(&self) -> bool {
        self.0.is_sign_negative() && !self.0.is_zero()
    }
}

/// A non-negative quantity of billable units (tokens, seconds, calls, ...).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "Decimal", into = "Decimal")]
pub struct Quantity(Decimal);

impl TryFrom<Decimal> for Quantity {
    type Error = MoneyError;

    fn try_from(value: Decimal) -> Result<Self, Self::Error> {
        Quantity::new(value)
    }
}

impl From<Quantity> for Decimal {
    fn from(value: Quantity) -> Decimal {
        value.0
    }
}

impl Quantity {
    pub fn new(value: Decimal) -> Result<Quantity, MoneyError> {
        if value.is_sign_negative() && !value.is_zero() {
            return Err(MoneyError::Negative);
        }
        Ok(Quantity(value))
    }

    pub fn from_u64(value: u64) -> Quantity {
        Quantity(Decimal::from(value))
    }

    pub fn value(&self) -> Decimal {
        self.0
    }
}

/// A non-negative price per unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "Decimal", into = "Decimal")]
pub struct UnitPrice(Decimal);

impl TryFrom<Decimal> for UnitPrice {
    type Error = MoneyError;

    fn try_from(value: Decimal) -> Result<Self, Self::Error> {
        UnitPrice::new(value)
    }
}

impl From<UnitPrice> for Decimal {
    fn from(value: UnitPrice) -> Decimal {
        value.0
    }
}

impl UnitPrice {
    /// The price a free service states for its unit (an explicit 0.0); a missing price is never
    /// read as this.
    pub const ZERO: UnitPrice = UnitPrice(Decimal::ZERO);

    pub fn new(per_unit: Decimal) -> Result<UnitPrice, MoneyError> {
        if per_unit.is_sign_negative() && !per_unit.is_zero() {
            return Err(MoneyError::Negative);
        }
        Ok(UnitPrice(per_unit))
    }

    pub fn per_unit(&self) -> Decimal {
        self.0
    }

    pub fn times(&self, q: Quantity) -> Result<Money, MoneyError> {
        self.0
            .checked_mul(q.0)
            .map(Money)
            .ok_or(MoneyError::Overflow)
    }

    pub fn scaled(&self, factor: Decimal) -> Result<UnitPrice, MoneyError> {
        let scaled = self.0.checked_mul(factor).ok_or(MoneyError::Overflow)?;
        UnitPrice::new(scaled)
    }
}
