use litellm_domain::money::{Money, MoneyError, Quantity, UnitPrice};
use rust_decimal::Decimal;

fn d(s: &str) -> Decimal {
    Decimal::from_str_exact(s).unwrap()
}

#[test]
fn unit_price_times_quantity_is_exact() {
    // claude-haiku-4-5 cache_creation_input_token_cost = 1.25E-6 (real catalog) x 9216
    let p = UnitPrice::new(d("0.00000125")).unwrap();
    assert_eq!(
        p.times(Quantity::from_u64(9216)).unwrap(),
        Money::new(d("0.01152"))
    );
}

#[test]
fn negative_prices_and_quantities_are_rejected() {
    assert_eq!(UnitPrice::new(d("-0.1")), Err(MoneyError::Negative));
    assert_eq!(Quantity::new(d("-1")), Err(MoneyError::Negative));
}

#[test]
fn money_overflow_is_an_error() {
    assert_eq!(
        Money::new(Decimal::MAX).checked_add(Money::new(Decimal::ONE)),
        Err(MoneyError::Overflow)
    );
    assert_eq!(
        Money::new(Decimal::MIN).checked_sub(Money::new(Decimal::ONE)),
        Err(MoneyError::Overflow)
    );
}

#[test]
fn money_add_sub_amount_and_sign() {
    let a = Money::new(d("1.5"));
    let b = Money::new(d("0.25"));
    assert_eq!(a.checked_add(b).unwrap().amount(), d("1.75"));
    assert_eq!(b.checked_sub(a).unwrap(), Money::new(d("-1.25")));
    assert!(b.checked_sub(a).unwrap().is_negative());
    assert!(!a.is_negative());
    assert!(!Money::ZERO.is_negative());
    assert_eq!(Money::ZERO.amount(), Decimal::ZERO);
    assert!(b < a);
}

#[test]
fn money_serializes_as_string_and_roundtrips() {
    let m = Money::new(d("0.01152"));
    let json = serde_json::to_string(&m).unwrap();
    assert_eq!(json, "\"0.01152\"");
    assert_eq!(serde_json::from_str::<Money>(&json).unwrap(), m);
}

#[test]
fn unit_price_per_unit_and_scaled() {
    let p = UnitPrice::new(d("0.000003")).unwrap();
    assert_eq!(p.per_unit(), d("0.000003"));
    assert_eq!(p.scaled(d("0.5")).unwrap().per_unit(), d("0.0000015"));
    assert_eq!(p.scaled(d("-1")), Err(MoneyError::Negative));
    assert_eq!(
        UnitPrice::new(Decimal::MAX).unwrap().scaled(d("2")),
        Err(MoneyError::Overflow)
    );
}

#[test]
fn unit_price_times_overflow_is_an_error() {
    let p = UnitPrice::new(Decimal::MAX).unwrap();
    assert_eq!(p.times(Quantity::from_u64(2)), Err(MoneyError::Overflow));
}

#[test]
fn quantity_accessors() {
    assert_eq!(Quantity::new(d("12.5")).unwrap().value(), d("12.5"));
    assert_eq!(
        Quantity::from_u64(u64::MAX).value(),
        Decimal::from(u64::MAX)
    );
    assert_eq!(Quantity::new(Decimal::ZERO).unwrap(), Quantity::from_u64(0));
}

#[test]
fn money_error_display() {
    assert_eq!(MoneyError::Negative.to_string(), "negative value");
    assert_eq!(MoneyError::Overflow.to_string(), "decimal overflow");
}
