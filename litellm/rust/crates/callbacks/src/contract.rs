#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use strum::VariantArray;

    use crate::{
        Activation, BY_REFERENCE, CallOutcome, DERIVED_ONLY, Field, FieldTier, Hook, HookValue,
        LifecycleKind, OptOutBy, Record, Surface,
    };

    const CONTRACT: &str = include_str!("../contract.json");

    fn name<T: serde::Serialize>(value: T) -> Value {
        serde_json::to_value(value).unwrap()
    }

    fn sorted_names<T: serde::Serialize>(values: impl Iterator<Item = T>) -> Vec<String> {
        let mut names: Vec<String> = values
            .map(|value| name(value).as_str().unwrap().to_owned())
            .collect();
        names.sort();
        names
    }

    fn rust_table() -> Value {
        json!({
            "hooks": Hook::VARIANTS.iter().map(|hook| json!({
                "name": name(hook),
                "bit": hook.bit(),
                "request_path": hook.request_path(),
                "subscribable": hook.subscribable(),
                "filter": hook.filter_kind().map(name),
                "writes": sorted_names(hook.writable_for(None).iter()),
                "outcomes": sorted_names(hook.outcomes_for(None).into_iter()),
                "events": hook.events().into_iter().map(|event| json!({
                    "name": name(event),
                    "writes": sorted_names(hook.writable_on(Some(event)).iter()),
                    "outcomes": sorted_names(hook.outcomes_on(Some(event)).iter()),
                })).collect::<Vec<_>>(),
            })).collect::<Vec<_>>(),
            "call_outcomes": CallOutcome::VARIANTS.iter().map(name).collect::<Vec<_>>(),
            "lifecycle_kinds": LifecycleKind::VARIANTS.iter().map(name).collect::<Vec<_>>(),
            "fields": Field::VARIANTS.iter().map(|field| json!({
                "name": name(field),
                "bit": field.bit(),
                "tier": name(field.tier()),
                "home": name(field.home()),
            })).collect::<Vec<_>>(),
            "surfaces": Surface::VARIANTS.iter().map(|surface| json!({
                "name": name(surface),
                "writable": surface.writable(),
                "fields": sorted_names(surface.fields().iter()),
            })).collect::<Vec<_>>(),
            "records": Record::VARIANTS.iter().map(|record| json!({
                "name": name(record),
                "writable": record.writable(),
                "fields": sorted_names(record.fields().iter()),
            })).collect::<Vec<_>>(),
            "hook_values": HookValue::VARIANTS.iter().map(|value| json!({
                "name": name(value),
                "hook": name(value.hook()),
                "writable": value.writable(),
                "fields": sorted_names(value.fields().iter()),
            })).collect::<Vec<_>>(),
            "tiers": FieldTier::VARIANTS.iter().map(|tier| json!({
                "name": name(tier),
                "rank": *tier as u8,
            })).collect::<Vec<_>>(),
            "derived_only": sorted_names(DERIVED_ONLY.iter()),
            "by_reference": sorted_names(BY_REFERENCE.iter()),
            "activations": Activation::VARIANTS.iter().map(name).collect::<Vec<_>>(),
            "opt_out_by": OptOutBy::VARIANTS.iter().map(name).collect::<Vec<_>>(),
        })
    }

    #[rstest::rstest]
    fn the_rust_enums_match_the_contract_python_also_checks() {
        let pinned: Value = serde_json::from_str(CONTRACT).unwrap();
        assert_eq!(rust_table(), pinned);
    }
}
