//! A deployment's shared backend rows over the published table, written and taken back through model-catalog's
//! placement rule

use std::collections::HashSet;

use indexmap::IndexMap;
use litellm_model_catalog::{Backend, Entry, FieldValue, PlacementSource, SHARED_ONLY_WHEN_TRUE};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyMapping, PyString};

use super::{NativeModelCostMap, host};

#[derive(Clone)]
struct Field<'py>(Bound<'py, PyAny>);

impl FieldValue for Field<'_> {
    fn is_true(&self) -> bool {
        self.0.cast::<PyBool>().is_ok_and(|flag| flag.is_true())
    }

    fn text(&self) -> Option<String> {
        self.0
            .cast::<PyString>()
            .ok()
            .map(|text| text.to_string_lossy().into_owned())
    }
}

struct Published<'a, 'py> {
    py: Python<'py>,
    map: &'a NativeModelCostMap,
    /// Read only when the deployment declares no provider, the one case placement asks
    providers: Option<HashSet<String>>,
}

impl<'py> PlacementSource<Field<'py>> for Published<'_, 'py> {
    type Error = PyErr;

    fn is_provider(&self, name: &str) -> PyResult<bool> {
        Ok(self
            .providers
            .as_ref()
            .is_some_and(|providers| providers.contains(name)))
    }

    fn provider_cost_key(&self, model: &str, provider: &str) -> PyResult<Option<String>> {
        host::provider_cost_key(self.py, model, provider)
    }

    fn catalog_field(&self, key: &str, field: &str) -> PyResult<Option<Option<Field<'py>>>> {
        let Some(row) = self.map.registered_row(self.py, key)? else {
            return Ok(None);
        };
        Ok(Some(
            row.get_item(field)?
                .filter(|value| !value.is_none())
                .map(Field),
        ))
    }

    fn registration_key(&self, key: &str) -> PyResult<String> {
        host::registration_key(self.py, key)
    }

    fn published_sets_true(&self, row_key: &str, field: &str) -> PyResult<bool> {
        let Some(row) = host::published(self.py)?.get_item(row_key)? else {
            return Ok(false);
        };
        let Ok(row) = row.cast::<PyDict>() else {
            return Ok(false);
        };
        Ok(row
            .get_item(field)?
            .is_some_and(|value| Field(value).is_true()))
    }

    fn registered_mode(
        &self,
        key: &str,
        provider: Option<&Field<'py>>,
    ) -> PyResult<Option<Field<'py>>> {
        let provider = match provider {
            Some(provider) => provider.0.clone(),
            None => PyString::new(self.py, "").into_any(),
        };
        Ok(host::registration_mode(self.py, key, &provider)?.map(Field))
    }
}

impl<'a, 'py> Published<'a, 'py> {
    fn new(map: &'a NativeModelCostMap, py: Python<'py>, reads_providers: bool) -> PyResult<Self> {
        let providers = match reads_providers {
            true => Some(host::known_names(py)?.providers),
            false => None,
        };
        Ok(Self { py, map, providers })
    }
}

fn fields<'py>(mapping: &Bound<'py, PyMapping>) -> PyResult<IndexMap<String, Field<'py>>> {
    Ok(mapping
        .items()?
        .iter()
        .filter_map(|item| {
            let (field, value): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item.extract().ok()?;
            Some((field.cast::<PyString>().ok()?.to_string(), Field(value)))
        })
        .collect())
}

/// `entry[section]` when it is a mapping, the way `_entry_section` reads a router entry
fn section<'py>(
    entry: &Bound<'py, PyAny>,
    section: &str,
) -> PyResult<Option<Bound<'py, PyMapping>>> {
    let value = entry.call_method1("get", (section,))?;
    Ok(value.cast_into::<PyMapping>().ok())
}

/// A router entry as withdrawal reads it: its backend and only the flags a shared row takes back
fn entry<'py>(entry: &Bound<'py, PyAny>) -> PyResult<Entry<Field<'py>>> {
    let text = |params: &Bound<'py, PyMapping>, key: &str| -> Option<String> {
        params
            .get_item(key)
            .ok()
            .and_then(|value| value.cast::<PyString>().ok().map(|text| text.to_string()))
    };
    let backend = section(entry, "litellm_params")?.and_then(|params| {
        Some(Backend {
            model: text(&params, "model")?,
            custom_llm_provider: text(&params, "custom_llm_provider"),
        })
    });
    let model_info = match section(entry, "model_info")? {
        Some(model_info) => SHARED_ONLY_WHEN_TRUE
            .into_iter()
            .filter_map(|flag| Some((flag.to_owned(), Field(model_info.get_item(flag).ok()?))))
            .collect(),
        None => IndexMap::new(),
    };
    Ok(Entry {
        backend,
        model_info,
    })
}

pub(super) fn distinct_withdrawals<'py>(
    py: Python<'py>,
    written: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'py, PyAny>> = written.try_iter()?.collect::<PyResult<_>>()?;
    let read = items.iter().map(entry).collect::<PyResult<Vec<_>>>()?;
    PyList::new(
        py,
        litellm_model_catalog::distinct_withdrawals(&read)
            .into_iter()
            .map(|index| &items[index]),
    )
}

pub(super) fn withdrawal<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    removed: &Bound<'py, PyAny>,
    replacement: Option<&Bound<'py, PyAny>>,
    served: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let removed = entry(removed)?;
    let reads_providers = removed
        .backend
        .as_ref()
        .is_some_and(|backend| backend.custom_llm_provider.is_none());
    let source = Published::new(map, py, reads_providers)?;
    let replacement = replacement.map(entry).transpose()?;
    let served = || served.try_iter()?.map(|item| entry(&item?)).collect();
    let restored =
        litellm_model_catalog::withdrawal(&removed, replacement.as_ref(), served, &source)?;
    let written = PyDict::new(py);
    for (key, fields) in restored {
        written.set_item(key, fields)?;
    }
    Ok(written)
}

pub(super) fn shared_registrations<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    model: &str,
    custom_llm_provider: Option<&str>,
    registered: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let source = Published::new(map, py, custom_llm_provider.is_none())?;
    let fields = fields(registered.as_mapping())?;
    let placed =
        litellm_model_catalog::shared_registrations(model, custom_llm_provider, &fields, &source)?;
    let written = PyDict::new(py);
    for (key, fields) in placed {
        let row = PyDict::new(py);
        for (field, value) in fields {
            row.set_item(field, value.0)?;
        }
        written.set_item(key, row)?;
    }
    Ok(written)
}
