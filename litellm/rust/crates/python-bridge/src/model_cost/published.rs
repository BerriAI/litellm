//! The published `litellm.model_cost` as model-catalog's `CatalogSource`, with Python's own values as its values,
//! which the catalog lookup, registration landing and deployment placement read

use std::cell::OnceCell;
use std::collections::HashSet;

use indexmap::IndexMap;
use litellm_model_catalog::{
    CatalogSource, FieldValue, HostValue, InferredProvider, PlacementSource, Refusal,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList, PyMapping, PyString, PyTuple};

use super::{NativeModelCostMap, host};

/// A value Python holds in a row or registration, passed through untouched
#[derive(Clone)]
pub(super) struct Field<'py>(pub(super) Bound<'py, PyAny>);

impl FieldValue for Field<'_> {
    fn is_true(&self) -> bool {
        self.as_bool() == Some(true)
    }

    fn text(&self) -> Option<String> {
        self.0
            .cast::<PyString>()
            .ok()
            .map(|text| text.to_string_lossy().into_owned())
    }
}

impl HostValue for Field<'_> {
    fn truthy(&self) -> bool {
        self.0.is_truthy().unwrap_or(false)
    }

    fn is_none(&self) -> bool {
        self.0.is_none()
    }

    fn as_bool(&self) -> Option<bool> {
        self.0.cast::<PyBool>().ok().map(|flag| flag.is_true())
    }

    fn as_map(&self) -> Option<IndexMap<String, Self>> {
        let mapping = self.0.cast::<PyMapping>().ok()?;
        let items = mapping.items().ok()?;
        items
            .iter()
            .map(|item| {
                let (field, value): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item.extract().ok()?;
                Some((
                    field.cast_into::<PyString>().ok()?.to_string(),
                    Field(value),
                ))
            })
            .collect()
    }

    fn as_maps(&self) -> Option<Vec<IndexMap<String, Self>>> {
        let items = match (self.0.cast::<PyList>(), self.0.cast::<PyTuple>()) {
            (Ok(list), _) => list.iter().collect::<Vec<_>>(),
            (_, Ok(tuple)) => tuple.iter().collect(),
            _ => return None,
        };
        items.into_iter().map(|item| Field(item).as_map()).collect()
    }
}

/// A Python mapping's items under text keys. A key that is not text names no field a rule reads, so it is left out
pub(super) fn fields<'py>(
    mapping: &Bound<'py, PyMapping>,
) -> PyResult<IndexMap<String, Field<'py>>> {
    Ok(mapping
        .items()?
        .iter()
        .filter_map(|item| {
            let (field, value): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item.extract().ok()?;
            Some((
                field.cast_into::<PyString>().ok()?.to_string(),
                Field(value),
            ))
        })
        .collect())
}

pub(super) fn dict<'py>(
    py: Python<'py>,
    fields: IndexMap<String, Field<'py>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (field, value) in fields {
        dict.set_item(field, value.0)?;
    }
    Ok(dict)
}

/// The published table and the index over it, read under the GIL on every query
pub(super) struct Published<'a, 'py> {
    py: Python<'py>,
    map: &'a NativeModelCostMap,
    rows: Bound<'py, PyDict>,
    providers: OnceCell<HashSet<String>>,
}

impl<'a, 'py> Published<'a, 'py> {
    pub(super) fn new(map: &'a NativeModelCostMap, rows: Bound<'py, PyDict>) -> Self {
        Self {
            py: rows.py(),
            map,
            rows,
            providers: OnceCell::new(),
        }
    }

    pub(super) fn py(&self) -> Python<'py> {
        self.py
    }

    /// Reads the published table again, after a `register_model` call that may have replaced it
    pub(super) fn republished(&mut self) -> PyResult<()> {
        self.rows = host::published(self.py)?;
        self.providers = OnceCell::new();
        Ok(())
    }
}

impl<'py> CatalogSource<Field<'py>> for Published<'_, 'py> {
    type Error = PyErr;

    fn find_key(&self, name: &str) -> PyResult<Option<String>> {
        if self.rows.contains(name)? {
            return Ok(Some(name.to_owned()));
        }
        Ok(self.map.index_over(&self.rows).find_key(name))
    }

    fn row(&self, key: &str) -> PyResult<Option<IndexMap<String, Field<'py>>>> {
        let Some(row) = self.rows.get_item(key)? else {
            return Ok(None);
        };
        Ok(Field(row).as_map())
    }

    fn capability_fields(&self, name: &str) -> PyResult<Option<IndexMap<String, Field<'py>>>> {
        Ok(host::capability_fields(self.py, name)?.and_then(|fields| Field(fields).as_map()))
    }

    fn filling_fields(&self, key: &str, provider: &str) -> PyResult<IndexMap<String, Field<'py>>> {
        Ok(host::filling_fields(self.py, key, provider)?
            .and_then(|fields| Field(fields).as_map())
            .unwrap_or_default())
    }

    fn is_provider(&self, name: &str) -> PyResult<bool> {
        if self.providers.get().is_none() {
            let _ = self.providers.set(host::known_names(self.py)?.providers);
        }
        Ok(self
            .providers
            .get()
            .is_some_and(|providers| providers.contains(name)))
    }

    fn provider_cost_key(&self, model: &str, provider: &str) -> PyResult<Option<String>> {
        host::provider_cost_key(self.py, model, provider)
    }

    fn inferred_provider(&self, model: &str) -> PyResult<Option<InferredProvider>> {
        Ok(
            host::inferred_provider(self.py, model)?.map(|(split_model, provider)| {
                InferredProvider {
                    split_model,
                    provider,
                }
            }),
        )
    }

    fn renamed_model(&self, model: &str, provider: Option<&str>) -> PyResult<Option<String>> {
        let renamed = host::azure_model(self.py, model)?;
        let named = renamed.as_deref().unwrap_or(model);
        if provider != Some("vertex_ai") {
            return Ok(renamed);
        }
        let vertex = host::vertex_models(self.py)?;
        let meta = format!("meta/{named}");
        let latest = format!("{named}@latest");
        Ok(match () {
            () if vertex.llama3.contains(&meta) => Some(meta),
            () if vertex.mistral.contains(&latest) || vertex.ai21.contains(&latest) => Some(latest),
            () => renamed,
        })
    }

    fn refused(&self, refusal: Refusal) -> PyErr {
        PyValueError::new_err(litellm_error::Report::new(&refusal).to_string())
    }

    fn text_of(&self, value: &Field<'py>) -> PyResult<String> {
        Ok(value.0.str()?.to_string())
    }

    fn new_none(&self) -> Field<'py> {
        Field(self.py.None().into_bound(self.py))
    }

    fn new_text(&self, text: &str) -> Field<'py> {
        Field(PyString::new(self.py, text).into_any())
    }

    fn new_bool(&self, flag: bool) -> Field<'py> {
        Field(PyBool::new(self.py, flag).to_owned().into_any())
    }

    fn new_int(&self, number: i64) -> Field<'py> {
        Field(PyInt::new(self.py, number).into_any())
    }

    fn new_map(&self, fields: IndexMap<String, Field<'py>>) -> Field<'py> {
        let dict = PyDict::new(self.py);
        let written: PyResult<()> = fields
            .into_iter()
            .try_for_each(|(field, value)| dict.set_item(field, value.0));
        written.expect("a dict takes text keys");
        Field(dict.into_any())
    }

    fn new_list(&self, items: Vec<Field<'py>>) -> Field<'py> {
        let list = PyList::new(self.py, items.into_iter().map(|item| item.0))
            .expect("a list takes any value");
        Field(list.into_any())
    }
}

impl<'py> PlacementSource<Field<'py>> for Published<'_, 'py> {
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
}
