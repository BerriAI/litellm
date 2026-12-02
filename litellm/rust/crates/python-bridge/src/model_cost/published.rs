//! The published `litellm.model_cost` as model-catalog's `CatalogSource`, with Python's own values as its values,
//! which the catalog lookup reads and `ModelInfoBase` is rendered from

use indexmap::IndexMap;
use litellm_model_catalog::{CatalogSource, FieldValue, HostValue, InferredProvider, NewValue};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyMapping, PyString};

use super::{ModelCostMap, host};

/// A value Python holds in a row, passed through untouched
#[derive(Clone)]
pub(super) struct Field<'py>(pub(super) Bound<'py, PyAny>);

impl FieldValue for Field<'_> {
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
}

/// A Python mapping's items under text keys, `None` when `value` is no mapping. A key that is not text names no field
/// the lookup reads, so it is left out
fn mapping<'py>(value: Bound<'py, PyAny>) -> Option<IndexMap<String, Field<'py>>> {
    let items = value.cast::<PyMapping>().ok()?.items().ok()?;
    Some(
        items
            .iter()
            .filter_map(|item| {
                let (field, value): (Bound<'py, PyAny>, Bound<'py, PyAny>) = item.extract().ok()?;
                Some((
                    field.cast_into::<PyString>().ok()?.to_string(),
                    Field(value),
                ))
            })
            .collect(),
    )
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
    map: &'a ModelCostMap,
    rows: Bound<'py, PyDict>,
}

impl<'a, 'py> Published<'a, 'py> {
    pub(super) fn new(map: &'a ModelCostMap, rows: Bound<'py, PyDict>) -> Self {
        Self {
            py: rows.py(),
            map,
            rows,
        }
    }
}

impl<'py> CatalogSource<Field<'py>> for Published<'_, 'py> {
    type Error = PyErr;
    type Row = IndexMap<String, Field<'py>>;

    fn find_key(&self, name: &str) -> PyResult<Option<String>> {
        if self.rows.contains(name)? {
            return Ok(Some(name.to_owned()));
        }
        Ok(self.map.index_over(&self.rows).find_key(name))
    }

    fn row(&self, key: &str) -> PyResult<Option<IndexMap<String, Field<'py>>>> {
        Ok(self.rows.get_item(key)?.and_then(mapping))
    }

    fn capability_fields(&self, name: &str) -> PyResult<Option<IndexMap<String, Field<'py>>>> {
        Ok(host::capability_fields(self.py, name)?.and_then(mapping))
    }

    fn filling_fields(
        &self,
        key: &str,
        provider: &str,
    ) -> PyResult<Option<IndexMap<String, Field<'py>>>> {
        Ok(host::filling_fields(self.py, key, provider)?.and_then(mapping))
    }

    fn inferred_provider(&self, model: &str) -> PyResult<Option<InferredProvider>> {
        host::inferred_provider(self.py, model)
    }

    fn renamed_model(&self, model: &str, provider: Option<&str>) -> PyResult<Option<String>> {
        host::renamed_model(self.py, model, provider).map(Some)
    }
}

impl<'py> NewValue<Field<'py>> for Published<'_, 'py> {
    fn none(&self) -> Field<'py> {
        Field(self.py.None().into_bound(self.py))
    }

    fn text(&self, text: &str) -> Field<'py> {
        Field(PyString::new(self.py, text).into_any())
    }

    fn int(&self, number: i64) -> Field<'py> {
        Field(PyInt::new(self.py, number).into_any())
    }

    fn bool(&self, flag: bool) -> Field<'py> {
        Field(PyBool::new(self.py, flag).to_owned().into_any())
    }
}
