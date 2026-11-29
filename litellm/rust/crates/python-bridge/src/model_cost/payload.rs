//! A deployment's `model_info` payload over the published table, built by model-catalog's payload rule with Python
//! answering the helpers it calls

use indexmap::IndexMap;
use litellm_model_catalog::{BackendInfo, HostValue, PayloadSource, PayloadValue};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use super::published::{Field, Published, dict, fields};
use super::{NativeModelCostMap, host};

impl PayloadValue for Field<'_> {
    fn as_list(&self) -> Option<Vec<Self>> {
        let list = self.0.cast::<PyList>().ok()?;
        Some(list.iter().map(Field).collect())
    }
}

impl<'py> PayloadSource<Field<'py>> for Published<'_, 'py> {
    fn backend_model_info(
        &self,
        model: &str,
        provider: Option<&str>,
    ) -> PyResult<Option<BackendInfo<Field<'py>>>> {
        let Some((key, info, generalized)) = host::backend_model_info(self.py(), model, provider)?
        else {
            return Ok(None);
        };
        Ok(Some(BackendInfo {
            key,
            fields: Field(info).as_map().unwrap_or_default(),
            generalized,
        }))
    }

    fn unpriced_bedrock_arn(&self, model: &str) -> PyResult<bool> {
        host::unpriced_bedrock_arn(self.py(), model)
    }

    fn contains_bedrock_arn(&self, model: &str) -> PyResult<bool> {
        host::contains_bedrock_arn(self.py(), model)
    }

    fn declared_prices(&self, key: &str) -> PyResult<IndexMap<String, Field<'py>>> {
        Ok(Field(host::declared_prices(self.py(), key)?)
            .as_map()
            .unwrap_or_default())
    }

    fn profile_pricing(
        &self,
        profile_key: &str,
        overrides: &IndexMap<String, Field<'py>>,
    ) -> PyResult<IndexMap<String, Field<'py>>> {
        let overrides = dict(self.py(), overrides.clone())?;
        Ok(
            Field(host::profile_pricing(self.py(), profile_key, &overrides)?)
                .as_map()
                .unwrap_or_default(),
        )
    }

    fn attributes_ptu_cost(&self, model_info: &IndexMap<String, Field<'py>>) -> PyResult<bool> {
        host::attributes_ptu_cost(self.py(), &dict(self.py(), model_info.clone())?)
    }

    fn fields_replaced_by(&self, value: &IndexMap<String, Field<'py>>) -> PyResult<Vec<String>> {
        host::fields_replaced_by(self.py(), &dict(self.py(), value.clone())?)
    }
}

/// The `model_info` a deployment writes under its id, over the published table
pub(super) fn deployment_payload<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    model_info: &Bound<'py, PyDict>,
    litellm_params: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let source = Published::new(map, host::published(py)?);
    let payload = litellm_model_catalog::deployment_payload(
        &fields(model_info.as_mapping())?,
        &fields(litellm_params.as_mapping())?,
        &source,
    )?;
    dict(py, payload)
}

/// The model a deployment's prices are inherited from, over the published table
pub(super) fn backend_model<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    model_info: &Bound<'py, PyDict>,
    litellm_params: &Bound<'py, PyDict>,
) -> PyResult<String> {
    let source = Published::new(map, host::published(py)?);
    litellm_model_catalog::backend_model(
        &fields(model_info.as_mapping())?,
        &fields(litellm_params.as_mapping())?,
        &source,
    )
}
