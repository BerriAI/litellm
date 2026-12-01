//! A deployment registered into the published table by model-catalog's `register_deployment`, each write made through
//! Python's `register_model`

use indexmap::IndexMap;
use litellm_model_catalog::{DeploymentFields, DeploymentTable};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::published::{Field, Published, dict, fields};
use super::{NativeModelCostMap, host};

impl<'py> DeploymentTable<Field<'py>> for Published<'_, 'py> {
    fn register_under_id(
        &mut self,
        id: &str,
        fields: IndexMap<String, Field<'py>>,
        model: &str,
        custom_llm_provider: Option<&str>,
    ) -> PyResult<()> {
        let rows = PyDict::new(self.py());
        rows.set_item(id, dict(self.py(), fields)?)?;
        host::register_model(&rows, Some(model), custom_llm_provider, false)?;
        self.republished()
    }

    fn register_shared(
        &mut self,
        shared: Vec<(String, IndexMap<String, Field<'py>>)>,
    ) -> PyResult<()> {
        let rows = PyDict::new(self.py());
        for (key, fields) in shared {
            rows.set_item(key, dict(self.py(), fields)?)?;
        }
        host::register_model(&rows, None, None, true)?;
        self.republished()
    }
}

/// Registers the deployment `model_info` and `litellm_params` describe under `id` into the published table
pub(super) fn register_deployment<'py>(
    map: &NativeModelCostMap,
    py: Python<'py>,
    id: Option<&str>,
    model_info: &Bound<'py, PyDict>,
    litellm_params: &Bound<'py, PyDict>,
) -> PyResult<()> {
    let mut table = Published::new(map, host::published(py)?);
    let model_info = fields(model_info.as_mapping())?;
    let litellm_params = fields(litellm_params.as_mapping())?;
    litellm_model_catalog::register_deployment(
        &mut table,
        DeploymentFields {
            id,
            model_info: &model_info,
            litellm_params: &litellm_params,
        },
    )
}
