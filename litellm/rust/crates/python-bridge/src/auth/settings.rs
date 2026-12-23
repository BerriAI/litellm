use litellm_config::{GeneralSettings, JwtAuthSettings, RolePermissions, UserIdAffix};
use litellm_gateway_auth_core::{
    HostFacts, MasterKey, Settings, identity::user_id::canonical_user_id,
};
use litellm_host_python::from_py;
use pyo3::{
    prelude::*,
    types::{PyDict, PySet, PyString},
};

/// `general_settings.get(key)`. The proxy's settings are a dict or its `SettingsStore` mapping.
fn get<'py>(general: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let value = general.call_method1("get", (key,))?;
    Ok((!value.is_none()).then_some(value))
}

/// `general_settings.role_permissions`: `RoleBasedPermissions` models or the dicts the config holds.
fn role_permissions(general: &Bound<'_, PyAny>) -> PyResult<Option<Box<[RolePermissions]>>> {
    let Some(value) = get(general, "role_permissions")? else {
        return Ok(None);
    };
    let py = general.py();
    value
        .try_iter()?
        .map(|item| {
            let item = item?;
            match item.hasattr("model_dump")? {
                true => {
                    let kwargs = PyDict::new(py);
                    kwargs.set_item("mode", "json")?;
                    from_py(&item.call_method("model_dump", (), Some(&kwargs))?)
                }
                false => from_py(&item),
            }
        })
        .collect::<PyResult<Vec<_>>>()
        .map(|permissions| Some(permissions.into()))
}

/// `model_dump` spells every unset field as null, and the core refuses a null trust domain. Python has already refused
/// one the operator wrote, so any null left here is an issuer that never set the key.
fn omit_unset_trust_domains(dumped: &Bound<'_, PyAny>) -> PyResult<()> {
    let Some(issuers) = get(dumped, "issuers")? else {
        return Ok(());
    };
    issuers.try_iter()?.try_for_each(|issuer| {
        let issuer = issuer?;
        if get(&issuer, "spiffe_trust_domain")?.is_none() {
            issuer.call_method1("pop", ("spiffe_trust_domain", issuer.py().None()))?;
        }
        Ok(())
    })
}

/// The validated `LiteLLM_JWTAuth`. `custom_validate` is a callable only Python can run, so the
/// core only learns that one is set.
pub(crate) fn jwt_auth(litellm_jwtauth: &Bound<'_, PyAny>) -> PyResult<JwtAuthSettings> {
    let py = litellm_jwtauth.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("mode", "json")?;
    kwargs.set_item(
        "exclude",
        PySet::new(py, [PyString::new(py, "custom_validate")])?,
    )?;
    let dumped = litellm_jwtauth.call_method("model_dump", (), Some(&kwargs))?;
    omit_unset_trust_domains(&dumped)?;
    let custom_validate = litellm_jwtauth.getattr("custom_validate")?;
    Ok(JwtAuthSettings {
        custom_validate: (!custom_validate.is_none())
            .then(|| custom_validate.repr().map(|r| r.to_string()))
            .transpose()?,
        ..from_py(&dumped)?
    })
}

/// The `general_settings` keys the auth core reads.
const AUTH_KEYS: [&str; 7] = [
    "enable_jwt_auth",
    "enable_oauth2_auth",
    "enable_oauth2_proxy_auth",
    "allow_user_auth",
    "enforce_rbac",
    "public_routes",
    "strip_user_id_affixes",
];

/// Reads the live `general_settings` through `GeneralSettings`'s own serde rules, the ones the
/// gateway's YAML load uses, so both hosts hand the core the same settings. A value that does not
/// convert at all, such as a Python object, is left out, so it reads as the field's default.
fn general_settings(
    general: &Bound<'_, PyAny>,
    litellm_jwtauth: Option<&Bound<'_, PyAny>>,
) -> PyResult<GeneralSettings> {
    let py = general.py();
    let selected = PyDict::new(py);
    for key in AUTH_KEYS {
        let Some(value) = get(general, key)? else {
            continue;
        };
        let alone = PyDict::new(py);
        alone.set_item(key, &value)?;
        if from_py::<GeneralSettings>(alone.as_any()).is_ok() {
            selected.set_item(key, value)?;
        }
    }
    Ok(GeneralSettings {
        role_permissions: role_permissions(general)?,
        litellm_jwtauth: litellm_jwtauth.map(jwt_auth).transpose()?,
        ..from_py(selected.as_any())?
    })
}

#[pyclass(
    frozen,
    name = "RustAuthSettings",
    module = "litellm.rust_bridge._rust"
)]
pub(crate) struct AuthSettings(pub(crate) Settings);

/// The host facts Python passes in, read from a frozen dataclass (`core.HostFacts`). `route_groups`
/// is the one [`HostFacts`] field it leaves out, since the bridge reads `LiteLLMRoutes` itself.
#[derive(FromPyObject)]
struct Facts {
    #[pyo3(attribute)]
    master_key: Option<String>,
    #[pyo3(attribute)]
    premium: bool,
    #[pyo3(attribute)]
    has_db: bool,
    #[pyo3(attribute)]
    db_configured: bool,
    #[pyo3(attribute)]
    ui_login: bool,
    #[pyo3(attribute)]
    proxy_budget: bool,
    #[pyo3(attribute)]
    metrics_require_auth: bool,
}

#[pymethods]
impl AuthSettings {
    #[new]
    fn new(
        general_settings: &Bound<'_, PyAny>,
        litellm_jwtauth: Option<&Bound<'_, PyAny>>,
        facts: Facts,
    ) -> PyResult<Self> {
        let general = self::general_settings(general_settings, litellm_jwtauth)?;
        let route_groups = super::route_groups::route_groups(general_settings.py())?;
        let facts = HostFacts {
            master_key: facts.master_key.map(MasterKey::new),
            premium: facts.premium,
            has_db: facts.has_db,
            db_configured: facts.db_configured,
            ui_login: facts.ui_login,
            proxy_budget: facts.proxy_budget,
            metrics_require_auth: facts.metrics_require_auth,
            route_groups,
        };
        Ok(Self(Settings::new(&general, facts, &|name| {
            std::env::var(name).ok()
        })))
    }

    #[getter]
    fn jwt_leeway_seconds(&self) -> u64 {
        self.0.jwt.leeway_seconds
    }
}

/// `general_settings.strip_user_id_affixes`, read once per config load.
#[pyclass(
    frozen,
    name = "RustUserIdAffixes",
    module = "litellm.rust_bridge._rust"
)]
pub(crate) struct UserIdAffixes(pub(crate) Box<[UserIdAffix]>);

#[pymethods]
impl UserIdAffixes {
    #[new]
    fn new(rules: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(from_py(rules)?))
    }

    /// `user_id` without the first affix it carries.
    fn canonical(&self, user_id: String) -> String {
        canonical_user_id(&self.0, user_id)
    }
}
