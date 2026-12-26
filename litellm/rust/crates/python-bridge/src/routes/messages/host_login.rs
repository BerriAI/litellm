//! Provider logins only Python implements, such as the Databricks SDK's, run on the blocking pool
//! by `host_login` in the Messages route's Python module.

use futures_util::future::BoxFuture;
use litellm_host_python::{PythonContext, attach_blocking};
use litellm_llms::base_llm::auth::{Headers, HostLogin, HostLogins, HostSession};
use pyo3::{prelude::*, types::IntoPyDict};

use super::{host::ROUTE_HOST_MODULE, workload_identity::provider_error};

pub(super) struct PythonHostLogins {
    context: PythonContext,
}

impl PythonHostLogins {
    pub(super) fn new(context: PythonContext) -> Self {
        Self { context }
    }
}

impl HostLogins for PythonHostLogins {
    fn log_in(
        &self,
        login: HostLogin,
        headers: Headers,
    ) -> BoxFuture<'static, Result<HostSession, litellm_auth::Error>> {
        let context = self.context.clone();
        Box::pin(async move {
            attach_blocking(context, move |py| {
                log_in(py, &login, headers).map_err(|error| provider_error(py, error))
            })
            .await
            .map_err(|error| Python::attach(|py| provider_error(py, error)))
            .and_then(|session| session)
        })
    }
}

fn log_in(py: Python<'_>, login: &HostLogin, headers: Headers) -> PyResult<HostSession> {
    let (api_base, headers): (String, Headers) = py
        .import(ROUTE_HOST_MODULE)?
        .getattr("host_login")?
        .call1((
            login.provider,
            login.model.as_str(),
            login.key.as_ref().map(|key| key.expose()),
            login.api_base.as_deref(),
            headers.into_py_dict(py)?,
        ))?
        .extract()?;
    Ok(HostSession { headers, api_base })
}

#[cfg(test)]
mod tests {
    use litellm_secret_value::SecretValue;
    use pyo3::types::PyDict;

    use super::*;

    const HOST: &std::ffi::CStr = c"
import sys, types
name = 'litellm.rust_bridge.host.routes.messages'
previous = sys.modules.get(name)
def host_login(provider, model, api_key, api_base, headers):
    return f'{provider}:{api_base}', [*headers.items(), ('Authorization', f'Bearer {api_key}')]
host = types.ModuleType(name)
host.host_login = host_login
parts = name.split('.')
for end in range(1, len(parts)):
    sys.modules.setdefault('.'.join(parts[:end]), types.ModuleType('.'.join(parts[:end])))
sys.modules[name] = host
";

    const RESTORE: &std::ffi::CStr = c"
if previous is None:
    sys.modules.pop(name, None)
else:
    sys.modules[name] = previous
";

    #[rstest::rstest]
    fn the_host_answers_with_the_base_and_every_header() {
        let _guard = super::super::workload_identity::HOST_MODULE
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Python::initialize();
        let session = Python::attach(|py| {
            let locals = PyDict::new(py);
            py.run(HOST, Some(&locals), Some(&locals)).unwrap();
            let session = log_in(
                py,
                &HostLogin {
                    provider: "databricks",
                    model: "m".into(),
                    key: Some(SecretValue::new("key")),
                    api_base: None,
                    unhosted: litellm_auth::Error::MissingApiBase {
                        provider: "Databricks",
                        guidance: "",
                    },
                },
                vec![("x-trace".into(), "1".into())],
            );
            py.run(RESTORE, Some(&locals), Some(&locals)).unwrap();
            session.unwrap()
        });
        assert_eq!(
            session,
            HostSession {
                headers: vec![
                    ("x-trace".into(), "1".into()),
                    ("Authorization".into(), "Bearer key".into()),
                ],
                api_base: "databricks:None".into(),
            }
        );
    }
}
