//! TXT lookups for organization e-mail domain verification (§8.21.5).

use std::time::Duration;

use hickory_resolver::TokioResolver;
use hickory_resolver::proto::rr::RData;
use litellm_ports::identity::{DnsTxtResolver, IdpError};

use crate::error::HttpError;

/// The longest a lookup may take, whatever the resolver does underneath.
const LOOKUP_TIMEOUT: Duration = Duration::from_secs(5);

/// A DNS resolver for TXT records built from the system configuration.
pub struct TxtResolver {
    inner: TokioResolver,
}

impl TxtResolver {
    pub fn system() -> Result<TxtResolver, HttpError> {
        let mut builder =
            TokioResolver::builder_tokio().map_err(|e| HttpError::Build(e.to_string()))?;
        let opts = builder.options_mut();
        opts.timeout = LOOKUP_TIMEOUT;
        opts.attempts = 1;
        opts.cache_size = 0;
        Ok(TxtResolver {
            inner: builder
                .build()
                .map_err(|e| HttpError::Build(e.to_string()))?,
        })
    }
}

impl DnsTxtResolver for TxtResolver {
    /// Looks `name` up as an absolute name, so no search domain is appended. NXDOMAIN and an
    /// answer without TXT records are `Ok` and empty. Answers are not DNSSEC validated.
    async fn txt(&self, name: &str) -> Result<Vec<String>, IdpError> {
        let absolute = if name.ends_with('.') {
            name.to_owned()
        } else {
            format!("{name}.")
        };
        let lookup = tokio::time::timeout(LOOKUP_TIMEOUT, self.inner.txt_lookup(absolute))
            .await
            .map_err(|_| {
                tracing::warn!(event = "dns_txt_timeout", name);
                IdpError::Unavailable
            })?;
        match lookup {
            Ok(found) => Ok(found
                .answers()
                .iter()
                .filter_map(|record| match &record.data {
                    RData::TXT(txt) => Some(
                        txt.txt_data
                            .iter()
                            .map(|chunk| String::from_utf8_lossy(chunk))
                            .collect::<String>(),
                    ),
                    _ => None,
                })
                .collect()),
            Err(e) if e.is_nx_domain() || e.is_no_records_found() => Ok(Vec::new()),
            Err(e) => {
                tracing::warn!(event = "dns_txt_failed", name, error = %e);
                Err(IdpError::Unavailable)
            }
        }
    }
}
