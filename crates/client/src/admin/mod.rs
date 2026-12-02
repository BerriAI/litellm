pub mod generated;
pub mod ops;

use futures_util::Stream;
use http::Method;
use serde_json::Value;

use crate::builder::Client;
use crate::error::ClientError;
use crate::page::{Page, paginate};
use crate::request::ResponseMeta;
use crate::write::WriteOptions;

/// The path prefixes of the management API and of the auth API. Nothing else is sent with a
/// management credential through this layer.
const ADMIN_PREFIXES: [&str; 2] = ["/admin/v1/", "/auth/v1/"];

/// The management API. Bodies and answers are JSON values, so the caller sees the gateway's
/// fields unchanged.
pub struct AdminClient<'a> {
    client: &'a Client,
}

impl Client {
    pub fn admin(&self) -> AdminClient<'_> {
        AdminClient { client: self }
    }
}

impl AdminClient<'_> {
    fn checked(path: &str) -> Result<(), ClientError> {
        let path_only = path.split(['?', '#']).next().unwrap_or(path);
        let allowed = ADMIN_PREFIXES
            .iter()
            .any(|prefix| path_only.starts_with(prefix))
            && !path_only.split('/').any(|segment| segment == "..");
        if allowed {
            Ok(())
        } else {
            Err(ClientError::InvalidPath(
                "management calls go to /admin/v1/ or /auth/v1/ only".into(),
            ))
        }
    }

    pub async fn get(&self, path: &str) -> Result<(Value, ResponseMeta), ClientError> {
        self.send(Method::GET, path, None, &WriteOptions::default())
            .await
    }

    pub async fn send(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
        opts: &WriteOptions,
    ) -> Result<(Value, ResponseMeta), ClientError> {
        Self::checked(path)?;
        self.client
            .request_json_with_meta(method, path, body, opts)
            .await
    }

    /// Every item of a list resource, following the cursors. `query` is added to each page request.
    pub fn list<'s>(
        &'s self,
        path: &'s str,
        query: &'s [(&'s str, &'s str)],
    ) -> impl Stream<Item = Result<Value, ClientError>> + 's {
        paginate(move |cursor: Option<String>| async move {
            Self::checked(path)?;
            let mut pairs = url::form_urlencoded::Serializer::new(String::new());
            pairs.extend_pairs(query);
            if let Some(cursor) = &cursor {
                pairs.append_pair("cursor", cursor);
            }
            let query_text = pairs.finish();
            let target = if query_text.is_empty() {
                path.to_owned()
            } else {
                format!("{path}?{query_text}")
            };
            let page: Page<Value> = self
                .client
                .request_json(
                    Method::GET,
                    &target,
                    None::<&Value>,
                    &WriteOptions::default(),
                )
                .await?;
            Ok(page)
        })
    }
}
