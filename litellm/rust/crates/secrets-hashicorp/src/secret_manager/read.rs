use super::*;

impl HashicorpVault {
    pub async fn async_read_secret(&self, secret_name: &str) -> Result<Option<SecretValue>, Error> {
        self.async_read_secret_with_context(secret_name, &HashicorpOperationContext::default())
            .await
    }

    pub async fn async_read_secret_with_context(
        &self,
        secret_name: &str,
        context: &HashicorpOperationContext,
    ) -> Result<Option<SecretValue>, Error> {
        let location: SecretLocation = self.secret_location_with_context(secret_name, context)?;
        self.read_field(location, data_key(context, &self.config.data_key), context)
            .await
    }

    pub async fn async_read_primary_secret_field(
        &self,
        primary_secret_name: &str,
        field: &str,
    ) -> Result<Option<SecretValue>, Error> {
        let context = HashicorpOperationContext::default();
        let location: SecretLocation =
            self.secret_location_with_context(primary_secret_name, &context)?;
        let cache_key = CacheKey {
            location: location.clone(),
            data_key: None,
        };
        let document: Option<SecretValue> = with_timeout(
            &context,
            self.cache.read(cache_key, self.read_document(&location)),
        )
        .await?;
        let Some(document) = document else {
            return Ok(None);
        };
        let data: HashMap<String, Value> =
            serde_json::from_str(document.expose()).unwrap_or_default();
        field_value(&data, field)
    }

    async fn read_field(
        &self,
        location: SecretLocation,
        data_key: String,
        context: &HashicorpOperationContext,
    ) -> Result<Option<SecretValue>, Error> {
        let cache_key = CacheKey {
            location: location.clone(),
            data_key: Some(data_key.clone()),
        };
        with_timeout(
            context,
            self.cache
                .read(cache_key, self.read_uncached(&location, &data_key)),
        )
        .await
    }

    pub(super) async fn read_uncached(
        &self,
        location: &SecretLocation,
        data_key: &str,
    ) -> Result<Option<SecretValue>, Error> {
        match self.read_data(location).await? {
            Some(data) => field_value(&data, data_key),
            None => Ok(None),
        }
    }

    async fn read_document(&self, location: &SecretLocation) -> Result<Option<SecretValue>, Error> {
        Ok(self
            .read_data(location)
            .await?
            .map(|data| SecretValue::new(Value::Object(data.into_iter().collect()).to_string())))
    }

    async fn read_data(
        &self,
        location: &SecretLocation,
    ) -> Result<Option<HashMap<String, Value>>, Error> {
        let client = self.client_for_location(location).await?;
        match kv2::read(client.as_ref(), &location.mount, &location.path).await {
            Ok(data) => Ok(Some(data)),
            Err(error) if api_status(&error) == Some(404) => Ok(None),
            Err(error) => Err(map_api_error(error, ErrorContext::Read)),
        }
    }
}

fn field_value(data: &HashMap<String, Value>, field: &str) -> Result<Option<SecretValue>, Error> {
    data.get(field)
        .map(|value| {
            value
                .as_str()
                .map(SecretValue::new)
                .ok_or(Error::NonStringValue)
        })
        .transpose()
}

impl BaseSecretManager for HashicorpVault {
    type Error = Error;
    type Context = HashicorpOperationContext;

    async fn async_read_secret(
        &self,
        name: &str,
        context: &Self::Context,
    ) -> Result<Option<SecretValue>, Error> {
        HashicorpVault::async_read_secret_with_context(self, name, context).await
    }
}
