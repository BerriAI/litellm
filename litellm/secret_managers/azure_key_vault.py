"""Connects to Azure Key Vault. Requires `pip install azure-identity azure-keyvault-secrets`."""


def azure_key_vault_client(vault_uri: str | None) -> object:
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    if vault_uri is None:
        raise ValueError("Error when loading keys from Azure Key Vault: AZURE_KEY_VAULT_URI is not set.")
    return SecretClient(vault_url=vault_uri, credential=DefaultAzureCredential())
