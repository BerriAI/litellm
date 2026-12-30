# Provider plugins

[Browse the Provider Directory](https://docs.litellm.ai/docs/providers/plugins) to find packages, maintainers, tested versions, supported features and setup instructions. For bugs, contact the package maintainer.

These are community submissions. Verify the maintainer, inspect the source and dependencies, and pin a reviewed release in your deployment lockfile. Plugins run inside LiteLLM with access to prompts, credentials, and the network. Installing a package and enabling a provider are separate steps. LiteLLM never installs code from a listing

## Try a local provider

This example counts words in the last plain text message. It needs no external account. Save the two files below in an empty directory

`pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "local-wordcount"
version = "0.1.0"
dependencies = ["litellm"]

[project.entry-points."litellm.providers.v1"]
wordcount = "wordcount:handler"
```

`wordcount.py`

```python
from litellm import CustomLLM, ModelResponse


class WordCount(CustomLLM):
    def completion(self, model, messages, **kwargs):
        count = len(messages[-1]["content"].split())
        return ModelResponse(
            model=model,
            choices=[{"message": {"role": "assistant", "content": str(count)}}],
        )

    async def acompletion(self, **kwargs):
        return self.completion(**kwargs)


handler = WordCount()
```

Run `python -m pip install .` in the environment that runs LiteLLM. From another directory, run this SDK example. Both calls print `3`

```python
import asyncio
import litellm
from litellm.provider_plugins import register_provider_plugin

register_provider_plugin("wordcount", "local-wordcount")
params = dict(model="wordcount/local", messages=[{"role":"user","content":"one two three"}])
print(litellm.completion(**params).choices[0].message.content)
print(asyncio.run(litellm.acompletion(**params)).choices[0].message.content)
```

For the gateway, install the same package in the proxy image. Add the following to your local config and restart the proxy

```yaml
model_list:
  - model_name: demo
    litellm_params:
      model: wordcount/local
litellm_settings:
  custom_provider_map:
    - provider: wordcount
      custom_handler: plugin:local-wordcount
```

Send a chat request to the gateway

```sh
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","messages":[{"role":"user","content":"one two three"}]}'
```

## Publish your own provider

Choose a unique lowercase prefix starting with a letter, using letters, digits, underscores, or hyphens. The prefix must match the entry point name. The string after `plugin:` is the installed distribution name. You can distribute several prefixes in one package. Built-in names are reserved

Export a [CustomLLM](custom_llm.py) instance. Implement the operations you advertise. Chat uses `completion` and `acompletion`, with `streaming` and `astreaming` for streamed responses. The example only supports non-streaming chat. To serve `/v1/systemone` and `/v1/decisions`, override `decisions_config(model)` to return a [BaseDecisionsConfig](base_llm/decisions/transformation.py) for the models that answer decision questions, and `None` for the rest. The base config sends the SystemOne request to `<api_base>/v1/systemone` with a bearer key, so a provider with that API only sets `get_default_api_base` and `api_key_env`. Keep credential lookup, token refresh, and provider-specific behavior inside your package. Use the provider's authorized authentication flow and document any subscription requirements

Test against your supported LiteLLM versions, publish a versioned Python package, and [submit a directory entry](https://docs.litellm.ai/docs/providers/plugins#submit) by pull request. LiteLLM maintainers review your listing before publication. Update the same entry for new releases. Users can upgrade independently of LiteLLM. To disable the plugin, remove the registration or config entry and restart before uninstalling the package

## Add Model and spend tracking

Enable the package in the gateway's `custom_provider_map` and restart the gateway. In **Model Management → Add Model**, search for the plugin by name, choose its model, set the public name and enter the provider key if required. The dashboard sends the provider prefix and model together. Older plugins appear under their prefix and accept a model name typed by the operator

Plugin authors can define the optional `litellm_provider_metadata` attribute on the exported handler. For example, a package that includes a small PNG beside its Python module can use the following metadata

```python
import base64
from pathlib import Path

handler.litellm_provider_metadata = {
    "display_name": "Example Cloud",
    "logo": "data:image/png;base64," + base64.b64encode(
        Path(__file__).with_name("logo.png").read_bytes()
    ).decode("ascii"),
    "api_key_required": True,
    "models": {
        "chat": {
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000002,
        },
        "preview": None,
    },
}
```

Model IDs omit the provider prefix. The gateway adds it when registering rates in USD per token. A model with `None` appears in the picker without a plugin-supplied rate. Set custom pricing on deployments that need operator-defined rates. The inline PNG data URL must fit in 65,536 characters

Return the plugin's model ID and actual prompt, completion and total token counts in `ModelResponse.usage`. For streaming, include the provider's usage in the final `GenericStreamingChunk`. If the adapter wraps another SDK, construct a fresh response with the plugin identity and usage so the upstream model's billing metadata does not determine the charge

Use a virtual key with a budget to test the deployment. Compare its spend log with the input and output token counts multiplied by the two rates. Once recorded spend exceeds the budget, the gateway rejects the next request. A subscription's remaining quota and reset date are separate from this dollar budget
