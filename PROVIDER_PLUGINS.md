# Provider plugin marketplace

[Browse listings by upvotes](https://github.com/BerriAI/litellm/issues?q=is%3Aissue+in%3Atitle+%22Provider+plugin%22+sort%3Areactions-%2B1-desc) · [List a plugin](https://github.com/BerriAI/litellm/issues/new?template=provider_plugin.yml)

Each listing is a GitHub issue. Add a thumbs up or thumbs down to the issue to rate the plugin. To review it, leave a comment with the package and LiteLLM versions, the endpoint you used, and what worked or failed. Edit your comment as versions change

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

Export a [CustomLLM](litellm/llms/custom_llm.py) instance. Implement the operations you advertise. Chat uses `completion` and `acompletion`, with `streaming` and `astreaming` for streamed responses. The example only supports non-streaming chat. Keep credential lookup, token refresh, and provider-specific behavior inside your package. Use the provider's authorized authentication flow and document any subscription requirements

Test against your supported LiteLLM versions, publish a versioned Python package, and submit the listing above. Keep the title prefix, add the provider name, and update the same listing for new releases. Users can upgrade independently of LiteLLM. To disable the plugin, remove the registration or config entry and restart before uninstalling the package
