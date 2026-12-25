# rules

- Shared across Bedrock's chat, Messages and audio-transcription adapters: Converse and InvokeModel paths, the invocation-metrics key and the Converse response body
- The Converse response is a partial projection. Unread blocks decode as `ConverseContentBlock::Other` so adapters can decline them
- `model_id.rs` holds how a Bedrock model id is spelled (routing prefixes, cross-region profiles, region paths, ARNs, throughput suffixes and the base model). Routing, pricing and the Bedrock routes all read these, so a rule that needs a catalog row, a price or a credential does not belong here. Each function is a port of a named Python helper and says which
- A region path is any `<letters-digits-dashes>/` segment (`is_bedrock_region`), where Python checks a fixed region list (`get_all_bedrock_regions`)
- `BedrockRegion` is that fixed list. The Mantle region prefix reads it, as Python's `split_mantle_region_prefix` does
- A model id that is only a cross-region geo word, such as `us`, is its own base model (`bedrock_base_model`), where Python's `get_bedrock_base_model` raises `IndexError`

# references

- https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
- https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html
- https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModelWithResponseStream.html
