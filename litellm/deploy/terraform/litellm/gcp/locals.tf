# Gateway path prefixes — mirrored verbatim from litellm/runtime/gateway/routes/allowlist.py
# and litellm/deploy/helm/litellm/templates/ingress.yaml. URL maps use the "path matcher"
# rule with `paths` lists; up to 10 path globs per rule, up to 50 rules
# per matcher. Easily fits the gateway list in one rule per chunk-of-10.
locals {
  # Every resource the stack creates is named `${tenant}-litellm-${env}`
  # (or that with a per-resource suffix). Computed once here so the rest of
  # the stack can reference local.name.
  name = "${var.tenant}-litellm-${var.env}"

  # Mirrors the AWS stack's local.tags: the module stamps its own
  # `litellm-stack` / `managed-by` labels onto every label-supporting
  # resource (Cloud Run, Cloud SQL, Memorystore, Secret Manager, GCS) and
  # merges var.labels on top. GCP label keys/values are lower-kebab/snake
  # only, so the key is `litellm-stack`, not AWS's `litellm:stack`.
  labels = merge(
    {
      "litellm-stack" = local.name
      "managed-by"    = "terraform"
    },
    var.labels,
  )

  create_network = var.network_id == ""
  network_id     = local.create_network ? google_compute_network.this[0].id : var.network_id

  gateway_path_prefixes = [
    "/v1/chat/*", "/chat/*",
    "/v1/completions*", "/completions*",
    "/v1/embeddings*", "/embeddings*",
    "/v1/moderations*", "/moderations*",
    "/v1/audio/*", "/audio/*",
    "/v1/images/*", "/images/*",
    "/v1/files*", "/files*",
    "/v1/batches*", "/batches*",
    "/v1/fine_tuning/*", "/fine_tuning/*",
    "/v1/fine-tuning/*", "/fine-tuning/*",
    "/v1/responses*", "/responses*",
    "/v1/vector_stores*", "/vector_stores*",
    "/v1/indexes*",
    "/v1/models*", "/models*",
    "/openai/*", "/engines/*",
    "/v1/messages*", "/messages*",
    "/v1/skills/*", "/v1/a2a/*", "/api/event_logging*",
    "/v1/rerank*", "/v2/rerank*", "/rerank*",
    "/v1/ocr*", "/ocr*",
    "/v1/rag/*", "/rag/*",
    "/v1/video/*", "/v1/videos/*", "/video/*", "/videos/*",
    "/v1/search*", "/search*",
    "/v1/containers/*", "/containers/*",
    "/v1/evals/*",
    "/v1/memory/*",
    "/queue/chat/*",
    "/v1beta/*",
    "/interactions/*",
    "/anthropic/*", "/azure/*", "/azure_ai/*", "/azure_speech/*", "/aws/*", "/bedrock/*", "/comprehendmedical*", "/transcribe*",
    "/cohere/*", "/gemini/*", "/google/*",
    "/vertex_ai/*", "/vertex-ai/*",
    "/assemblyai/*", "/eu.assemblyai/*",
    "/langfuse/*", "/vllm/*",
    "/mistral/*", "/groq/*", "/voyage/*", "/cursor/*", "/milvus/*", "/gnani/*",
    "/openai_passthrough/*",
    "/toolset/*",
    "/v1/realtime*", "/realtime*",
    "/health*", "/metrics", "/test*",
    "/v1/interactions", "/v1/interactions/*",
    # The backend answers 404 for every gateway route, so each prefix in
    # litellm/runtime/gateway/routes/allowlist.py needs a rule here
    # (tests/unit/gateway/routes/test_allowlist.py checks it).
    "/v1/skills", "/a2a/*",
    "/v1/decisions", "/v1/decisions/*", "/decisions", "/decisions/*",
    "/v1/systemone", "/v1/systemone/*", "/systemone", "/systemone/*", "/eu_jev/v1/systemone", "/debug/memory/summary",
    "/v1/extraction", "/v1/extraction/*", "/extraction", "/extraction/*",
    "/v1/video", "/v1/videos", "/videos",
    "/v1/containers", "/containers",
    "/v1/evals", "/v1/memory", "/interactions",
    "/v1/live/sessions", "/v1/live/sessions/*", "/live/sessions", "/live/sessions/*",
    "/gigachat/*", "/deepgram/*", "/fal_ai/*", "/openrouter/*", "/nvidia_nim/*", "/tinyfish/*", "/watsonx/*",
  ]

  ui_path_prefixes = [
    "/",
    "/favicon.ico",
    "/litellm-asset-prefix/*",
    "/_next/*",
    "/assets/*",
    "/ui",
    "/ui/*",
  ]

  proxy_config = merge(var.proxy_config, var.turn_off_message_logging ? {
    litellm_settings = merge(try(var.proxy_config.litellm_settings, null), { turn_off_message_logging = true })
  } : {})
  proxy_config_enabled = var.create_runtime && length(keys(local.proxy_config)) > 0
  proxy_config_yaml    = local.proxy_config_enabled ? yamlencode(local.proxy_config) : ""

  proxy_config_mount_path = "/etc/litellm"
  proxy_config_file_name  = "config.yaml"
  proxy_config_volume     = "proxy-config"

  proxy_config_env = local.proxy_config_enabled ? [
    { name = "CONFIG_FILE_PATH", value = "${local.proxy_config_mount_path}/${local.proxy_config_file_name}" },
    # Forces a new Cloud Run revision when the YAML changes; gcsfuse only
    # surfaces the new object on container restart, so without this an
    # updated proxy_config would sit in the bucket unread.
    { name = "PROXY_CONFIG_HASH", value = md5(local.proxy_config_yaml) },
  ] : []

  image = var.image != "" ? var.image : "${var.image_registry}/litellm:${var.image_tag}"
}
