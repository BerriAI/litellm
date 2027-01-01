variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "GCP region for VPC, Cloud SQL, Memorystore, Cloud Run, and the LB IP."
  type        = string
  default     = "us-central1"
}

variable "tenant" {
  description = "Tenant slug — used as the prefix for every GCP resource the stack creates. Combined with var.env to form `<tenant>-litellm-<env>` (e.g. `acme-litellm-stage`)."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,20}$", var.tenant))
    error_message = "tenant must be 1-21 chars, lower-kebab-case, starting with a letter."
  }
}

variable "env" {
  description = "Environment suffix appended to every resource name (e.g. `stage`, `prod`, `dev`)."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{0,8}$", var.env))
    error_message = "env must be 1-9 chars, lower-kebab-case, starting with a letter."
  }
}

variable "labels" {
  description = "Per-deployment labels applied to every label-supporting resource the module creates, on top of the module's own `litellm-stack` / `managed-by` labels. Mirrors the AWS stack's `tags` input."
  type        = map(string)
  default     = {}
}

# ---------- Tenant-supplied secrets ----------
#
# Both default to "" so the stack stays usable for trial / OSS deploys.
# Set via TF_VAR_litellm_master_key / TF_VAR_litellm_license to keep the
# values out of state files committed to a VCS.

variable "litellm_master_key" {
  description = <<-EOT
    Pre-existing LITELLM_MASTER_KEY (must begin with `sk-`). When set, this
    value is written to the master-key Secret Manager entry. When empty,
    the stack auto-generates a random `sk-…` key (preserving today's
    trial-deploy behavior).
  EOT
  type        = string
  default     = ""
  sensitive   = true
}

variable "litellm_master_key_secret_id" {
  description = "Resource ID of an existing Secret Manager secret (projects/PROJECT/secrets/NAME) whose latest version holds the LiteLLM master key."
  type        = string
  default     = null

  validation {
    condition     = var.litellm_master_key_secret_id == null || (can(regex("^projects/[^/]+/secrets/[^/]+$", var.litellm_master_key_secret_id)) && var.litellm_master_key == "")
    error_message = "Use a full Secret Manager secret ID for litellm_master_key_secret_id and leave litellm_master_key empty."
  }
}

variable "litellm_license" {
  description = <<-EOT
    LiteLLM enterprise license string. When set, the stack creates a
    `<tenant>-litellm-<env>-license` Secret Manager entry, grants the
    runtime SA accessor on it, and exposes its value to gateway + backend
    as `LITELLM_LICENSE`. Leave empty for OSS-only deploys.
  EOT
  type        = string
  default     = ""
  sensitive   = true
}

variable "ui_password" {
  description = <<-EOT
    UI admin password. When set, the stack creates a
    `<tenant>-litellm-<env>-ui-password` Secret Manager entry, grants the
    runtime SA accessor on it, and exposes its value to the backend as
    `UI_PASSWORD`. Pair with `backend_extra_env.UI_USERNAME` to set the
    matching username. Leave empty to skip — the proxy then falls back to
    the LITELLM_MASTER_KEY for UI login.
  EOT
  type        = string
  default     = ""
  sensitive   = true
}

# ---------- Deployment mode ----------

variable "create_runtime" {
  description = "Create Cloud Run, load balancer, VPC connector, runtime support resources, and the migration job. Set false for GKE or another external runtime."
  type        = bool
  default     = true
}

variable "runtime_service_account_email" {
  description = "Email of an existing service account for the gateway, backend, and migration job. The caller manages its project-level IAM grants."
  type        = string
  default     = null

  validation {
    condition     = var.runtime_service_account_email == null || can(regex("^[^@\\s]+@[^@\\s]+\\.gserviceaccount\\.com$", var.runtime_service_account_email))
    error_message = "runtime_service_account_email must be a Google service account email."
  }
}

variable "ui_service_account_email" {
  description = "Email of an existing service account for the Cloud Run UI. It should have no project roles and must be separate from the runtime service account."
  type        = string
  default     = null

  validation {
    condition = var.ui_service_account_email == null || (
      can(regex("^[^@\\s]+@[^@\\s]+\\.gserviceaccount\\.com$", var.ui_service_account_email)) &&
      var.ui_service_account_email != var.runtime_service_account_email
    )
    error_message = "ui_service_account_email must be a Google service account email distinct from runtime_service_account_email."
  }
}

variable "network_id" {
  description = "Existing VPC network resource ID (`projects/<host-project>/global/networks/<name>`). When set, no VPC or subnet is created. A VPC connector requires this network to be in the deployment project when create_runtime is true."
  type        = string
  default     = ""
}

variable "create_psa_connection" {
  description = "Create the Private Services Access range and connection for Cloud SQL and Memorystore. Set false when the existing network already has PSA configured."
  type        = bool
  default     = true
}

variable "redis_transit_encryption" {
  description = "Enable Memorystore transit encryption and inject Redis TLS settings into Cloud Run. Set false to use plaintext Redis."
  type        = bool
  default     = true
}

# ---------- Networking ----------

variable "subnet_cidr" {
  description = "Primary CIDR block for the LiteLLM subnet. Unused when network_id is set."
  type        = string
  default     = "10.40.0.0/16"
}

variable "vpc_connector_cidr" {
  description = "CIDR for the Serverless VPC Access connector. /28 required. Unused when create_runtime is false."
  type        = string
  default     = "10.41.0.0/28"
}

# ---------- Image ----------
#
# Cloud Run only pulls from Artifact Registry, [region.]gcr.io, or
# docker.io and rejects arbitrary registries (notably ghcr.io) at apply
# time. The image lives on GHCR upstream, so any real deploy must either
# set `image_registry` to an Artifact Registry remote repository pointed at
# ghcr.io (e.g. `us-central1-docker.pkg.dev/my-proj/litellm/berriai`) or
# set `image` to the full URI of a copy you mirrored yourself.

variable "image_registry" {
  description = <<-EOT
    Registry path prefix used to compose the LiteLLM image URI as
    `<image_registry>/litellm:<image_tag>`. The default (`ghcr.io/berriai`)
    only works on registries Cloud Run accepts: for GHCR-backed deploys,
    create an Artifact Registry remote repository pointed at
    `https://ghcr.io` and set this to that repo's path
    (e.g. `us-central1-docker.pkg.dev/<project>/<remote-repo>/berriai`).
    `image` bypasses this entirely when set.
  EOT
  type        = string
  default     = "ghcr.io/berriai"
}

variable "image_tag" {
  description = "Tag of the LiteLLM image when composed from `image_registry`. A published module version ships with this stamped to its own release tag, which matches the `v`-prefixed tag published to GHCR for the same LiteLLM release. Set it to pin a different LiteLLM release. When sourcing the module from a git ref of the monorepo it has no default and must be set. Tags older than the one a module version ships with have no component entrypoint and only run the monolithic proxy."
  type        = string
  default     = ""
  nullable    = false

  validation {
    condition     = !var.create_runtime || var.image_tag != "" || var.image != ""
    error_message = "image_tag is empty. Published module versions (registry.terraform.io/modules/BerriAI/litellm) ship with it stamped to their own release. A git ref of the monorepo has no published images of its own, so set image_tag to a published LiteLLM release tag or set image to a full URI."
  }
}

variable "image" {
  description = <<-EOT
    Full URI of the one LiteLLM image every Cloud Run service and the
    migrations Job run. Its entrypoint picks the process from the first
    argument (`gateway`, `backend`, `ui`, `migrations`, `metrics`,
    `collector`). Empty (default) composes from `image_registry` +
    `image_tag`. Public images or Artifact Registry only: Cloud Run won't
    authenticate against arbitrary private registries.
  EOT
  type        = string
  default     = ""
}

# ---------- Service sizing ----------

variable "gateway_cpu" {
  description = "Cloud Run CPU per gateway instance."
  type        = string
  default     = "1000m"
}

variable "gateway_memory" {
  description = "Cloud Run memory per gateway instance."
  type        = string
  default     = "4Gi"
}

variable "gateway_num_workers" {
  description = "uvicorn worker processes per gateway instance (passed as --workers). Size relative to gateway_cpu — uvicorn recommends ~(2 × vCPU) + 1 for CPU-bound work. Mirrors the AWS stack's gateway_num_workers."
  type        = number
  default     = 1

  validation {
    condition     = var.gateway_num_workers >= 1
    error_message = "gateway_num_workers must be >= 1."
  }
}

variable "gateway_connection_pool_enabled" {
  description = <<-EOT
    Run an in-container PgBouncer (transaction mode, loopback) in each gateway
    instance, shared by every uvicorn worker. Without it each of the
    `gateway_num_workers` workers opens its own Prisma pool straight to
    Cloud SQL, so an instance's footprint against the database connection
    ceiling is workers x connection_limit and grows with every instance. Sets
    LITELLM_PGBOUNCER_ENABLED / LITELLM_PGBOUNCER_MAX_DB_CONNECTIONS /
    LITELLM_PGBOUNCER_MAX_CLIENT_CONN on the gateway container only. The
    module's Cloud SQL authenticates with the static password in Secret
    Manager, which is what the pooler needs. Mirrors the AWS stack's
    gateway_connection_pool_enabled.
  EOT
  type        = bool
  default     = false
}

variable "gateway_pool_max_db_connections" {
  description = "Upstream Cloud SQL connections one gateway instance may hold when gateway_connection_pool_enabled is set, regardless of gateway_num_workers. 20 suits 4 workers."
  type        = number
  default     = 20

  validation {
    condition     = var.gateway_pool_max_db_connections >= 1
    error_message = "gateway_pool_max_db_connections must be >= 1."
  }
}

variable "gateway_pool_max_client_conn" {
  description = "Client connections the in-container PgBouncer accepts from the gateway workers when gateway_connection_pool_enabled is set."
  type        = number
  default     = 1000

  validation {
    condition     = var.gateway_pool_max_client_conn >= 1
    error_message = "gateway_pool_max_client_conn must be >= 1."
  }
}

# Cloud Run autoscales out of the box (request-rate driven). The min/max
# bounds mirror the HPA replica bounds in litellm/deploy/helm/litellm/values.yaml so each
# stack scales over the same range. Cloud Run has no direct CPU-utilization
# target; the request-concurrency knob below is the closest analog.

variable "gateway_min_instances" {
  description = "Lower bound on gateway Cloud Run instances. Matches helm HPA minReplicas."
  type        = number
  default     = 1
}

variable "gateway_max_instances" {
  description = "Upper bound on gateway Cloud Run instances. Matches helm HPA maxReplicas."
  type        = number
  default     = 10
}

variable "gateway_max_instance_request_concurrency" {
  description = "Concurrent requests one gateway instance handles before Cloud Run scales out. Cloud Run v2 default is 80; lower it for LLM streams that pin a worker for tens of seconds."
  type        = number
  default     = 80
}

variable "backend_cpu" {
  description = "Cloud Run CPU per backend instance. Cloud Run rejects sub-1 CPU when `backend_max_instance_request_concurrency > 1`, so the default is 1000m. Lower this only if you also drop concurrency to 1."
  type        = string
  default     = "1000m"
}

variable "backend_memory" {
  description = "Cloud Run memory per backend instance."
  type        = string
  default     = "4Gi"
}

variable "backend_min_instances" {
  description = "Lower bound on backend Cloud Run instances. Matches helm HPA minReplicas."
  type        = number
  default     = 1
}

variable "backend_max_instances" {
  description = "Upper bound on backend Cloud Run instances. Matches helm HPA maxReplicas."
  type        = number
  default     = 4
}

variable "backend_max_instance_request_concurrency" {
  description = "Concurrent requests one backend instance handles before Cloud Run scales out."
  type        = number
  default     = 80
}

variable "ui_cpu" {
  description = "Cloud Run CPU per UI instance. Cloud Run rejects sub-1 CPU when `ui_max_instance_request_concurrency > 1`, so the default is 1000m. Lower this only if you also drop concurrency to 1 (which makes nginx scale 1:1 with traffic — almost never what you want)."
  type        = string
  default     = "1000m"
}

variable "ui_memory" {
  description = "Cloud Run memory per UI instance. Cloud Run rejects `< 512Mi` when CPU is always-allocated (the default whenever `ui_min_instances > 0`), so the default is 512Mi."
  type        = string
  default     = "512Mi"
}

variable "ui_min_instances" {
  description = "Lower bound on UI Cloud Run instances. Matches helm HPA minReplicas."
  type        = number
  default     = 1
}

variable "ui_max_instances" {
  description = "Upper bound on UI Cloud Run instances. Matches helm HPA maxReplicas."
  type        = number
  default     = 3
}

variable "ui_max_instance_request_concurrency" {
  description = "Concurrent requests one UI instance handles before Cloud Run scales out. The UI is static nginx, so this can be high."
  type        = number
  default     = 200
}

# ---------- Cloud SQL ----------

variable "db_tier" {
  description = "Cloud SQL tier (machine type) for the writer instance."
  type        = string
  default     = "db-custom-2-7680"
}

variable "db_edition" {
  description = "Cloud SQL edition. ENTERPRISE accepts the db-custom-* and db-n1-* tiers. ENTERPRISE_PLUS only accepts db-perf-optimized-* tiers and is ~3x cost — change db_tier in lockstep when switching."
  type        = string
  default     = "ENTERPRISE"

  validation {
    condition     = contains(["ENTERPRISE", "ENTERPRISE_PLUS"], var.db_edition)
    error_message = "db_edition must be ENTERPRISE or ENTERPRISE_PLUS."
  }
}

variable "db_version" {
  description = "Cloud SQL Postgres version."
  type        = string
  default     = "POSTGRES_16"
}

variable "db_name" {
  description = "Initial database created on the Cloud SQL instance."
  type        = string
  default     = "litellm"
}

variable "db_username" {
  description = "Application Postgres user (password-auth). Password is auto-generated and stored in Secret Manager."
  type        = string
  default     = "litellm_app"
}

variable "db_password_secret_id" {
  description = "Resource ID of an existing Secret Manager secret (projects/PROJECT/secrets/NAME) whose latest version holds the password for the customer-managed Cloud SQL app user."
  type        = string
  default     = null

  validation {
    condition     = var.db_password_secret_id == null || can(regex("^projects/[^/]+/secrets/[^/]+$", var.db_password_secret_id))
    error_message = "db_password_secret_id must be a full Secret Manager secret ID."
  }
}

variable "lb_domains" {
  description = <<-EOT
    DNS names for a Google-managed SSL certificate fronting the LB. When
    non-empty, the stack provisions a 443 forwarding rule + HTTPS target
    proxy + managed cert covering these domains, and the existing 80
    forwarding rule serves a permanent 301 redirect to HTTPS. Leave empty
    ([]) to disable TLS (must combine with `allow_plaintext_lb = true` for
    the plan to succeed — see README.md "TLS"). Each domain must already
    resolve to the LB's anycast IP (`lb_ip` output) for managed-cert
    provisioning to succeed.
  EOT
  type        = list(string)
  default     = []
}

variable "private_ingress" {
  description = <<-EOT
    Configure a regional internal Application Load Balancer. For a module-created VPC, provide a dedicated proxy_subnet_cidr. For an existing VPC, provide the frontend subnetwork_id and either provide proxy_subnet_cidr or provision an active regional managed proxy-only subnet yourself. For HTTPS, provide either a regional Compute Engine SSL certificate ID (ssl_certificate_id) or a regional Certificate Manager certificate ID (certificate_manager_certificate_id), and set lb_domains to the private DNS names it covers.
  EOT
  type = object({
    subnetwork_id                      = optional(string)
    proxy_subnet_cidr                  = optional(string)
    ssl_certificate_id                 = optional(string)
    certificate_manager_certificate_id = optional(string)
  })
  default = null

  validation {
    condition = !var.create_runtime || var.private_ingress == null ? true : (
      var.network_id == "" ? (
        var.private_ingress.subnetwork_id == null && var.private_ingress.proxy_subnet_cidr != null
        ) : (
        var.private_ingress.subnetwork_id != null
      )
    )
    error_message = "Private ingress needs proxy_subnet_cidr for a module-created VPC, or subnetwork_id for an existing VPC."
  }

  validation {
    condition = !var.create_runtime || var.private_ingress == null ? true : (
      var.private_ingress.ssl_certificate_id != null || var.private_ingress.certificate_manager_certificate_id != null ? length(var.lb_domains) > 0 :
      length(var.lb_domains) == 0 && var.allow_plaintext_lb
    )
    error_message = "For private HTTPS ingress, set ssl_certificate_id or certificate_manager_certificate_id, and lb_domains. For private HTTP ingress, leave them unset and set allow_plaintext_lb = true."
  }

  validation {
    condition     = var.private_ingress == null ? true : var.private_ingress.ssl_certificate_id == null || var.private_ingress.certificate_manager_certificate_id == null
    error_message = "Set only one of private_ingress.ssl_certificate_id or private_ingress.certificate_manager_certificate_id."
  }
}

variable "allow_plaintext_lb" {
  description = <<-EOT
    Opt into HTTP-only mode on the load balancer (port 80, no TLS).
    Default false: `terraform plan` fails when `lb_domains = []` so the
    operator must either provide DNS names for a managed cert or
    consciously opt out. Intended for short-lived trial / dev stacks only.
  EOT
  type        = bool
  default     = false
}

variable "cloudsql_deletion_protection" {
  description = "Cloud SQL instance-level deletion protection (writer + reader). Default true — `terraform destroy` (and `terraform apply` operations that replace the instance) will fail with a clear error rather than silently dropping the database. Set false only for ephemeral / CI environments."
  type        = bool
  default     = true
}

variable "gcs_force_destroy" {
  description = <<-EOT
    Allow `terraform destroy` to delete the GCS bucket even when it still
    contains objects (request log archives, /v1/files storage, GCS cache
    backend). Default false — destroying a non-empty bucket fails, acting
    as a tripwire against accidental data loss. Set true only for
    ephemeral / CI environments. Mirrors `s3_force_destroy` on AWS and
    `cloudsql_deletion_protection` on the database side.
  EOT
  type        = bool
  default     = false
}

# ---------- Memorystore (Redis) ----------

variable "redis_tier" {
  description = "Memorystore tier — STANDARD_HA for production, BASIC for dev."
  type        = string
  default     = "STANDARD_HA"
}

variable "redis_memory_size_gb" {
  type    = number
  default = 1
}

# ---------- Extras / proxy_config ----------

variable "gateway_extra_env" {
  description = "Plain-text env vars layered onto the gateway."
  type        = map(string)
  default     = {}
}

variable "backend_extra_env" {
  description = "Plain-text env vars layered onto the backend."
  type        = map(string)
  default     = {}
}

variable "gateway_extra_secrets" {
  description = <<-EOT
    Extra env vars sourced from Google Secret Manager, applied to the
    gateway. Map of env-var name to the Secret Manager **secret resource
    ID** (`projects/<project>/secrets/<name>` — *not* a version resource
    ID; the Cloud Run secret_key_ref binding and the stack's IAM grant
    both reject `/versions/<n>` suffixes). Versions are always resolved
    as `latest`; if you need a pinned version, edit
    `local.gateway_extra_secret_kv` in `cloudrun.tf` directly.

    Example:
      gateway_extra_secrets = {
        OPENAI_API_KEY = "projects/my-proj/secrets/openai-api-key"
      }

    The Cloud Run service account auto-gains roles/secretmanager.secretAccessor
    on each secret listed here.
  EOT
  type        = map(string)
  default     = {}
}

variable "backend_extra_secrets" {
  description = "Same shape as gateway_extra_secrets (secret resource ID, version always `latest`), layered onto the backend."
  type        = map(string)
  default     = {}
}

variable "proxy_config" {
  description = <<-EOT
    LiteLLM proxy config (contents of config.yaml). Mirrors the helm chart's
    `gateway.config.proxy_config`. YAML-encoded and uploaded to a dedicated
    GCS bucket as `config.yaml`, then mounted read-only into the gateway
    and backend at `/etc/litellm` via Cloud Run v2's gcsfuse volume;
    CONFIG_FILE_PATH is set automatically. A hash of the YAML is wired in
    as an env var so a config-only edit forces a new revision (gcsfuse
    surfaces the new object on container restart). Reference env-injected
    secrets from the YAML via `os.environ/<NAME>`. Leave empty ({}) to
    skip — the bucket isn't created and no volume is mounted.
  EOT
  type        = any
  default     = {}
}

# ---------- OpenTelemetry v2 ----------
#
# https://docs.litellm.ai/docs/observability/opentelemetry_v2
#
# OTel v2 is opt-in and gated entirely on otel_endpoint, matching the AWS
# stack. Leave otel_endpoint = "" and nothing OTel-related is added to the
# container env. Set it and the gateway/backend gain LITELLM_OTEL_V2=true
# plus the OTEL_* block (per-component OTEL_SERVICE_NAME, exporter, endpoint,
# environment name, capture-content), with OTEL_HEADERS sourced from
# otel_headers_secret when provided.

variable "otel_endpoint" {
  description = <<-EOT
    OTLP collector URL (e.g. https://otel.example.com:4318 for HTTP, or
    your collector's :4317 for gRPC). Empty disables OTel entirely (no
    LITELLM_OTEL_V2, no OTEL_* env). When set, LITELLM_OTEL_V2=true plus
    OTEL_EXPORTER / OTEL_ENDPOINT are injected and spans ship to the
    collector.
  EOT
  type        = string
  default     = ""
}

variable "otel_exporter" {
  description = <<-EOT
    OTel exporter protocol. Ignored when otel_endpoint is empty. `otlp_http`
    is the safer default (works through a vanilla L7 ingress); `otlp_grpc`
    needs the collector reachable over h2 and the `grpcio` extra installed
    in the proxy image.
  EOT
  type        = string
  default     = "otlp_http"
  validation {
    condition     = contains(["otlp_http", "otlp_grpc", "console"], var.otel_exporter)
    error_message = "otel_exporter must be one of: otlp_http, otlp_grpc, console."
  }
}

variable "otel_headers_secret" {
  description = <<-EOT
    Optional Secret Manager secret resource ID
    (`projects/<project>/secrets/<name>`) whose latest version is the
    value of OTEL_HEADERS — used for collector auth, e.g.
    `Authorization=Bearer <token>`. Mounted as an env-var secret_key_ref;
    the runtime SA auto-gains roles/secretmanager.secretAccessor.
  EOT
  type        = string
  default     = ""
}

variable "otel_environment_name" {
  description = <<-EOT
    Value for OTEL_ENVIRONMENT_NAME (becomes `deployment.environment` on
    every span). Defaults to var.env so spans land tagged with the
    deployment env without extra wiring.
  EOT
  type        = string
  default     = ""
}

variable "turn_off_message_logging" {
  description = "Set litellm_settings.turn_off_message_logging in the proxy configuration to redact prompts and responses from LiteLLM message logging."
  type        = bool
  default     = false
}

variable "otel_capture_message_content" {
  description = <<-EOT
    Value for OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT. Default
    `no_content` matches the litellm default; flip to `prompt_and_completion`
    only when you've audited what's about to land in your observability
    backend, because raw prompts/completions are typically sensitive.
  EOT
  type        = string
  default     = "no_content"
  validation {
    condition     = contains(["no_content", "prompt_and_completion"], var.otel_capture_message_content)
    error_message = "otel_capture_message_content must be one of: no_content, prompt_and_completion."
  }
}

# ---------- Prometheus metrics sidecar ----------

variable "gateway_metrics_port" {
  description = <<-EOT
    Serve Prometheus /metrics from a `metrics` sidecar container in the
    gateway Cloud Run service on this port (a whole number 1-65535, not 4000
    or 13133), so the collector's scrape never runs on an inference worker.
    The sidecar runs the `metrics` component of the image and aggregates the
    workers' PROMETHEUS_MULTIPROC_DIR samples over an in-memory volume shared
    with the gateway container. Cloud Run only routes ingress to the gateway
    container, so the sidecar port is reachable on localhost inside the
    instance only; a Managed Service for Prometheus collector sidecar
    (gateway_metrics_collector_image) scrapes it and writes the series to
    Cloud Monitoring. The load balancer keeps serving the authenticated
    /metrics on the gateway port as before. Null (the default) leaves /metrics
    on the gateway port only.
  EOT
  type        = number
  default     = null

  validation {
    condition     = var.gateway_metrics_port == null || (var.gateway_metrics_port >= 1 && var.gateway_metrics_port <= 65535 && floor(var.gateway_metrics_port) == var.gateway_metrics_port && !contains([4000, 13133], var.gateway_metrics_port))
    error_message = "gateway_metrics_port must be a whole number between 1 and 65535 and must not be 4000 (the gateway port) or 13133 (the collector health port)."
  }
}

variable "gateway_metrics_collector_image" {
  description = <<-EOT
    Managed Service for Prometheus sidecar image that scrapes
    localhost:<gateway_metrics_port>/metrics and writes to Cloud Monitoring.
    Override only to pin a different release or pull through your own
    Artifact Registry. Ignored when gateway_metrics_port is null.
  EOT
  type        = string
  default     = "us-docker.pkg.dev/cloud-ops-agents-artifacts/cloud-run-gmp-sidecar/cloud-run-gmp-sidecar:1.9.2"
}

# ---------- Enterprise billing metrics ----------
#
# License-gated request metering. The client secret is stored in Secret Manager.

variable "billing_metrics_endpoint" {
  description = <<-EOT
    OTLP/HTTP endpoint for enterprise billing metrics (sets
    LITELLM_BILLING_METRICS_ENDPOINT). Non-empty enables request metering;
    empty (default) disables it and adds no billing env to the container.
    Requires an enterprise license. Example:
    "https://telemetry.litellm.ai/v1/metrics"
  EOT
  type        = string
  default     = ""

  validation {
    condition = !var.create_runtime || var.billing_metrics_endpoint == "" || (
      var.billing_metrics_client_id != "" && var.billing_metrics_client_secret != ""
    )
    error_message = "billing_metrics_client_id and billing_metrics_client_secret are required when billing_metrics_endpoint is set and create_runtime is true."
  }
}

variable "billing_metrics_client_id" {
  description = <<-EOT
    Cognito OAuth2 client ID exposed to the gateway and backend as
    LITELLM_BILLING_METRICS_CLIENT_ID. Required when billing_metrics_endpoint
    is set.
  EOT
  type        = string
  default     = ""
}

variable "billing_metrics_client_secret" {
  description = <<-EOT
    Cognito OAuth2 client secret stored in Secret Manager and exposed to
    the gateway and backend as LITELLM_BILLING_METRICS_CLIENT_SECRET.
    Required when billing_metrics_endpoint is set.
  EOT
  type        = string
  default     = ""
  sensitive   = true
}

variable "billing_metrics_token_url" {
  description = <<-EOT
    Cognito OAuth2 client-credentials token endpoint exposed to gateway and
    backend as LITELLM_BILLING_METRICS_TOKEN_URL.
  EOT
  type        = string
  default     = "https://litellm-prod.auth.us-west-1.amazoncognito.com/oauth2/token"
}

# ---------- Collector sidecar ----------
#
# Opt-in offload of spend tracking from the gateway's uvicorn workers to a
# `collector` component sidecar container in the same Cloud Run
# instance (helm's `gateway.collector`, mirrors the AWS stack). Containers
# in one instance share localhost, so the sidecar listens on loopback TCP.
# Disabled (the default) adds nothing to the service.

variable "collector_enabled" {
  description = "Run the collector sidecar next to the gateway container and have the gateway ship spend events to it (sets LITELLM_COLLECTOR_ENABLED=true on both). The sidecar shares the instance's request-based CPU allocation, so pair it with a non-zero gateway_min_instances if spend must keep flowing between requests."
  type        = bool
  default     = false
}

variable "collector_port" {
  description = "Loopback TCP port the sidecar listens on (LITELLM_COLLECTOR_ADDRESS=tcp://127.0.0.1:<port>)."
  type        = number
  default     = 4010

  validation {
    condition     = var.collector_port >= 1024 && var.collector_port <= 65535 && !contains([4000, 13133], var.collector_port)
    error_message = "collector_port must be in 1024-65535 and not 4000 (the gateway port) or 13133 (the metrics sidecar health port)."
  }
}

variable "collector_cpu" {
  description = "Cloud Run CPU limit for the sidecar container, on top of gateway_cpu. Matches helm's collector.resources.limits.cpu."
  type        = string
  default     = "1000m"
}

variable "collector_memory" {
  description = "Cloud Run memory limit for the sidecar container, on top of gateway_memory. Matches helm's collector.resources.limits.memory."
  type        = string
  default     = "2Gi"
}

variable "collector_buffer_size" {
  description = "Per-worker in-memory queue of spend events waiting to be shipped to the sidecar (LITELLM_COLLECTOR_BUFFER_SIZE)."
  type        = number
  default     = 1000

  validation {
    condition     = var.collector_buffer_size >= 1
    error_message = "collector_buffer_size must be >= 1."
  }
}

variable "collector_on_unavailable" {
  description = "What the gateway does with spend events when the sidecar is unreachable or the buffer is full (LITELLM_COLLECTOR_ON_UNAVAILABLE): `fallback` runs the pipeline in-process, `drop` discards them."
  type        = string
  default     = "fallback"

  validation {
    condition     = contains(["fallback", "drop"], var.collector_on_unavailable)
    error_message = "collector_on_unavailable must be one of: fallback, drop."
  }
}

variable "collector_drain_timeout_seconds" {
  description = "Seconds a gateway worker waits on shutdown for its buffered spend events to reach the sidecar (LITELLM_COLLECTOR_DRAIN_TIMEOUT_SECONDS)."
  type        = number
  default     = 10

  validation {
    condition     = var.collector_drain_timeout_seconds > 0
    error_message = "collector_drain_timeout_seconds must be > 0."
  }
}
