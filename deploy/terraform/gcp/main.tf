data "google_client_config" "default" {}

locals {
  ksa_name = var.name

  bootstrap_toml = join("\n", concat(
    [
      "[server]",
      "listen = \"0.0.0.0:4000\"",
      "shutdown_grace = \"${var.shutdown_grace_seconds}s\"",
      "drain_timeout = \"${var.drain_timeout_seconds}s\"",
    ],
    var.drain_enabled ? ["drain_token = \"secret://env/LITELLM_DRAIN_TOKEN\""] : [],
    [
      "",
      "[postgres]",
      "durability = \"sync_replicated\"",
      "url = \"secret://env/LITELLM_PG_URL\"",
      "listen_url = \"secret://env/LITELLM_PG_LISTEN_URL\"",
      "",
      "[postgres.pools]",
      "close_timeout = \"${var.postgres_close_timeout_seconds}s\"",
      "",
      "[redis]",
      "mode = \"single\"",
      "url = \"secret://env/LITELLM_REDIS_URL\"",
      "",
      "[[kek]]",
      "id = \"k1\"",
      "source = \"secret://env/LITELLM_KEK_K1\"",
    ],
    var.master_key_in_secret ? ["", "[auth]", "master_key = \"secret://env/LITELLM_MASTER_KEY\""] : [],
    var.license_in_secret ? ["", "[license]", "import_secret_ref = \"secret://env/LITELLM_LICENSE\""] : [],
    [""],
  ))

  secret_refs = merge(
    {
      pgUrl       = { existingSecret = var.k8s_secret_name }
      pgListenUrl = { existingSecret = var.k8s_secret_name }
      redisUrl    = { existingSecret = var.k8s_secret_name }
      kek         = { existingSecret = var.k8s_secret_name }
    },
    var.master_key_in_secret ? { masterKey = { existingSecret = var.k8s_secret_name } } : {},
    var.license_in_secret ? { license = { existingSecret = var.k8s_secret_name } } : {},
    var.drain_enabled ? { drainToken = { existingSecret = var.k8s_secret_name } } : {},
  )
}

resource "google_container_cluster" "this" {
  project             = var.project_id
  name                = var.name
  location            = var.region
  network             = var.network_id
  subnetwork          = var.subnetwork_id
  enable_autopilot    = true
  deletion_protection = var.db_deletion_protection

  ip_allocation_policy {}

  release_channel {
    channel = "REGULAR"
  }
}

resource "google_sql_database_instance" "this" {
  project             = var.project_id
  name                = "${var.name}-pg"
  region              = var.region
  database_version    = "POSTGRES_16"
  deletion_protection = var.db_deletion_protection

  settings {
    tier                        = var.db_tier
    availability_type           = "REGIONAL"
    disk_autoresize             = true
    deletion_protection_enabled = var.db_deletion_protection

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
    }

    ip_configuration {
      ipv4_enabled    = false
      private_network = var.network_id
      ssl_mode        = "ENCRYPTED_ONLY"
    }
  }
}

resource "google_sql_database" "litellm" {
  project  = var.project_id
  instance = google_sql_database_instance.this.name
  name     = "litellm"
}

resource "google_redis_instance" "this" {
  project                 = var.project_id
  name                    = "${var.name}-redis"
  region                  = var.region
  tier                    = "STANDARD_HA"
  memory_size_gb          = var.redis_memory_size_gb
  redis_version           = "REDIS_7_0"
  authorized_network      = var.network_id
  connect_mode            = "PRIVATE_SERVICE_ACCESS"
  auth_enabled            = true
  transit_encryption_mode = var.redis_transit_encryption_mode
}

resource "google_service_account" "gateway" {
  project      = var.project_id
  account_id   = var.name
  display_name = "LiteLLM gateway"
}

resource "google_service_account_iam_member" "workload_identity" {
  service_account_id = google_service_account.gateway.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[${var.namespace}/${local.ksa_name}]"
}

resource "google_secret_manager_secret_iam_member" "runtime" {
  for_each = toset(var.runtime_secret_ids)

  project   = var.project_id
  secret_id = each.value
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.gateway.email}"
}

provider "helm" {
  kubernetes {
    host                   = "https://${google_container_cluster.this.endpoint}"
    token                  = data.google_client_config.default.access_token
    cluster_ca_certificate = base64decode(google_container_cluster.this.master_auth[0].cluster_ca_certificate)
  }
}

resource "helm_release" "litellm" {
  name             = var.name
  chart            = "${path.module}/../../helm/litellm"
  namespace        = var.namespace
  create_namespace = true
  atomic           = true
  timeout          = 600

  values = [yamlencode({
    image                         = { repository = var.image_repository, digest = var.image_digest }
    replicaCount                  = var.replica_count
    role                          = "all"
    terminationGracePeriodSeconds = var.termination_grace_period_seconds
    server = {
      shutdownGrace = "${var.shutdown_grace_seconds}s"
      drainTimeout  = "${var.drain_timeout_seconds}s"
    }
    postgres = { closeTimeout = "${var.postgres_close_timeout_seconds}s" }
    drain    = { enabled = var.drain_enabled }
    config   = { bootstrap = local.bootstrap_toml }
    secrets  = local.secret_refs
    service  = { type = var.service_type }
    serviceAccount = {
      create      = true
      name        = local.ksa_name
      annotations = { "iam.gke.io/gcp-service-account" = google_service_account.gateway.email }
    }
  })]
}
