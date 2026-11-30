variable "project_id" {
  type        = string
  description = "Google Cloud project."
}

variable "region" {
  type        = string
  description = "Region of the cluster, the database and Redis."
}

variable "name" {
  type        = string
  description = "Prefix of every resource name and the Helm release name."
  default     = "litellm"
}

variable "network_id" {
  type        = string
  description = "VPC network (projects/<project>/global/networks/<name>) with private services access already configured for Cloud SQL and Memorystore."
}

variable "subnetwork_id" {
  type        = string
  description = "Subnetwork of the cluster."
}

variable "namespace" {
  type        = string
  description = "Kubernetes namespace of the release."
  default     = "litellm"
}

variable "image_repository" {
  type        = string
  description = "Repository of the litellm-server image."
}

variable "image_digest" {
  type        = string
  description = "Digest of the litellm-server image, sha256:<64 hex digits>. Mutable tags are not accepted."
  validation {
    condition     = can(regex("^sha256:[0-9a-f]{64}$", var.image_digest))
    error_message = "image_digest must look like sha256:<64 hex digits>."
  }
}

variable "replica_count" {
  type        = number
  description = "Gateway replicas."
  default     = 2
}

variable "service_type" {
  type        = string
  description = "Type of the Kubernetes Service. ClusterIP until the chart ships its Ingress (plan Task 36), so no plaintext listener is exposed."
  default     = "ClusterIP"
  validation {
    condition     = contains(["ClusterIP", "NodePort"], var.service_type)
    error_message = "Use ClusterIP or NodePort. A plain LoadBalancer Service would expose the gateway without TLS."
  }
}

variable "k8s_secret_name" {
  type        = string
  description = "Name of a Kubernetes Secret in the namespace that holds the keys pg-url, pg-listen-url, redis-url and kek-k1, and optionally master-key, license and drain-token. You create it, for example from Secret Manager."
}

variable "master_key_in_secret" {
  type        = bool
  description = "Whether the Kubernetes Secret has the master-key entry."
  default     = false
}

variable "license_in_secret" {
  type        = bool
  description = "Whether the Kubernetes Secret has the license entry."
  default     = false
}

variable "runtime_secret_ids" {
  type        = list(string)
  description = "Secret Manager secrets the server reads itself through a secret:// gcp-sm reference. Only these are granted to the workload identity."
  default     = []
}

variable "shutdown_grace_seconds" {
  type        = number
  description = "server.shutdown_grace in the bootstrap file."
  default     = 30
  validation {
    condition     = var.shutdown_grace_seconds >= 1
    error_message = "shutdown_grace_seconds must be at least 1."
  }
}

variable "postgres_close_timeout_seconds" {
  type        = number
  description = "postgres.pools.close_timeout in the bootstrap file."
  default     = 30
  validation {
    condition     = var.postgres_close_timeout_seconds >= 1
    error_message = "postgres_close_timeout_seconds must be at least 1."
  }
}

variable "drain_enabled" {
  type        = bool
  description = "Whether the drain route is enabled. The Kubernetes Secret must then have the drain-token entry."
  default     = false
}

variable "drain_timeout_seconds" {
  type        = number
  description = "server.drain_timeout in the bootstrap file."
  default     = 30
  validation {
    condition     = var.drain_timeout_seconds >= 1
    error_message = "drain_timeout_seconds must be at least 1."
  }
}

# Cloud Run is not used. Its container contract (https://docs.cloud.google.com/run/docs/container-contract,
# checked 2026-11-12) gives a 10 second period between SIGTERM and shutdown and documents no way to
# change it, and its service YAML reference (https://docs.cloud.google.com/run/docs/reference/yaml/v1,
# checked 2026-11-12) has no termination grace field. The gateway needs 100 seconds by default.
# On GKE the Pod's terminationGracePeriodSeconds applies. A GKE specific upper limit was not checked.
variable "termination_grace_period_seconds" {
  type        = number
  description = "terminationGracePeriodSeconds of the gateway Pods."
  default     = 150
  validation {
    condition = var.termination_grace_period_seconds >= (
      2 * var.shutdown_grace_seconds + 5 + var.postgres_close_timeout_seconds + 5 +
      (var.drain_enabled ? var.drain_timeout_seconds : 0)
    )
    error_message = "termination_grace_period_seconds is below the worst-case shutdown 2 x shutdown_grace + 5 + postgres close timeout + 5, plus the drain timeout when drain is enabled."
  }
}

variable "db_tier" {
  type        = string
  description = "Cloud SQL machine tier."
  default     = "db-custom-2-7680"
}

variable "db_deletion_protection" {
  type        = bool
  description = "Deletion protection of the database instance and the cluster."
  default     = true
}

variable "redis_memory_size_gb" {
  type        = number
  description = "Memorystore capacity in GB."
  default     = 2
}

variable "redis_transit_encryption_mode" {
  type        = string
  description = "Memorystore transit encryption. With SERVER_AUTHENTICATION the URL must be rediss:// and the gateway must trust the instance CA."
  default     = "SERVER_AUTHENTICATION"
  validation {
    condition     = contains(["SERVER_AUTHENTICATION", "DISABLED"], var.redis_transit_encryption_mode)
    error_message = "Use SERVER_AUTHENTICATION or DISABLED."
  }
}
