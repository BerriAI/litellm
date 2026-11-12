variable "name" {
  type        = string
  description = "Prefix of every resource name."
  default     = "litellm"
}

variable "vpc_id" {
  type        = string
  description = "VPC that holds the gateway, the database and Redis."
}

variable "private_subnet_ids" {
  type        = list(string)
  description = "Private subnets for the tasks, the database and Redis. The database needs three availability zones."
  validation {
    condition     = length(var.private_subnet_ids) >= 2
    error_message = "Give at least two private subnets in different availability zones."
  }
}

variable "load_balancer_subnet_ids" {
  type        = list(string)
  description = "Subnets of the load balancer, public ones when it is internet facing."
  validation {
    condition     = length(var.load_balancer_subnet_ids) >= 2
    error_message = "Give at least two subnets in different availability zones."
  }
}

variable "load_balancer_internal" {
  type        = bool
  description = "Whether the load balancer is internal."
  default     = true
}

variable "load_balancer_ingress_cidrs" {
  type        = list(string)
  description = "CIDR blocks allowed to reach the load balancer on 443. There is no default, so nothing is open until you decide."
  validation {
    condition     = length(var.load_balancer_ingress_cidrs) > 0
    error_message = "Give at least one CIDR block."
  }
}

variable "certificate_arn" {
  type        = string
  description = "ACM certificate of the HTTPS listener. The gateway is only exposed over TLS."
}

variable "load_balancer_idle_timeout_seconds" {
  type        = number
  description = "Idle timeout of the load balancer. Streaming responses can be quiet for a long time."
  default     = 3600
  validation {
    condition     = var.load_balancer_idle_timeout_seconds >= 1 && var.load_balancer_idle_timeout_seconds <= 4000
    error_message = "The load balancer idle timeout must be between 1 and 4000 seconds."
  }
}

variable "image" {
  type        = string
  description = "The litellm-server image, pinned by digest."
  validation {
    condition     = can(regex("@sha256:[0-9a-f]{64}$", var.image))
    error_message = "The image must be pinned by digest, for example registry.example.com/litellm-server@sha256:<64 hex digits>."
  }
}

variable "config_writer_image" {
  type        = string
  description = "A small image with a POSIX shell, pinned by digest. It writes the bootstrap file into a shared volume, because the server image has no shell."
  validation {
    condition     = can(regex("@sha256:[0-9a-f]{64}$", var.config_writer_image))
    error_message = "The config writer image must be pinned by digest."
  }
}

variable "cpu_architecture" {
  type        = string
  description = "CPU architecture of the tasks."
  default     = "X86_64"
  validation {
    condition     = contains(["X86_64", "ARM64"], var.cpu_architecture)
    error_message = "Use X86_64 or ARM64."
  }
}

variable "task_cpu" {
  type        = number
  description = "Fargate CPU units per task."
  default     = 1024
}

variable "task_memory" {
  type        = number
  description = "Fargate memory in MiB per task."
  default     = 2048
}

variable "split_roles" {
  type        = bool
  description = "Run the data plane and the admin plane as two services (--role data-plane and --role admin) instead of one service with --role all."
  default     = false
}

variable "admin_path_patterns" {
  type        = list(string)
  description = "Load balancer path patterns sent to the admin service when split_roles is true."
  default     = ["/admin/*"]
}

variable "service_desired_count" {
  type        = number
  description = "Tasks per service. Keep 0 on the first apply, run the db-init task, then raise it."
  default     = 2
}

variable "health_check_grace_period_seconds" {
  type        = number
  description = "Time a new task may take to become ready before the load balancer health check can stop it."
  default     = 60
}

variable "deregistration_delay_seconds" {
  type        = number
  description = "Time the load balancer keeps sending in-flight requests to a deregistering task."
  default     = 30
}

variable "log_retention_days" {
  type        = number
  description = "Retention of the CloudWatch log group."
  default     = 30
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
  description = "Whether the drain route is enabled. It needs drain_token_secret_arn."
  default     = false
  validation {
    condition     = !var.drain_enabled || var.drain_token_secret_arn != null
    error_message = "drain_enabled needs drain_token_secret_arn."
  }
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

# Fargate limit: stopTimeout is 2 to 120 seconds, default 30 (Amazon ECS API reference,
# ContainerDefinition, https://docs.aws.amazon.com/AmazonECS/latest/APIReference/API_ContainerDefinition.html,
# checked 2026-11-12). The second block compares the worst-case shutdown of the gateway with it.
variable "stop_timeout_seconds" {
  type        = number
  description = "stopTimeout of the server container, the Fargate equivalent of terminationGracePeriodSeconds."
  default     = 120
  validation {
    condition     = var.stop_timeout_seconds >= 2 && var.stop_timeout_seconds <= 120
    error_message = "Fargate accepts a stopTimeout of 2 to 120 seconds (Amazon ECS API reference, checked 2026-11-12)."
  }
  validation {
    condition = var.stop_timeout_seconds >= (
      2 * var.shutdown_grace_seconds + 5 + var.postgres_close_timeout_seconds + 5 +
      (var.drain_enabled ? var.drain_timeout_seconds : 0)
    )
    error_message = "stop_timeout_seconds is below the worst-case shutdown 2 x shutdown_grace + 5 + postgres close timeout + 5, plus the drain timeout when drain is enabled. Lower those values, the platform limit is 120 seconds."
  }
}

variable "pg_url_secret_arn" {
  type        = string
  description = "Secrets Manager secret holding the PostgreSQL URL of the gateway role."
}

variable "pg_listen_url_secret_arn" {
  type        = string
  description = "Secrets Manager secret holding the direct PostgreSQL URL (no pooler) used for LISTEN and the job lock."
}

variable "redis_url_secret_arn" {
  type        = string
  description = "Secrets Manager secret holding the Redis URL, rediss:// because the replication group encrypts in transit. With redis_cluster_mode it holds the configuration endpoint as the seed node."
}

variable "kek_k1_secret_arn" {
  type        = string
  description = "Secrets Manager secret holding the base64 of the 32 byte key-encryption key k1."
}

variable "master_key_secret_arn" {
  type        = string
  description = "Optional secret holding the master key for the one-time management bootstrap."
  default     = null
}

variable "drain_token_secret_arn" {
  type        = string
  description = "Optional secret holding the drain route token, at least 16 characters."
  default     = null
  validation {
    condition     = var.drain_token_secret_arn == null || can(regex("^arn:", var.drain_token_secret_arn))
    error_message = "Give a secret ARN."
  }
}

variable "license_secret_arn" {
  type        = string
  description = "Optional secret holding the license import secret."
  default     = null
}

variable "secrets_kms_key_arn" {
  type        = string
  description = "KMS key that encrypts the secrets, when it is not the AWS managed key."
  default     = null
}

variable "runtime_secret_arns" {
  type        = list(string)
  description = "Secrets the server itself reads at run time through a secret:// aws-sm reference. Granted to the task role only."
  default     = []
}

variable "postgres_engine_version" {
  type        = string
  description = "Engine version of the RDS for PostgreSQL Multi-AZ DB cluster. Pick one that RDS supports for Multi-AZ DB clusters."
}

variable "db_availability_zones" {
  type        = list(string)
  description = "The three availability zones of the Multi-AZ DB cluster."
  validation {
    condition     = length(var.db_availability_zones) == 3
    error_message = "A Multi-AZ DB cluster uses exactly three availability zones."
  }
}

variable "db_instance_class" {
  type        = string
  description = "Instance class of the cluster members."
  default     = "db.m6gd.large"
}

variable "db_storage_type" {
  type        = string
  description = "Storage type of the cluster."
  default     = "gp3"
}

variable "db_allocated_storage_gib" {
  type        = number
  description = "Allocated storage in GiB."
  default     = 400
}

variable "db_iops" {
  type        = number
  description = "Provisioned IOPS, only for storage types that take it."
  default     = null
}

variable "db_backup_retention_days" {
  type        = number
  description = "Automated backup retention."
  default     = 7
}

variable "db_deletion_protection" {
  type        = bool
  description = "Deletion protection of the cluster."
  default     = true
}

variable "db_kms_key_arn" {
  type        = string
  description = "KMS key of the database storage. The AWS managed key is used when null."
  default     = null
}

variable "redis_cluster_mode" {
  type        = bool
  description = "Use a sharded Redis cluster instead of a single primary with replicas."
  default     = false
}

variable "redis_node_type" {
  type        = string
  description = "ElastiCache node type."
  default     = "cache.t4g.small"
}

variable "redis_node_count" {
  type        = number
  description = "Nodes of the replication group when redis_cluster_mode is false (primary plus replicas)."
  default     = 2
}

variable "redis_shard_count" {
  type        = number
  description = "Shards when redis_cluster_mode is true."
  default     = 2
}

variable "redis_engine_version" {
  type        = string
  description = "ElastiCache Redis OSS engine version."
  default     = "7.1"
}
