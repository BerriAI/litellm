resource "aws_ecs_cluster" "this" {
  name = local.name

  setting {
    name  = "containerInsights"
    value = "enabled"
  }

  tags = local.tags
}

resource "aws_cloudwatch_log_group" "gateway" {
  name              = "/ecs/${local.name}/gateway"
  retention_in_days = var.log_retention_days

  tags = local.tags
}

resource "aws_cloudwatch_log_group" "backend" {
  name              = "/ecs/${local.name}/backend"
  retention_in_days = var.log_retention_days

  tags = local.tags
}

resource "aws_cloudwatch_log_group" "ui" {
  name              = "/ecs/${local.name}/ui"
  retention_in_days = var.log_retention_days

  tags = local.tags
}

resource "aws_cloudwatch_log_group" "migrations" {
  count             = local.database_enabled ? 1 : 0
  name              = "/ecs/${local.name}/migrations"
  retention_in_days = var.log_retention_days

  tags = local.tags
}

# Shared env block fed to gateway, backend, and the migration task. Mirrors
# the helm chart's `litellm.serverEnv` helper on the IAM-auth branch: for the
# module-created Aurora, DATABASE_URL is assembled at runtime by
# litellm/proxy/auth/rds_iam_token.py::init_iam_db_url_from_env from
# HOST/PORT/USER/NAME plus an IAM-signed token, so no DB password is needed
# in the task definition. An existing database instead arrives as a
# DATABASE_URL secret (var.database_url), which run.py and the proxy both
# take as-is.
locals {
  # OTel v2 is opt-in and gated on otel_endpoint, matching the GCP stack.
  # When set, LITELLM_OTEL_V2 flips on alongside the OTEL_* block, with
  # OTEL_SERVICE_NAME stamped per component so spans land tagged with the
  # right hop. Any OTEL_* key set in *_extra_env wins over the default for
  # that service (ECS allows duplicates but last-wins is undefined, so we
  # filter here for the same predictable behavior GCP gets from Cloud Run's
  # hard duplicate-rejection).
  otel_enabled          = var.otel_endpoint != ""
  otel_environment_name = var.otel_environment_name != "" ? var.otel_environment_name : var.env
  otel_shared_env = local.otel_enabled ? [
    { name = "LITELLM_OTEL_V2", value = "true" },
    { name = "OTEL_EXPORTER", value = var.otel_exporter },
    { name = "OTEL_ENDPOINT", value = var.otel_endpoint },
    { name = "OTEL_ENVIRONMENT_NAME", value = local.otel_environment_name },
    { name = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", value = var.otel_capture_message_content },
  ] : []
  gateway_otel_env_raw = concat(local.otel_shared_env, local.otel_enabled ? [
    { name = "OTEL_SERVICE_NAME", value = "${local.name}-gateway" },
  ] : [])
  backend_otel_env_raw = concat(local.otel_shared_env, local.otel_enabled ? [
    { name = "OTEL_SERVICE_NAME", value = "${local.name}-backend" },
  ] : [])
  gateway_otel_env = [
    for e in local.gateway_otel_env_raw : e if !contains(keys(var.gateway_extra_env), e.name)
  ]
  backend_otel_env = [
    for e in local.backend_otel_env_raw : e if !contains(keys(var.backend_extra_env), e.name)
  ]
  otel_secrets = local.otel_enabled && var.otel_headers_secret_arn != "" ? [
    { name = "OTEL_HEADERS", valueFrom = var.otel_headers_secret_arn },
  ] : []

  # Enterprise request metering, gated on billing_metrics_endpoint.
  billing_metrics_enabled               = var.billing_metrics_endpoint != ""
  billing_metrics_client_secret_enabled = local.billing_metrics_enabled && var.billing_metrics_client_secret != ""

  billing_metrics_env = local.billing_metrics_enabled ? [
    { name = "LITELLM_BILLING_METRICS_ENDPOINT", value = var.billing_metrics_endpoint },
    { name = "LITELLM_BILLING_METRICS_CLIENT_ID", value = var.billing_metrics_client_id },
    { name = "LITELLM_BILLING_METRICS_TOKEN_URL", value = var.billing_metrics_token_url },
  ] : []

  billing_metrics_secrets = local.billing_metrics_client_secret_enabled ? [
    { name = "LITELLM_BILLING_METRICS_CLIENT_SECRET", valueFrom = aws_secretsmanager_secret.billing_metrics_client_secret[0].arn },
  ] : []

  managed_db_env = var.create_database ? [
    { name = "IAM_TOKEN_DB_AUTH", value = "true" },
    { name = "DATABASE_HOST", value = aws_rds_cluster.this[0].endpoint },
    { name = "DATABASE_PORT", value = tostring(aws_rds_cluster.this[0].port) },
    { name = "DATABASE_USER", value = var.db_username },
    { name = "DATABASE_NAME", value = var.db_name },
    { name = "DATABASE_HOST_READ_REPLICA", value = aws_rds_cluster.this[0].reader_endpoint },
    { name = "DATABASE_PORT_READ_REPLICA", value = tostring(aws_rds_cluster.this[0].port) },
  ] : []

  managed_redis_env = var.create_redis ? [
    { name = "REDIS_HOST", value = aws_elasticache_replication_group.this[0].primary_endpoint_address },
    { name = "REDIS_PORT", value = tostring(aws_elasticache_replication_group.this[0].port) },
    # transit_encryption_enabled = true on the replication group means the
    # proxy must connect via rediss://. _redis.get_redis_url_from_environment
    # honors REDIS_SSL to flip the scheme.
    { name = "REDIS_SSL", value = "true" },
  ] : []

  shared_env = concat(
    local.managed_db_env,
    local.managed_redis_env,
    [
      # S3 bucket — referenced from proxy_config via os.environ/S3_BUCKET_NAME
      # (e.g. cache backend, request log archival, /files passthrough).
      { name = "S3_BUCKET_NAME", value = aws_s3_bucket.this.bucket },
      { name = "S3_REGION_NAME", value = var.region },
      # boto3 inside generate_iam_auth_token reads AWS_REGION_NAME first, then
      # AWS_REGION. Set both for compatibility.
      { name = "AWS_REGION", value = var.region },
      { name = "AWS_REGION_NAME", value = var.region },
    ],
  )

  # DATABASE_URL / REDIS_URL both outrank the discrete host/port vars in the
  # proxy, so the BYO branch needs nothing removed from shared_env: the
  # managed_*_env blocks are already empty whenever these are set.
  byo_database_secrets = local.byo_database ? [
    { name = "DATABASE_URL", valueFrom = aws_secretsmanager_secret.database_url[0].arn },
  ] : []

  byo_redis_secrets = local.byo_redis ? [
    { name = "REDIS_URL", valueFrom = aws_secretsmanager_secret.redis_url[0].arn },
  ] : []

  shared_secrets = concat(
    [
      { name = "LITELLM_MASTER_KEY", valueFrom = local.master_key_secret_arn },
    ],
    var.litellm_license == "" ? [] : [
      { name = "LITELLM_LICENSE", valueFrom = aws_secretsmanager_secret.license[0].arn },
    ],
    local.byo_database_secrets,
    local.byo_redis_secrets,
    local.otel_secrets,
    local.billing_metrics_secrets,
  )

  # Backend-only managed secrets. UI_PASSWORD is consumed by the management
  # API (UI login flow) and has no use on the gateway data plane.
  backend_managed_secrets = var.ui_password_secret_arn == null && var.ui_password == "" ? [] : [
    { name = "UI_PASSWORD", valueFrom = local.ui_password_secret_arn },
  ]

  gateway_extra_env_list = [
    for k, v in var.gateway_extra_env : { name = k, value = v }
  ]
  backend_extra_env_list = [
    for k, v in var.backend_extra_env : { name = k, value = v }
  ]

  model_store_env = local.database_enabled ? [
    { name = "STORE_MODEL_IN_DB", value = "true" },
  ] : []
  gateway_extra_secrets_list = [
    for k, v in var.gateway_extra_secrets : { name = k, valueFrom = v }
  ]
  backend_extra_secrets_list = [
    for k, v in var.backend_extra_secrets : { name = k, valueFrom = v }
  ]

  # Mirrors the helm chart's gateway.config.create / configmap pattern.
  # ECS Fargate has no ConfigMap analogue, so the YAML is uploaded to S3
  # (see aws_s3_object.proxy_config in s3.tf) and the container entrypoint
  # downloads it to /tmp/litellm-config.yaml via boto3 before exec'ing
  # uvicorn. The S3 object's etag is embedded in the task definition so a
  # config edit forces a new task-def revision and a rolling redeploy.
  proxy_config = merge(var.proxy_config, var.turn_off_message_logging ? {
    litellm_settings = merge(try(var.proxy_config.litellm_settings, null), { turn_off_message_logging = true })
  } : {})
  proxy_config_enabled = length(keys(local.proxy_config)) > 0
  proxy_config_path    = "/tmp/litellm-config.yaml"

  proxy_config_env = local.proxy_config_enabled ? [
    { name = "CONFIG_FILE_PATH", value = local.proxy_config_path },
    { name = "LITELLM_PROXY_CONFIG_S3_BUCKET", value = aws_s3_bucket.this.bucket },
    { name = "LITELLM_PROXY_CONFIG_S3_KEY", value = aws_s3_object.proxy_config[0].key },
    { name = "LITELLM_PROXY_CONFIG_S3_ETAG", value = aws_s3_object.proxy_config[0].etag },
  ] : []

  proxy_config_fetch_cmd = "python -c \"import os, boto3; boto3.client('s3', region_name=os.environ['AWS_REGION']).download_file(os.environ['LITELLM_PROXY_CONFIG_S3_BUCKET'], os.environ['LITELLM_PROXY_CONFIG_S3_KEY'], os.environ['CONFIG_FILE_PATH'])\""

  image_entrypoint = "/app/docker-entrypoint.sh"
  component_args = {
    gateway   = ["gateway", "--workers", tostring(var.gateway_num_workers)]
    backend   = ["backend"]
    collector = ["collector"]
  }
  component_overrides = {
    for component, args in local.component_args : component => local.proxy_config_enabled ? {
      entryPoint = ["sh", "-c"]
      command    = ["${local.proxy_config_fetch_cmd} && exec ${local.image_entrypoint} ${join(" ", args)}"]
    } : { command = args }
  }

  gateway_pool_env = var.gateway_connection_pool_enabled ? [
    { name = "LITELLM_PGBOUNCER_ENABLED", value = "true" },
    { name = "LITELLM_PGBOUNCER_MAX_DB_CONNECTIONS", value = tostring(var.gateway_pool_max_db_connections) },
    { name = "LITELLM_PGBOUNCER_MAX_CLIENT_CONN", value = tostring(var.gateway_pool_max_client_conn) },
  ] : []

  metrics_enabled       = var.gateway_metrics_port != null
  metrics_multiproc_dir = "/tmp/litellm_prometheus_multiproc"
  metrics_volume        = "prometheus-multiproc"
  metrics_env           = local.metrics_enabled ? [{ name = "PROMETHEUS_MULTIPROC_DIR", value = local.metrics_multiproc_dir }] : []
  metrics_mount_points  = local.metrics_enabled ? [{ sourceVolume = local.metrics_volume, containerPath = local.metrics_multiproc_dir }] : []
  metrics_health_cmd    = "import socket; socket.create_connection(('127.0.0.1', ${coalesce(var.gateway_metrics_port, 0)}), timeout=2).close()"

  # ECS mounts task volumes as root:root 0755, but the image does not run as root.
  metrics_volume_dependency = local.metrics_enabled ? { dependsOn = [{ containerName = "metrics-volume-init", condition = "SUCCESS" }] } : {}
  metrics_volume_init_container = local.metrics_enabled ? [
    {
      name        = "metrics-volume-init"
      image       = local.image
      essential   = false
      user        = "0"
      entryPoint  = ["chmod", "1777", local.metrics_multiproc_dir]
      mountPoints = local.metrics_mount_points

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-group         = aws_cloudwatch_log_group.gateway.name
          awslogs-region        = var.region
          awslogs-stream-prefix = "metrics-volume-init"
        }
      }
    }
  ] : []

  gateway_metrics_container = local.metrics_enabled ? [
    merge({
      name      = "metrics"
      image     = local.image
      essential = false
      command   = ["metrics", "--port", tostring(var.gateway_metrics_port)]

      portMappings = [{ containerPort = var.gateway_metrics_port, protocol = "tcp" }]
      environment  = local.metrics_env
      mountPoints  = local.metrics_mount_points

      healthCheck = {
        command     = ["CMD", "python", "-c", local.metrics_health_cmd]
        interval    = 30
        timeout     = 5
        retries     = 3
        startPeriod = 30
      }

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-group         = aws_cloudwatch_log_group.gateway.name
          awslogs-region        = var.region
          awslogs-stream-prefix = "metrics"
        }
      }
    }, local.metrics_volume_dependency)
  ] : []

  collector_address = "tcp://127.0.0.1:${var.collector_port}"
  collector_env = var.collector_enabled ? [
    { name = "LITELLM_COLLECTOR_ENABLED", value = "true" },
    { name = "LITELLM_COLLECTOR_ADDRESS", value = local.collector_address },
    { name = "LITELLM_COLLECTOR_BUFFER_SIZE", value = tostring(var.collector_buffer_size) },
    { name = "LITELLM_COLLECTOR_ON_UNAVAILABLE", value = var.collector_on_unavailable },
    { name = "LITELLM_COLLECTOR_DRAIN_TIMEOUT_SECONDS", value = tostring(var.collector_drain_timeout_seconds) },
  ] : []

  gateway_environment = concat(
    local.shared_env,
    [for e in local.model_store_env : e if !contains(concat(keys(var.gateway_extra_env), keys(var.gateway_extra_secrets)), e.name)],
    local.gateway_otel_env,
    local.billing_metrics_env,
    local.gateway_extra_env_list,
    local.proxy_config_env,
    local.metrics_env,
    local.gateway_pool_env,
    local.collector_env,
  )

  collector_container = var.collector_enabled ? [merge({
    name      = "collector"
    image     = local.image
    essential = false
    cpu       = var.collector_cpu
    memory    = var.collector_memory

    restartPolicy = { enabled = true }

    environment = concat(
      local.shared_env,
      local.gateway_extra_env_list,
      local.proxy_config_env,
      local.gateway_pool_env,
      local.collector_env,
      [{ name = "LITELLM_JOB_ROLE", value = "collector" }],
    )
    secrets = concat(local.shared_secrets, local.gateway_extra_secrets_list)

    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.gateway.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "collector"
      }
    }
  }, local.component_overrides.collector)] : []
}

# ---------- Gateway ----------
locals {
  gateway_containers = concat([
    merge(
      {
        name      = "gateway"
        image     = local.image
        essential = true

        portMappings = [{ containerPort = 4000, protocol = "tcp" }]
        environment  = local.gateway_environment
        secrets      = concat(local.shared_secrets, local.gateway_extra_secrets_list)
        mountPoints  = local.metrics_mount_points

        # Container-level healthCheck intentionally omitted — the wolfi
        # runtime image doesn't ship curl/wget. The ALB target group polls
        # /health/readiness.

        logConfiguration = {
          logDriver = "awslogs"
          options = {
            awslogs-group         = aws_cloudwatch_log_group.gateway.name
            awslogs-region        = var.region
            awslogs-stream-prefix = "gateway"
          }
        }
      },
      local.component_overrides.gateway,
      local.metrics_volume_dependency,
    )
  ], local.metrics_volume_init_container, local.gateway_metrics_container, local.collector_container)
}

resource "aws_ecs_task_definition" "gateway" {
  lifecycle {
    precondition {
      condition = var.billing_metrics_endpoint == "" || (
        var.billing_metrics_client_id != "" && var.billing_metrics_client_secret != ""
      )
      error_message = "billing_metrics_client_id and billing_metrics_client_secret are required when billing_metrics_endpoint is set."
    }

    precondition {
      condition     = !var.gateway_connection_pool_enabled || local.database_enabled
      error_message = "gateway_connection_pool_enabled needs a database: set create_database = true or pass database_url."
    }

    precondition {
      condition     = !var.collector_enabled || (var.collector_cpu < var.gateway_cpu && var.collector_memory < var.gateway_memory)
      error_message = "collector_cpu and collector_memory are carved out of gateway_cpu / gateway_memory and must leave room for the gateway container."
    }

    precondition {
      condition     = !var.collector_enabled || var.gateway_metrics_port == null || var.collector_port != var.gateway_metrics_port
      error_message = "collector_port and gateway_metrics_port must differ: both sidecars bind loopback in the same task."
    }
  }

  family                   = "${local.name}-gateway"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.gateway_cpu
  memory                   = var.gateway_memory
  execution_role_arn       = aws_iam_role.task_execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode(local.gateway_containers)

  dynamic "volume" {
    for_each = local.metrics_enabled ? [1] : []
    content {
      name = local.metrics_volume
    }
  }

  tags = local.tags
}

resource "aws_ecs_service" "gateway" {
  name            = "${local.name}-gateway"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.gateway.arn
  desired_count   = var.gateway_desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = local.private_subnet_ids
    security_groups  = local.task_security_group_ids
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.gateway.arn
    container_name   = "gateway"
    container_port   = 4000
  }

  deployment_minimum_healthy_percent = 50
  deployment_maximum_percent         = 200

  # desired_count is owned by Application Auto Scaling once enabled (autoscaling.tf).
  # Terraform sets the initial value from var.gateway_desired_count, then steps aside.
  lifecycle {
    ignore_changes = [desired_count]
  }

  # Don't start until the schema migration has run. Otherwise the proxy
  # boots, Prisma fails on the missing tables, and ECS thrashes the task.
  # The _version entries are listed because a task reads its secrets by ARN,
  # which gives Terraform no edge to the resource that writes the value; the
  # migration covers that ordering only while a database exists.
  depends_on = [
    aws_lb_listener.http,
    aws_lb_listener.https,
    terraform_data.migration,
    aws_secretsmanager_secret_version.master_key,
    aws_secretsmanager_secret_version.license,
    aws_secretsmanager_secret_version.database_url,
    aws_secretsmanager_secret_version.redis_url,
    aws_secretsmanager_secret_version.billing_metrics_client_secret,
  ]

  tags = local.tags
}

# ---------- Backend ----------
resource "aws_ecs_task_definition" "backend" {
  # Same guard as the gateway: the backend meters too (it serves the named-server
  # MCP transport), and a targeted apply of just this resource must not slip a
  # billing endpoint through without the credentials to use it.
  lifecycle {
    precondition {
      condition = var.billing_metrics_endpoint == "" || (
        var.billing_metrics_client_id != "" && var.billing_metrics_client_secret != ""
      )
      error_message = "billing_metrics_client_id and billing_metrics_client_secret are required when billing_metrics_endpoint is set."
    }
  }

  family                   = "${local.name}-backend"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.backend_cpu
  memory                   = var.backend_memory
  execution_role_arn       = aws_iam_role.task_execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([
    merge(
      {
        name      = "backend"
        image     = local.image
        essential = true

        portMappings = [{ containerPort = 4001, protocol = "tcp" }]
        environment = concat(
          local.shared_env,
          local.model_store_env,
          local.backend_otel_env,
          local.billing_metrics_env,
          local.backend_extra_env_list,
          local.proxy_config_env,
        )
        secrets = concat(local.shared_secrets, local.backend_managed_secrets, local.backend_extra_secrets_list)

        logConfiguration = {
          logDriver = "awslogs"
          options = {
            awslogs-group         = aws_cloudwatch_log_group.backend.name
            awslogs-region        = var.region
            awslogs-stream-prefix = "backend"
          }
        }
      },
      local.component_overrides.backend,
    )
  ])

  tags = local.tags
}

resource "aws_ecs_service" "backend" {
  name            = "${local.name}-backend"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.backend.arn
  desired_count   = var.backend_desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = local.private_subnet_ids
    security_groups  = local.task_security_group_ids
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.backend.arn
    container_name   = "backend"
    container_port   = 4001
  }

  deployment_minimum_healthy_percent = 50
  deployment_maximum_percent         = 200

  lifecycle {
    ignore_changes = [desired_count]
  }

  # Same secret-version ordering as the gateway, plus UI_PASSWORD, which only
  # the backend consumes.
  depends_on = [
    aws_lb_listener.http,
    aws_lb_listener.https,
    terraform_data.migration,
    aws_secretsmanager_secret_version.master_key,
    aws_secretsmanager_secret_version.license,
    aws_secretsmanager_secret_version.ui_password,
    aws_secretsmanager_secret_version.database_url,
    aws_secretsmanager_secret_version.redis_url,
    aws_secretsmanager_secret_version.billing_metrics_client_secret,
  ]

  tags = local.tags
}

# ---------- UI ----------
# task_role is deliberately the unprivileged ui_task — the UI has no DB,
# S3, or Secrets Manager dependency, and inheriting the shared `task`
# role would expose every data-plane secret to a compromised UI
# container via the task metadata endpoint.
resource "aws_ecs_task_definition" "ui" {
  family                   = "${local.name}-ui"
  network_mode             = "awsvpc"
  requires_compatibilities = ["FARGATE"]
  cpu                      = var.ui_cpu
  memory                   = var.ui_memory
  execution_role_arn       = aws_iam_role.task_execution.arn
  task_role_arn            = aws_iam_role.ui_task.arn

  container_definitions = jsonencode([
    {
      name         = "ui"
      image        = local.image
      essential    = true
      command      = ["ui"]
      portMappings = [{ containerPort = 3000, protocol = "tcp" }]

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          awslogs-group         = aws_cloudwatch_log_group.ui.name
          awslogs-region        = var.region
          awslogs-stream-prefix = "ui"
        }
      }
    }
  ])

  tags = local.tags
}

resource "aws_ecs_service" "ui" {
  name            = "${local.name}-ui"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.ui.arn
  desired_count   = var.ui_desired_count
  launch_type     = "FARGATE"

  network_configuration {
    subnets          = local.private_subnet_ids
    security_groups  = local.task_security_group_ids
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.ui.arn
    container_name   = "ui"
    container_port   = 3000
  }

  deployment_minimum_healthy_percent = 50
  deployment_maximum_percent         = 200

  lifecycle {
    ignore_changes = [desired_count]
  }

  depends_on = [
    aws_lb_listener.http,
    aws_lb_listener.https,
  ]

  tags = local.tags
}
