data "aws_region" "current" {}

locals {
  roles = var.split_roles ? { data-plane = "data-plane", admin = "admin" } : { all = "all" }

  default_role = var.split_roles ? "data-plane" : "all"

  secret_env = { for name, arn in {
    LITELLM_PG_URL        = var.pg_url_secret_arn
    LITELLM_PG_LISTEN_URL = var.pg_listen_url_secret_arn
    LITELLM_REDIS_URL     = var.redis_url_secret_arn
    LITELLM_KEK_K1        = var.kek_k1_secret_arn
    LITELLM_MASTER_KEY    = var.master_key_secret_arn
    LITELLM_DRAIN_TOKEN   = var.drain_token_secret_arn
    LITELLM_LICENSE       = var.license_secret_arn
  } : name => arn if arn != null }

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
    ],
    var.redis_cluster_mode ? [
      "mode = \"cluster\"",
      "urls = [\"secret://env/LITELLM_REDIS_URL\"]",
      ] : [
      "mode = \"single\"",
      "url = \"secret://env/LITELLM_REDIS_URL\"",
    ],
    [
      "",
      "[[kek]]",
      "id = \"k1\"",
      "source = \"secret://env/LITELLM_KEK_K1\"",
    ],
    var.master_key_secret_arn == null ? [] : [
      "",
      "[auth]",
      "master_key = \"secret://env/LITELLM_MASTER_KEY\"",
    ],
    var.license_secret_arn == null ? [] : [
      "",
      "[license]",
      "import_secret_ref = \"secret://env/LITELLM_LICENSE\"",
    ],
    [""],
  ))

  log_configuration = {
    logDriver = "awslogs"
    options = {
      "awslogs-group"         = aws_cloudwatch_log_group.this.name
      "awslogs-region"        = data.aws_region.current.name
      "awslogs-stream-prefix" = var.name
    }
  }

  config_writer_container = {
    name                   = "config-writer"
    image                  = var.config_writer_image
    essential              = false
    entryPoint             = ["sh", "-c"]
    command                = ["printf '%s' \"$LITELLM_BOOTSTRAP\" > /etc/litellm/litellm.toml"]
    environment            = [{ name = "LITELLM_BOOTSTRAP", value = local.bootstrap_toml }]
    readonlyRootFilesystem = true
    mountPoints            = [{ sourceVolume = "config", containerPath = "/etc/litellm", readOnly = false }]
    logConfiguration       = local.log_configuration
  }

  server_container_base = {
    name                   = "litellm-server"
    image                  = var.image
    essential              = true
    user                   = "65532:65532"
    readonlyRootFilesystem = true
    linuxParameters        = { capabilities = { drop = ["ALL"] } }
    secrets                = [for name, arn in local.secret_env : { name = name, valueFrom = arn }]
    dependsOn              = [{ containerName = "config-writer", condition = "SUCCESS" }]
    mountPoints = [
      { sourceVolume = "config", containerPath = "/etc/litellm", readOnly = true },
      { sourceVolume = "tmp", containerPath = "/tmp", readOnly = false },
    ]
    logConfiguration = local.log_configuration
  }

  server_containers = { for key, role in local.roles : key => merge(local.server_container_base, {
    command      = ["--config", "/etc/litellm/litellm.toml", "--role", role]
    stopTimeout  = var.stop_timeout_seconds
    portMappings = [{ containerPort = 4000, protocol = "tcp" }]
    healthCheck = {
      command     = ["CMD", "/litellm-server", "--config", "/etc/litellm/litellm.toml", "healthcheck"]
      interval    = 10
      timeout     = 3
      retries     = 3
      startPeriod = 30
    }
  }) }

  db_init_container = merge(local.server_container_base, {
    name    = "db-init"
    command = ["db", "init", "--config", "/etc/litellm/litellm.toml"]
  })
}

resource "aws_cloudwatch_log_group" "this" {
  name              = "/ecs/${var.name}"
  retention_in_days = var.log_retention_days
}

resource "aws_ecs_cluster" "this" {
  name = var.name
}

resource "aws_ecs_task_definition" "server" {
  for_each = local.roles

  family                   = "${var.name}-${each.key}"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = var.cpu_architecture
  }

  volume {
    name = "config"
  }

  volume {
    name = "tmp"
  }

  container_definitions = jsonencode([local.config_writer_container, local.server_containers[each.key]])
}

resource "aws_ecs_task_definition" "db_init" {
  family                   = "${var.name}-db-init"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = var.cpu_architecture
  }

  volume {
    name = "config"
  }

  volume {
    name = "tmp"
  }

  container_definitions = jsonencode([local.config_writer_container, local.db_init_container])
}

resource "aws_ecs_service" "server" {
  for_each = local.roles

  name                               = "${var.name}-${each.key}"
  cluster                            = aws_ecs_cluster.this.id
  task_definition                    = aws_ecs_task_definition.server[each.key].arn
  desired_count                      = var.service_desired_count
  launch_type                        = "FARGATE"
  health_check_grace_period_seconds  = var.health_check_grace_period_seconds
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
  enable_execute_command             = false

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = var.private_subnet_ids
    security_groups  = [aws_security_group.service.id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.server[each.key].arn
    container_name   = "litellm-server"
    container_port   = 4000
  }

  depends_on = [aws_lb_listener.https]
}
