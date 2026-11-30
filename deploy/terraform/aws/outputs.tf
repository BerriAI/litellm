output "load_balancer_dns_name" {
  description = "DNS name of the load balancer. Point your domain at it."
  value       = aws_lb.this.dns_name
}

output "database_writer_endpoint" {
  description = "Writer endpoint of the cluster, for pg_url_secret_arn and pg_listen_url_secret_arn."
  value       = aws_rds_cluster.this.endpoint
}

output "database_master_secret_arn" {
  description = "RDS managed secret of the master user, used once to create the gateway role and grant pg_monitor."
  value       = aws_rds_cluster.this.master_user_secret[0].secret_arn
}

output "redis_endpoint" {
  description = "Endpoint for redis_url_secret_arn."
  value       = var.redis_cluster_mode ? aws_elasticache_replication_group.this.configuration_endpoint_address : aws_elasticache_replication_group.this.primary_endpoint_address
}

output "db_init_task_definition_arn" {
  description = "One-off db-init task definition."
  value       = aws_ecs_task_definition.db_init.arn
}

output "db_init_run_task_command" {
  description = "Runs the db-init task once. It exits 0 on an already initialized database."
  value = join(" ", [
    "aws ecs run-task",
    "--cluster ${aws_ecs_cluster.this.name}",
    "--launch-type FARGATE",
    "--task-definition ${aws_ecs_task_definition.db_init.arn}",
    "--network-configuration 'awsvpcConfiguration={subnets=[${join(",", var.private_subnet_ids)}],securityGroups=[${aws_security_group.service.id}],assignPublicIp=DISABLED}'",
  ])
}
