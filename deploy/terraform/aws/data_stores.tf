resource "aws_db_subnet_group" "this" {
  name       = var.name
  subnet_ids = var.private_subnet_ids
}

resource "aws_rds_cluster" "this" {
  cluster_identifier          = "${var.name}-pg"
  engine                      = "postgres"
  engine_version              = var.postgres_engine_version
  availability_zones          = var.db_availability_zones
  db_cluster_instance_class   = var.db_instance_class
  storage_type                = var.db_storage_type
  allocated_storage           = var.db_allocated_storage_gib
  iops                        = var.db_iops
  database_name               = "litellm"
  master_username             = "litellm_admin"
  manage_master_user_password = true
  db_subnet_group_name        = aws_db_subnet_group.this.name
  vpc_security_group_ids      = [aws_security_group.database.id]
  storage_encrypted           = true
  kms_key_id                  = var.db_kms_key_arn
  backup_retention_period     = var.db_backup_retention_days
  deletion_protection         = var.db_deletion_protection
  skip_final_snapshot         = false
  final_snapshot_identifier   = "${var.name}-pg-final"
}

resource "aws_elasticache_subnet_group" "this" {
  name       = var.name
  subnet_ids = var.private_subnet_ids
}

resource "aws_elasticache_replication_group" "this" {
  replication_group_id       = "${var.name}-redis"
  description                = "Redis of the LiteLLM gateway"
  engine                     = "redis"
  engine_version             = var.redis_engine_version
  node_type                  = var.redis_node_type
  port                       = 6379
  parameter_group_name       = var.redis_cluster_mode ? "default.redis7.cluster.on" : "default.redis7"
  num_cache_clusters         = var.redis_cluster_mode ? null : var.redis_node_count
  num_node_groups            = var.redis_cluster_mode ? var.redis_shard_count : null
  replicas_per_node_group    = var.redis_cluster_mode ? 1 : null
  automatic_failover_enabled = true
  multi_az_enabled           = true
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
  subnet_group_name          = aws_elasticache_subnet_group.this.name
  security_group_ids         = [aws_security_group.redis.id]
}
