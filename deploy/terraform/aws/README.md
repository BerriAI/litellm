# LiteLLM on AWS (ECS Fargate)

This module deploys one `litellm-server` image on ECS Fargate behind an HTTPS load balancer, with an RDS for PostgreSQL Multi-AZ DB cluster, an ElastiCache Redis replication group, IAM roles and Secrets Manager references. It was written without Terraform available, so it has not been through `terraform init` or `terraform validate`. Run both before you trust it.

## What it creates

One ECS cluster and either one service (`--role all`) or two services (`split_roles = true`, `--role data-plane` and `--role admin`). All services use the same image. The admin service receives the paths in `admin_path_patterns`, everything else goes to the data plane.

There is no migration task. A one-off `db-init` task definition is created instead, and the `db_init_run_task_command` output prints the command that runs it. The task exits 0 on a database that is already initialized.

The task role has no permissions unless you list secrets in `runtime_secret_arns`. The execution role can read exactly the secrets you pass in, and decrypt with `secrets_kms_key_arn` when you give one. Every secret is a reference. No password or key appears in the module or in its variables.

The server image has no shell, so a small config writer container renders the bootstrap file from the variables into a shared volume. The bootstrap file contains only `secret://env/...` references, never secret values. The config writer image is a variable and must be pinned by digest.

## First deployment

1. Create the secrets in Secrets Manager yourself and pass their ARNs. The PostgreSQL URL secrets need the cluster endpoint, so apply once with `service_desired_count = 0`, read `database_writer_endpoint` and `redis_endpoint`, then create the URL secrets.
2. Using the RDS managed master secret (`database_master_secret_arn`), create the gateway role and give it monitoring access, which the durability probe needs:

   ```sql
   CREATE ROLE litellm LOGIN PASSWORD '<generated>';
   GRANT pg_monitor TO litellm;
   GRANT ALL ON DATABASE litellm TO litellm;
   ```

3. Run the `db_init_run_task_command` output.
4. Apply again with the desired count you want.

## Database and adr_013

The design asks for synchronous durable PostgreSQL (`adr_013`), and the gateway checks it at run time. With `postgres.durability = "sync_replicated"` it requires a non-empty `synchronous_standby_names` and a standby shown as `sync` or `quorum` in `pg_stat_replication`. Without that the instance starts but never becomes ready.

The design text names Aurora. This module uses an RDS for PostgreSQL Multi-AZ DB cluster instead, because the AWS documentation (https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/multi-az-db-clusters-concepts.html, checked 2026-11-12) describes it as semisynchronous replication that needs an acknowledgement from at least one reader before a commit, with two readers in three availability zones. That matches the intent of the guarantee. Whether RDS exposes it in a way that passes the gateway probe has not been verified against a live cluster. If it does not, the gateway reports `sync_replication_unavailable` and stays unready, so the failure is visible and closed. This is recorded as a live acceptance item.

The storage defaults (`gp3`, 400 GiB) and the instance class were not checked against the RDS API. Adjust them to what your region accepts for Multi-AZ DB clusters.

## Shutdown window

Fargate's `stopTimeout` is the equivalent of `terminationGracePeriodSeconds`. The Amazon ECS API reference for ContainerDefinition (https://docs.aws.amazon.com/AmazonECS/latest/APIReference/API_ContainerDefinition.html, checked 2026-11-12) states that for Fargate the valid values are 2 to 120 seconds, the default is 30 seconds, and the parameter needs Linux platform version 1.3.0 or later.

The gateway needs up to `2 x shutdown_grace + 5 + postgres close timeout + 5` seconds to stop, plus `drain_timeout` when drain is enabled. The validation on `stop_timeout_seconds` rejects any combination where that sum is above the value, and rejects a value above 120. With the defaults (30, 30) the worst case is 100 seconds, which fits with 20 seconds to spare at the default `stop_timeout_seconds = 120`. With drain enabled and the other defaults the worst case is 130 seconds, which does not fit, so lower `shutdown_grace_seconds`, `postgres_close_timeout_seconds` or `drain_timeout_seconds`. For example 25, 30 and 25 give 115 seconds. If you need longer than 120 seconds, use EKS and the Helm chart in `deploy/helm/litellm`.

## Other notes

Redis is encrypted in transit and at rest and only reachable from the tasks, but it has no AUTH token, so use `rediss://` in the secret. The server container's health check calls `litellm-server healthcheck`, which depends on the server work in P11 Task 3 and the image from Task 32. Until those exist the tasks will not pass their health check.
