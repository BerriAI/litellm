# LiteLLM on Google Cloud (GKE Autopilot)

This module creates a GKE Autopilot cluster, a Cloud SQL for PostgreSQL instance with high availability, a Memorystore Redis instance, a Google service account bound through workload identity, and a Helm release of the chart in `deploy/helm/litellm`. It does not write Kubernetes manifests. The chart owns them. It was written without Terraform available, so it has not been through `terraform init` or `terraform validate`. Run both before you trust it.

## Why GKE and not Cloud Run

The gateway needs up to `2 x shutdown_grace + 5 + postgres close timeout + 5` seconds to stop (100 seconds with the defaults, more with drain), so the platform must let it run that long after SIGTERM.

The Cloud Run container contract (https://docs.cloud.google.com/run/docs/container-contract, checked 2026-11-12) says SIGTERM starts "a 10 second period before the actual shutdown occurs" and does not describe any way to change it. The Cloud Run service YAML reference (https://docs.cloud.google.com/run/docs/reference/yaml/v1, checked 2026-11-12) has no termination grace field. Ten seconds cannot cover 100, so no Cloud Run module is provided and the default values are not presented as sufficient there.

On GKE the Pod's `terminationGracePeriodSeconds` applies. The variable `termination_grace_period_seconds` (default 150) is validated against the same worst-case formula, and the chart repeats the check when it renders. A GKE specific upper limit on that value was not checked. Do not run the gateway on Spot capacity, which gives a shorter shutdown window.

## Database and adr_013

Cloud SQL high availability replicates writes to the disks of both zones before a commit is reported (https://docs.cloud.google.com/sql/docs/postgres/high-availability, checked 2026-11-12). That is the intent of the synchronous durability guarantee in `adr_013`. The gateway, however, checks it with `synchronous_standby_names` and `pg_stat_replication`, and the Cloud SQL page does not say that the standby is visible there. If it is not, the gateway reports `sync_replication_unavailable` and stays unready. That is a visible, closed failure, and it is recorded as a live acceptance item. Do not switch the bootstrap to `single_node_dev` to get around it.

The gateway database role is not created by Terraform, because a password in Terraform state is what the design avoids. Create it yourself and give it monitoring access:

```sql
GRANT pg_monitor TO litellm;
```

Whether Cloud SQL lets its administrative role grant `pg_monitor` was not checked.

## Secrets

Create a Kubernetes Secret in the namespace with the keys `pg-url`, `pg-listen-url`, `redis-url` and `kek-k1`, and optionally `master-key`, `license` and `drain-token`. Pass its name as `k8s_secret_name`. You can fill it from Secret Manager with the GKE Secret Manager add-on or an external secrets controller. Pods wait in `CreateContainerConfigError` until it exists.

Secrets the server reads itself through a `secret://gcp-sm/...` reference are listed in `runtime_secret_ids`. Only those are granted to the workload identity.

Memorystore has AUTH enabled and server authentication TLS by default, so the Redis URL must be `rediss://` with the AUTH string, and the gateway must trust the instance CA, which is in the `redis_server_ca_certs` output. How the gateway trusts a private Redis CA has not been checked.

## Not done yet

There is no external HTTPS load balancer. The chart now ships an optional Ingress and HTTPRoute, but this module does not enable them or create a load balancer, and a bare `LoadBalancer` Service would expose the gateway without TLS, so `service_type` only accepts `ClusterIP` and `NodePort`. The chart runs `litellm-server db init` as a pre-install Helm hook, so the first `terraform apply` initializes an empty database and later applies run no DDL. The server health command used by the chart depends on Task 3 and the image on Task 32.
