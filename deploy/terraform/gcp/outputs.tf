output "cluster_name" {
  description = "GKE Autopilot cluster."
  value       = google_container_cluster.this.name
}

output "database_private_ip" {
  description = "Private address of the Cloud SQL instance, for the pg-url and pg-listen-url entries of the Kubernetes Secret."
  value       = google_sql_database_instance.this.private_ip_address
}

output "database_connection_name" {
  description = "Connection name of the Cloud SQL instance."
  value       = google_sql_database_instance.this.connection_name
}

output "redis_host" {
  description = "Host of the Memorystore instance, for the redis-url entry of the Kubernetes Secret."
  value       = google_redis_instance.this.host
}

output "redis_port" {
  description = "Port of the Memorystore instance."
  value       = google_redis_instance.this.port
}

output "redis_server_ca_certs" {
  description = "CA certificates of the Memorystore instance, empty when transit encryption is disabled."
  value       = google_redis_instance.this.server_ca_certs
}

output "gateway_service_account_email" {
  description = "Google service account bound to the Kubernetes service account through workload identity."
  value       = google_service_account.gateway.email
}
