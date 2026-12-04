//! Disaster-recovery and release drills (design §11, §13, §13.1, ADR-029). The cases that need a
//! disposable environment (a failover cluster, a Redis Cluster, a previous server binary) are
//! skipped and recorded in `skipped.tsv` in `local` mode and fail in `release` mode when their
//! variables are missing. The cases that run on harness-owned processes (a Redis server, two
//! gateway instances, a dump and restore of a case database) always run.

mod backup;
mod ledger_check;
mod maintenance;
mod pg_failover;
mod privileged_steps;
mod redis_loss;
mod rollback;
mod rolling;
mod rolling_sessions;
mod shutdown_platform;
mod support;
