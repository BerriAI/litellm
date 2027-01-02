use testcontainers_modules::{
    redis::{REDIS_PORT, Redis},
    testcontainers::core::IntoContainerPort,
    testcontainers::{ContainerAsync, ImageExt, runners::AsyncRunner},
};

use crate::{
    ClientConnection, Error,
    deployment::{eventually, parse_client_list},
    ports::{HOST, start_on_free_ports, wait_for_pong},
};

pub(crate) const REDIS_TAG: &str =
    "7.4@sha256:44960b3100c48159a66d28c18b0588c193492e25f7551d60e51dd464fc3eca5b";
// the last line before 7, where `RedisCache` pops a list one value at a time
const BEFORE_SEVEN_TAG: &str =
    "6.2@sha256:25e5c748e65892d29c2682a0f42d3b12765f9406cbe8eabe7acdc569f4708542";

pub struct RedisServer {
    container: ContainerAsync<Redis>,
    port: u16,
    url: String,
}

impl RedisServer {
    pub async fn start() -> Result<Self, Error> {
        start_on_free_ports(|ports| Self::start_on(REDIS_TAG, ports, &[])).await
    }

    /// A server on Redis 6.2, for what the clients send a server older than 7.
    pub async fn start_before_seven() -> Result<Self, Error> {
        start_on_free_ports(|ports| Self::start_on(BEFORE_SEVEN_TAG, ports, &[])).await
    }

    pub async fn start_owning_every_cluster_slot() -> Result<Self, Error> {
        let server = start_on_free_ports(|ports| {
            Self::start_on(REDIS_TAG, ports, &["--cluster-enabled", "yes"])
        })
        .await?;
        server
            .cli(&["CLUSTER", "ADDSLOTSRANGE", "0", "16383"])
            .await?;
        eventually(async || {
            server
                .cli(&["CLUSTER", "INFO"])
                .await
                .ok()?
                .contains("cluster_state:ok")
                .then_some(())
        })
        .await;
        Ok(server)
    }

    async fn start_on(tag: &str, [host_port]: [u16; 1], args: &[&str]) -> Result<Self, Error> {
        let container = Redis::default()
            .with_tag(tag)
            .with_cmd(std::iter::once("redis-server").chain(args.iter().copied()))
            .with_mapped_port(host_port, REDIS_PORT.tcp())
            .start()
            .await?;
        wait_for_pong(host_port).await?;
        Ok(Self {
            container,
            port: host_port,
            url: format!("redis://{HOST}:{host_port}"),
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub async fn cli(&self, args: &[&str]) -> Result<String, Error> {
        crate::exec::run(&self.container, crate::exec::cli(REDIS_PORT, args)).await
    }

    pub async fn clients(&self) -> Result<Vec<ClientConnection>, Error> {
        Ok(parse_client_list(
            REDIS_PORT,
            &self.cli(&["CLIENT", "LIST"]).await?,
        ))
    }

    pub async fn restart(&self) -> Result<(), Error> {
        self.stop().await?;
        self.resume().await
    }

    pub async fn stop(&self) -> Result<(), Error> {
        Ok(self.container.stop().await?)
    }

    pub async fn resume(&self) -> Result<(), Error> {
        Ok(self.container.start().await?)
    }

    pub async fn freeze(&self) -> Result<(), Error> {
        Ok(self.container.pause().await?)
    }

    pub async fn thaw(&self) -> Result<(), Error> {
        Ok(self.container.unpause().await?)
    }
}
