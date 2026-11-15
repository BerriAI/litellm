ARG BASE_DIGEST
ARG RUNTIME_DIGEST

FROM docker.io/library/rust:1.98.0-bookworm@${BASE_DIGEST} AS builder
ENV CARGO_INCREMENTAL=0 SQLX_OFFLINE=true
WORKDIR /src
COPY . .
RUN cargo build --profile release-fast --locked --all-features -p litellm-server

FROM gcr.io/distroless/cc-debian12:nonroot@${RUNTIME_DIGEST}
COPY --from=builder /src/target/release-fast/litellm-server /litellm-server
USER 65532:65532
EXPOSE 4000
ENTRYPOINT ["/litellm-server"]
CMD ["--config", "/etc/litellm/litellm.toml"]
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 CMD ["/litellm-server", "--config", "/etc/litellm/litellm.toml", "healthcheck"]
