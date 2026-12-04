# ADR 045: `litellm-client` 的发布整体推迟，等设计方裁定发布方案

Status: Accepted **[设计方决定，控制方裁定 C；A 与 B 仍待设计方]**（P11 计划 OD-16、OD-9；本记录写于 2026-12-02）

## Context

设计 §2.2 要求内部 crate 都 `publish = false`，唯一对外发布的 crate 是 `litellm-client`；而 §8.27.1 的 client 依赖 `litellm-protocol` 与 `litellm-util`。内部 crate 不发布时 `cargo publish -p litellm-client` 必然失败：设计自相矛盾。

## Decision

本阶段取方案 C：整体推迟，默认只构建不发布，发布须用户确认。

- 不跑 `cargo publish`，也不跑其 dry-run。
- 只做 `cargo package --list` 与依赖闭包断言，把冲突显式暴露出来。
- 方案 A（发布 `litellm-protocol` 与 `litellm-util` 并承担其稳定性）与方案 B（client 自带数据面类型，不依赖 protocol）需要设计方裁定，不在本阶段做，也不由实现者代决。

## Alternatives Considered

A 与 B 如上；两者都改变对外稳定性承诺（A 把内部 crate 变成公共 API，B 复制类型并要求同步），所以不由控制方代决。

## Consequences

`litellm-client` 目前不会出现在 crates.io；CLI 与 Rust 用户通过仓库构建使用。设计方裁定 A 或 B 之后，本记录由新的 ADR 取代。

## Package metadata（2026-12-04）

`crates/client/Cargo.toml` 写了 `description`、`repository`、`readme`（`crates/client/README.md`）、`keywords`、`categories`，`license` 与 `publish = false` 来自 workspace。只补元数据，没有发布，也没有放宽 `publish = false`；用例 `xtask::release_check::client::client_manifest_declares_the_package_metadata_and_stays_unpublished` 钉住这一点。
