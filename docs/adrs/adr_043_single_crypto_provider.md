# ADR 043: 网关与 CLI 的 crypto provider 取舍

Status: Accepted **[设计方决定]**（P11 计划 Task 5，承接 P6 E-T21-2 第 2 条登记）

Supersedes: 无。与 `adr_013`、`adr_034` 无冲突

## Context

无设计编号。依据：P11 计划 Task 5、OD-5、OD-13；设计 §8.27.1（CLI 静态发布）。`Cargo.lock` 同时含 `ring 0.17.14` 与 `aws-lc-sys 0.47.0`，P6 把"能否只留一个 provider"登记给 P11。本 ADR 只依据 `cargo tree --offline --locked` 的实测（cargo 1.98.0，核对日期 2026-11-12，不编译），回答三个问题并给出决定。

## 证据

以下是从本分支 workspace 根执行的命令与输出（绝对路径已替换为 `.`，深度限制为 2 层，完整依赖者清单见各命令）。

`cargo tree --offline --locked --workspace -e normal,build -i aws-lc-sys --depth 2`

```
aws-lc-sys v0.47.0
└── aws-lc-rs v1.19.0
    ├── rustls v0.23.46
    └── rustls-webpki v0.103.16
```

`cargo tree --offline --locked --workspace -e normal,build -i aws-lc-rs --depth 2`

```
aws-lc-rs v1.19.0
├── rustls v0.23.46
│   ├── aws-smithy-http-client v1.5.2
│   ├── gcp_auth v0.12.7
│   ├── hyper-rustls v0.27.10
│   ├── litellm-infra-http v0.1.0 (./crates/infra-http)
│   ├── reqwest v0.12.28
│   ├── reqwest v0.13.5
│   ├── rustls-platform-verifier v0.7.1
│   ├── sqlx-core v0.8.6
│   └── tokio-rustls v0.26.6
└── rustls-webpki v0.103.16
    └── rustls v0.23.46 (*)
```

`cargo tree --offline --locked --workspace -e normal,build -i ring --depth 2`

```
ring v0.17.14
├── gcp_auth v0.12.7
│   └── litellm-infra-cloud-auth v0.1.0 (./crates/infra-cloud-auth)
├── rustls v0.23.46
│   ├── aws-smithy-http-client v1.5.2
│   ├── gcp_auth v0.12.7 (*)
│   ├── hyper-rustls v0.27.10
│   ├── litellm-infra-http v0.1.0 (./crates/infra-http)
│   ├── reqwest v0.12.28
│   ├── reqwest v0.13.5
│   ├── rustls-platform-verifier v0.7.1
│   ├── sqlx-core v0.8.6
│   └── tokio-rustls v0.26.6
├── rustls v0.23.46
│   └── sqlx-core v0.8.6
├── rustls-webpki v0.103.16
│   └── rustls v0.23.46 (*)
└── rustls-webpki v0.103.16
    └── rustls v0.23.46 (*)
```

使 `rustls` 带上 `aws_lc_rs` 特性的启用者，来自 `cargo tree -e features` 与对应 crate 的 `Cargo.toml` 文本。

- `aws-smithy-http-client 1.5.2` 的特性 `rustls-aws-lc`（含 `rustls?/aws_lc_rs`）由 `aws-smithy-runtime 1.16.2` 的 `default-https-client` 启用，后者由 `aws-config 1.13.0` 的默认特性 `default-https-client` 启用。根 `Cargo.toml` 的 `aws-config` 没有关闭默认特性。
- `reqwest 0.13.5` 的特性 `rustls` 含 `__rustls-aws-lc-rs`（`hyper-rustls?/aws-lc-rs`、`tokio-rustls?/aws-lc-rs`、`rustls?/aws-lc-rs`）。它的依赖路径是 `litellm-infra-cloud-auth -> azure_core 1.1.0 -> typespec_client_core 1.1.0`，后者的特性 `reqwest_rustls` 打开 `reqwest/rustls`。
- 直接依赖里 `gcp_auth 0.12.7`（默认特性 `ring`）、`sqlx-core 0.8.6`（`_tls-rustls-ring-native-roots`）、`reqwest 0.12.28`（`rustls-tls-native-roots`）、根 `Cargo.toml` 的 `rustls` 与 `tokio-rustls` 都只选 `ring`。

`cargo tree --offline --locked -p litellm-infra-http -e normal,build -i aws-lc-sys`（该 crate 只依赖 `reqwest 0.12.28` 与 `ring` 系 rustls，是 `litellm-client` 的同构依赖面）

```
error: package ID specification `aws-lc-sys` did not match any packages
```

同一 crate 的 `cargo tree -p litellm-infra-http -i ring --depth 1` 为 `ring` 被 `rustls` 与 `rustls-webpki` 引用，`rustls-webpki` 的启用特性为 `alloc`、`ring`、`std`。

## 问题 1：谁拉入 aws-lc-sys

`aws-lc-sys` 只被 `aws-lc-rs` 引用，`aws-lc-rs` 只被 `rustls` 与 `rustls-webpki` 引用，两者都是因为 workspace 内 feature 统一后 `aws_lc_rs` 被打开。打开它的只有两条来源，都经过 `litellm-infra-cloud-auth`：AWS SDK 栈（`aws-config` 默认 HTTPS 客户端）与 Azure SDK 栈（`azure_core` 经 `typespec_client_core` 使用 `reqwest 0.13.5` 的 `rustls`）。计划里猜测的 `quinn-proto` 在本分支 `cargo tree -i aws-lc-rs` 中没有出现，不是来源。因此带入 `aws-lc-sys` 的 workspace crate 是 `litellm-infra-cloud-auth`，经它传递到 `litellm-server`、`litellm-infra-providers-*`、`litellm-infra-secrets`、`litellm-infra-mcp`。

## 问题 2：能否通过特性选择让 rustls 只用 ring

**AWS 栈**：`aws-smithy-http-client 1.5.2` 的 `Cargo.toml` 确有 `rustls-ring` 特性，所以 SDK 并非只能用 `aws-lc`。但 `aws-config` 的默认特性会启用 `rustls-aws-lc`，特性统一后 `aws-lc-rs` 仍留在图里。要脱离需要 `aws-config` 关闭默认特性，并在 `litellm-infra-cloud-auth` 内显式构造使用 `ring` 的 HTTP 客户端传给 SDK 配置。这是代码改动，本轨不编译，未验证它能通过类型检查与行为测试。

**Azure 栈**：`typespec_client_core` 的 `reqwest_rustls` 经 `reqwest 0.13.5` 的 `rustls` 特性固定打开 `__rustls-aws-lc-rs`，仅靠特性选择无法改成 `ring`。是否能关闭 `azure_core` 的默认 HTTP 客户端并注入自带的 `ring` 客户端，本 ADR 没有核对 `azure_core` 的特性与 trait，不作结论。

所以 server 目前不能只靠 `Cargo.toml` 特性选择收敛，收敛需要改 `infra-cloud-auth` 的 HTTP 客户端注入，属于需要编译与行为验证的后续任务。

## 问题 3：对 CLI 的约束

`litellm-infra-http` 单独的依赖图（`reqwest 0.12.28` 加 `ring`）不含 `aws-lc-sys`，说明 `litellm-client` 只要保持同样的依赖面就不会带入它。约束如下。

- `litellm-client` 与 `litellm-cli` 的依赖图不得含 `aws-lc-rs` 与 `aws-lc-sys`。`reqwest` 固定为 0.12 系，`default-features = false`，只用 `rustls-tls-native-roots`。
- `litellm-client` 与 `litellm-cli` 不得依赖 `litellm-infra-cloud-auth`、`aws-*`、`azure_*` 与 `reqwest 0.13`。`xtask deps` 已禁止 client 与 cli 依赖 infra 层，本条是同一约束的 crypto 面。
- 断言由 P11 Task 13 的 `cli::surface::cli_dependency_graph_has_no_aws_lc` 承担，它读 `cargo tree -p litellm-cli -i aws-lc-sys` 的结果。
- 这样 musl 静态与 Windows 目标只需要 C 编译器。`ring` 编译需要 C 编译器而不需要 cmake，这是上游文档的说法，本机没有编译验证，由 P11 Task 6 的 Linux 原生构建与 Task 42 的目标构建验证。

## 决定

1. **CLI 与 client 强制只用 `ring`**，由 Task 13 的依赖图用例持续断言。
2. **server 在本阶段保留 `ring` 与 `aws-lc` 并存。** 原因是问题 2 的两条来源都要改 `infra-cloud-auth` 的 HTTP 客户端注入，需要编译与行为验证，本轨无法完成，且改动会影响 AWS 与 Azure 的鉴权路径。本阶段不修改根 `Cargo.toml` 的特性。
3. server 构建需要标准 C 编译器，`aws-lc-sys` 在部分目标上另需 cmake（上游文档，未在本机验证），不需要系统库。`cargo audit` 与 `cargo deny` 读 `Cargo.lock`，同时覆盖 `ring` 与 `aws-lc-rs` 两者，Task 4 的审计作业不需要额外配置。
4. 收敛 server 的 provider 登记为后续任务，由用户决定是否排期。若排期，范围是 `aws-config` 关闭默认特性并注入 `ring` 客户端，加上核对 `azure_core` 能否注入自带 HTTP 客户端，收敛后用 `cargo tree -i aws-lc-sys` 断言为空。

## Alternatives Considered

**现在就把 server 也收敛到 `ring`**。需要改 `infra-cloud-auth` 并编译验证，本轨按约束不编译，且 Azure 路径是否可行未核对。强行改会在没有验证的情况下动鉴权路径

**CLI 也接受 `aws-lc`**。musl 静态与 Windows 目标需要额外的构建工具，且 CLI 不需要 `aws-lc` 才有的能力，没有收益

## Consequences

Benefits:

- CLI 的构建工具链最小，依赖图有可持续断言的约束
- server 不在无验证的情况下改动鉴权路径

Costs:

- server 镜像构建仍然编译 `aws-lc-sys`，构建时间与 C 工具链要求更高
- 两个 crypto provider 并存，供应链审计对象比单一 provider 多一份
